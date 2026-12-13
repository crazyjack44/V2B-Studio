"""
src/v2b/api/server.py
=====================
[L3 基础层 Foundation & Application Tier — Web API 与静态资产分发服务]

提供:
- `GET /` : 托管 V2B-ClayEngine Studio Web UI 界面
- `POST /api/pipeline/run` : 导出内置样片的缓存动作或合成演示
- `POST /api/pipeline/upload` : 直接接收 MP4 并运行人体推理、相机恢复与导出
- `GET /api/assets/<job_id>/<filename>` : 下载生成的 Blender 主工程资产:
    - `master_integrated.blend` (整合参考地面+人物木偶姿态+相机+视频参考+AI合成节点)
"""

from __future__ import annotations

from contextlib import contextmanager
import csv
from dataclasses import dataclass, field
import ipaddress
import json
import mimetypes
import os
import re
import shutil
import subprocess
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from typing import Any, Callable
from urllib.parse import parse_qs, quote, unquote, urlparse

from ..core.base_stage import JobCancelledError
from ..core.contracts import HardwareProfileContract
from ..core.pipeline_orchestrator import PipelineOrchestrator, _find_blender_executable, can_rebake_manifest
from ..modules.actor_picker import ActorDetectorUnavailable, detect_people_in_video_frame, normalize_selected_actors
from ..modules.blender_live_link import install_live_link_addon, probe_live_blender, push_blend_to_live_blender
from ..modules.background_camera import normalize_camera_mode
from ..modules.pose_engines import inspect_all_engines, job_engines, normalize_pose_engine
from ..modules.retarget_profile import default_rigify_profile
from ..modules.retarget_studio_service import MAX_MODEL_UPLOAD_BYTES, RetargetStudioService
from ..modules.video_slicer import build_default_shots_from_cuts, extract_filmstrip_thumbnails, parse_shot_plan
from ..modules.video_validator import analyze_video_preflight, classify_pipeline_error
from ..modules.weights_downloader import (
    DEFAULT_PIP_INDEX,
    WeightsDownloadCancelledError,
    download_public_weights,
    inspect_weights_status,
    resolve_weights_root,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ["V2B_DATA_DIR"]).resolve() if os.environ.get("V2B_DATA_DIR", "").strip() else REPO_ROOT
LIVE_ADDON = REPO_ROOT / "blender_scripts/v2b_live_link_addon.py"
WEB_UI_DIR = REPO_ROOT / "web_ui"
UPLOADS_DIR = DATA_DIR / "uploads"
OUTPUTS_DIR = DATA_DIR / "outputs"
SAMPLE_VIDEO_PATH = REPO_ROOT / "examples" / "GoodMornin1.mp4"
SAMPLE_PREDICTIONS_DIR = OUTPUTS_DIR / "GoodMornin1_work"
MAX_UPLOAD_BYTES = 128 * 1024**2
MAX_LOCAL_VIDEO_BYTES = 512 * 1024**2
PIPELINE_LOCK = Lock()
EXPORT_LOCK = PIPELINE_LOCK
RETARGET_LOCK = Lock()
RESOURCE_LOCK = Lock()
SESSION_READERS: dict[str, int] = {}
ACTIVE_JOB_STATUSES = {"queued", "running", "cancelling"}
JOB_ID_RE = re.compile(r"[A-Za-z0-9_-]{3,64}")
SESSION_ID_RE = re.compile(r"src_[a-f0-9]{12}")
GPU_CACHE_LOCK = Lock()
GPU_CACHE_TTL_SEC = 30.0
_gpu_cache: tuple[float, dict] | None = None
RETARGET_STUDIO = RetargetStudioService(REPO_ROOT, data_dir=DATA_DIR)


@dataclass
class _AsyncJobRecord:
    job_id: str
    status: str = "queued"  # queued | running | cancelling | cancelled | completed | failed
    stage: str = "任务已提交，准备启动…"
    progress: int = 1
    created_at: float = field(default_factory=time.monotonic)
    created_at_unix: float = field(default_factory=time.time)
    stage_changed_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    cancel_event: Event = field(default_factory=Event)
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    preflight: dict[str, Any] | None = None
    logs: list[str] = field(default_factory=list)
    eta_sec: float | None = None
    eta_updated_at: float = 0.0
    upload_session_id: str | None = None
    source_job_id: str | None = None
    video_name: str | None = None

    def log(self, message: str) -> None:
        if not self.logs or message != self.logs[-1]:
            self.logs.append(message)
            del self.logs[:-100]

    def snapshot(self) -> dict[str, Any]:
        now = self.finished_at if self.finished_at is not None else time.monotonic()
        eta = self.eta_sec if self.status == "running" and 5 <= self.progress < 99 else None
        if self.status == "running" and 5 <= self.progress < 99 and now - self.created_at >= 3:
            eta = (now - self.created_at) * (100 - self.progress) / self.progress if eta is None else eta
        return {
            "job_id": self.job_id,
            "status": self.status,
            "stage": self.stage,
            "progress": int(self.progress),
            "elapsed_sec": round(max(0.0, now - self.created_at), 1),
            "stage_elapsed_sec": round(max(0.0, now - self.stage_changed_at), 1),
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at_unix,
            "logs": self.logs[-40:],
            "eta_sec": round(eta, 1) if eta is not None else None,
        }


class _AsyncJobManager:
    def __init__(self, max_keep: int = 40) -> None:
        self._lock = Lock()
        self._jobs: dict[str, _AsyncJobRecord] = {}
        self._max_keep = max_keep

    def _prune_finished(self) -> None:
        finished = [record for record in self._jobs.values() if record.finished_at is not None]
        finished.sort(key=lambda record: record.finished_at or 0)
        for record in finished[:max(0, len(self._jobs) - self._max_keep)]:
            self._jobs.pop(record.job_id)

    def submit(
        self,
        job_id: str,
        worker_fn: Callable[[Callable[[str, int, float], None], Event], dict[str, Any]],
        *,
        preflight: dict[str, Any] | None = None,
        upload_session_id: str | None = None,
        source_job_id: str | None = None,
        video_name: str | None = None,
    ) -> dict[str, Any]:
        record = _AsyncJobRecord(
            job_id=job_id, preflight=preflight, upload_session_id=upload_session_id,
            source_job_id=source_job_id, video_name=video_name,
        )
        record.log(record.stage)
        with self._lock:
            self._jobs[job_id] = record
            self._prune_finished()

        def _on_progress(msg: str, pct: int, _vram_mb: float = 0.0) -> None:
            with self._lock:
                if record.status in {"cancelled", "failed", "completed"}:
                    return
                if record.cancel_event.is_set():
                    record.status = "cancelling"
                    record.stage = "正在中止当前计算进程…"
                    return
                record.log(msg)
                now = time.monotonic()
                if msg != record.stage and not msg.startswith("Blender · "):
                    record.stage = msg
                    record.stage_changed_at = now
                previous_progress = record.progress
                record.progress = max(record.progress, max(0, min(99, int(pct))))
                elapsed = now - record.created_at
                if 5 <= record.progress < 99 and elapsed >= 3 and (
                    record.eta_sec is None or record.progress > previous_progress or now - record.eta_updated_at >= 1
                ):
                    estimate = elapsed * (100 - record.progress) / record.progress
                    record.eta_sec = estimate if record.eta_sec is None else 0.3 * estimate + 0.7 * record.eta_sec
                    record.eta_updated_at = now

        def _runner() -> None:
            with self._lock:
                if record.cancel_event.is_set():
                    record.status = "cancelled"
                    record.stage = "任务已取消"
                    record.finished_at = time.monotonic()
                    record.log(record.stage)
                    self._prune_finished()
                    return
                record.status = "running"
                record.stage = "正在启动计算管线…"
                record.log(record.stage)
                record.progress = max(record.progress, 2)
                record.stage_changed_at = time.monotonic()
            try:
                res = worker_fn(_on_progress, record.cancel_event)
                if preflight is not None:
                    res["preflight"] = preflight
            except JobCancelledError:
                with self._lock:
                    record.status = "cancelled"
                    record.stage = "任务已由用户取消"
                    record.finished_at = time.monotonic()
                    record.log(record.stage)
                    self._prune_finished()
            except Exception as exc:
                err_payload = classify_pipeline_error(exc)
                with self._lock:
                    if record.cancel_event.is_set():
                        record.status = "cancelled"
                        record.stage = "任务已由用户取消"
                    else:
                        record.status = "failed"
                        record.error = err_payload
                        record.stage = err_payload.get("error_title", "执行失败")
                    record.finished_at = time.monotonic()
                    record.log(record.error.get("raw_detail", record.stage) if record.error else record.stage)
                    self._prune_finished()
            else:
                with self._lock:
                    record.status = "completed"
                    record.progress = 100
                    record.stage = "全部处理完成！Blender 主工程 (master_integrated.blend) 已就绪。"
                    record.result = res
                    record.finished_at = time.monotonic()
                    record.log(record.stage)
                    self._prune_finished()

        Thread(target=_runner, name=f"v2b-job-{job_id}", daemon=True).start()
        with self._lock:
            return record.snapshot()

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            return rec.snapshot() if rec else None

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            rec.cancel_event.set()
            if rec.status in {"queued", "running"}:
                rec.status = "cancelling"
                rec.stage = "正在中止当前计算进程…"
                rec.stage_changed_at = time.monotonic()
                rec.log(rec.stage)
            return rec.snapshot()

    def active(self) -> dict | None:
        with self._lock:
            active = [rec for rec in self._jobs.values() if rec.status in ACTIVE_JOB_STATUSES]
            # Prefer work that has reported progress over a worker waiting for the pipeline lock.
            record = next((rec for rec in active if rec.progress > 2), active[0] if active else None)
            return record.snapshot() if record else None

    def history(self) -> dict[str, dict]:
        with self._lock:
            return {rec.job_id: {**rec.snapshot(), "video_name": rec.video_name}
                    for rec in self._jobs.values()}

    def active_upload_sessions(self) -> set[str]:
        with self._lock:
            return {rec.upload_session_id for rec in self._jobs.values()
                    if rec.upload_session_id and rec.status in ACTIVE_JOB_STATUSES}

    def is_job_in_use(self, job_id: str) -> bool:
        with self._lock:
            return any(job_id in {rec.job_id, rec.source_job_id} and rec.status in ACTIVE_JOB_STATUSES
                       for rec in self._jobs.values())

    def forget(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)


JOB_MANAGER = _AsyncJobManager()


class _WeightsDownloadManager:
    """Manage background public PromptHMR weight downloads for Web UI clients."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._status: str = "idle"  # idle | running | cancelling | cancelled | completed | failed
        self._stage: str = "尚未启动权重下载"
        self._progress: int = 0
        self._root_dir: str = ""
        self._error: str | None = None
        self._logs: list[str] = []
        self._cancel_event: Event | None = None
        self._result: dict[str, Any] | None = None

    def _append_log(self, msg: str) -> None:
        if msg and (not self._logs or self._logs[-1] != msg):
            self._logs.append(msg)
            if len(self._logs) > 80:
                del self._logs[:-80]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": self._status,
                "stage": self._stage,
                "progress": self._progress,
                "root_dir": self._root_dir,
                "error": self._error,
                "logs": list(self._logs),
                "result": self._result,
            }

    def start(
        self,
        dest_dir: Path,
        *,
        pip_index_url: str | None = None,
        items: list[str] | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            if self._status in {"running", "cancelling"}:
                return None
            cancel_ev = Event()
            self._status = "running"
            self._stage = "正在准备下载公开 PromptHMR 权重…"
            self._progress = 1
            self._root_dir = str(dest_dir.resolve())
            self._error = None
            self._result = None
            self._logs = [self._stage]
            self._cancel_event = cancel_ev

        def _on_progress(msg: str, pct: int) -> None:
            with self._lock:
                if self._status in {"cancelled", "failed", "completed"}:
                    return
                if cancel_ev.is_set():
                    self._status = "cancelling"
                    self._stage = "正在中止权重下载…"
                else:
                    self._stage = msg
                self._progress = max(self._progress, max(0, min(99, int(pct))))
                self._append_log(msg)

        def _runner() -> None:
            try:
                res = download_public_weights(
                    dest_dir,
                    pip_index_url=pip_index_url or DEFAULT_PIP_INDEX,
                    items=items,
                    progress_callback=_on_progress,
                    cancel_event=cancel_ev,
                )
            except WeightsDownloadCancelledError:
                with self._lock:
                    self._status = "cancelled"
                    self._stage = "权重下载已取消"
                    self._append_log(self._stage)
            except Exception as exc:
                with self._lock:
                    if cancel_ev.is_set():
                        self._status = "cancelled"
                        self._stage = "权重下载已取消"
                    else:
                        self._status = "failed"
                        self._error = str(exc)
                        self._stage = f"权重下载失败: {exc}"
                    self._append_log(self._stage)
            else:
                with self._lock:
                    self._status = "completed"
                    self._progress = 100
                    self._result = res
                    self._stage = (
                        "公开权重下载完成，请按提示补充 SMPL-X / SMPL 人体模型。"
                        if res.get("missing_registration")
                        else "全部 PromptHMR 权重与人体模型已就绪！"
                    )
                    self._append_log(self._stage)

        Thread(target=_runner, name="v2b-weights-download", daemon=True).start()
        return self.snapshot()

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            if self._cancel_event is not None and self._status == "running":
                self._cancel_event.set()
                self._status = "cancelling"
                self._stage = "正在中止权重下载…"
                self._append_log(self._stage)
        return self.snapshot()


WEIGHTS_DOWNLOAD_MANAGER = _WeightsDownloadManager()


def _detect_gpu_profile() -> dict:
    global _gpu_cache
    with GPU_CACHE_LOCK:
        if _gpu_cache is not None and time.monotonic() - _gpu_cache[0] < GPU_CACHE_TTL_SEC:
            return dict(_gpu_cache[1])
        info = dict(available=False, name="未检测到 NVIDIA GPU",
                    total_vram_mb=0, free_vram_mb=0, used_vram_mb=0)
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", check=True, timeout=2,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            # CUDA defaults to the first device. Honor an explicit numeric CUDA device selection.
            device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
            devices = list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
            name, total, free, used = devices[int(device) if device.isdecimal() else 0]
            total_mb, free_mb, used_mb = int(total), int(free), int(used)
            if name and total_mb > 0 and device not in {"", "-1"}:
                info.update(available=True, name=name.strip(), total_vram_mb=total_mb,
                            free_vram_mb=free_mb, used_vram_mb=used_mb)
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            pass
        _gpu_cache = (time.monotonic(), info)
        return dict(info)


def _hard_limit_vram_mb(gpu: dict) -> int:
    total = gpu["total_vram_mb"]
    return int(total * 0.85) if total > 8704 else 6500


def _safe_child(root: Path, name: str) -> Path:
    child = root / name
    if child.is_symlink() or child.resolve() != root.resolve() / name:
        raise ValueError(f"目录或文件路径无效：{name}")
    return child


def _read_json_file(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"无效的 JSON 文件：{path.name}")
    return value


@contextmanager
def _video_session(session_id: str):
    if not SESSION_ID_RE.fullmatch(session_id):
        raise ValueError("缺少有效的视频会话 ID，请先导入视频。")
    with RESOURCE_LOCK:
        folder = _safe_child(UPLOADS_DIR, session_id)
        meta_file = _safe_child(folder, "session_meta.json")
        meta = _read_json_file(meta_file) if meta_file.is_file() else {}
        source = _safe_child(folder, "source.mp4")
        if not source.is_file() and meta.get("source_path"):
            source = _local_video_path(meta["source_path"])
        if not source.is_file():
            raise FileNotFoundError("源视频会话已失效或不存在，请重新导入视频。")
        SESSION_READERS[session_id] = SESSION_READERS.get(session_id, 0) + 1
    try:
        yield source, meta
    finally:
        with RESOURCE_LOCK:
            SESSION_READERS[session_id] -= 1
            if not SESSION_READERS[session_id]:
                del SESSION_READERS[session_id]


def _local_video_path(raw_path: object) -> Path:
    if not isinstance(raw_path, str) or not raw_path or "\x00" in raw_path:
        raise ValueError("请选择本地 MP4 文件。")
    source = Path(raw_path)
    if not source.is_absolute() or str(source).startswith(("//", "\\\\")):
        raise ValueError("请选择本地 MP4 文件的绝对路径。")
    if source.suffix.lower() != ".mp4":
        raise TypeError("请选择 .mp4 视频文件。")
    source = source.resolve(strict=True)
    if str(source).startswith(("//", "\\\\")) or not source.is_file():
        raise ValueError("请选择本地 MP4 文件。")
    if source.suffix.lower() != ".mp4":
        raise TypeError("请选择 .mp4 视频文件。")
    if not 0 < source.stat().st_size <= MAX_LOCAL_VIDEO_BYTES:
        raise ValueError("本地视频必须小于或等于 512 MiB，且不能为空。")
    return source


def _storage_stats(root: Path, *, exclude: set[str] | None = None) -> dict:
    total, count = 0, 0
    for folder, dirs, files in os.walk(root):
        current = Path(folder)
        dirs[:] = [
            name for name in dirs
            if (current != root or name not in (exclude or ()))
            and not (current / name).is_symlink()
            and (current / name).resolve().parent == current.resolve()
        ]
        if current == root:
            count = len(dirs) + len(files)
        for filename in files:
            path = current / filename
            try:
                if not path.is_symlink():
                    info = path.stat()
                    # An imported hard link does not allocate a second copy of the video.
                    if info.st_nlink == 1:
                        total += info.st_size
            except FileNotFoundError:
                continue
    return {"bytes": total, "mb": round(total / 1024**2, 3), "count": count}


def _storage_summary() -> dict:
    previews = RETARGET_STUDIO.previews_dir
    summary = {
        "uploads": _storage_stats(UPLOADS_DIR),
        "outputs": _storage_stats(OUTPUTS_DIR, exclude={previews.name} if previews.parent == OUTPUTS_DIR else None),
        "retarget_previews": _storage_stats(previews),
        "custom_models": _storage_stats(RETARGET_STUDIO.custom_models_dir),
    }
    return {**summary, "total_bytes": sum(item["bytes"] for item in summary.values())}


def cleanup_stale_upload_sessions(max_age_hours: float = 24.0) -> int:
    """Remove expired source sessions and return the bytes released."""
    cutoff = time.time() - max_age_hours * 3600
    released = 0
    with RESOURCE_LOCK:
        protected = JOB_MANAGER.active_upload_sessions() | SESSION_READERS.keys()
        for session in UPLOADS_DIR.glob("src_*"):
            if session.name in protected:
                continue
            try:
                if _safe_child(UPLOADS_DIR, session.name).is_dir() and session.stat().st_mtime < cutoff:
                    size = _storage_stats(session)["bytes"]
                    shutil.rmtree(session)
                    released += size
            except (OSError, ValueError):
                # A locked, missing, or redirected session can be retried on the next cleanup.
                continue
    return released


def _job_dir(job_id: str) -> Path:
    if not JOB_ID_RE.fullmatch(job_id):
        raise ValueError("无效的任务 ID。")
    return _safe_child(OUTPUTS_DIR, job_id)


def sync_live_job(job_id, port=9876, mode="replace_v2b"):
    if not isinstance(job_id, str):
        raise ValueError("无效的任务 ID。")
    path = _safe_child(_job_dir(job_id), "master_integrated.blend")
    return push_blend_to_live_blender(path, job_id=job_id, port=port, mode=mode)


def _load_job_manifest(job_id: str) -> dict:
    output_dir = _job_dir(job_id)
    manifest = _read_json_file(_safe_child(output_dir, "pipeline_manifest.json"))
    manifest["job_id"] = job_id
    return _with_job_paths(manifest, output_dir)


def _with_job_paths(result: dict, output_dir: Path) -> dict:
    output_dir = output_dir.resolve()
    result.update(job_engines(result))
    job_id = result["job_id"]
    blend = output_dir / "master_integrated.blend"
    result["output_dir"] = str(output_dir)
    result["local_paths"] = {"output_dir": str(output_dir), "master_integrated_blend": str(blend)}
    assets = {
        "master_integrated_blend": blend.name,
        "scene_blockout_obj": "scene_blockout.obj",
        "character_pose_json": "character_pose.json",
        "pipeline_manifest": "pipeline_manifest.json",
        "blender_validation": "blender_validation.json",
    }
    if result.get("source_video_ref"):
        assets["source_video"] = result["source_video_ref"]
    result["download_urls"] = {key: f"/api/assets/{job_id}/{quote(name)}" for key, name in assets.items()}
    for shot in (result.get("sequence_info") or {}).get("shots", []):
        ref = shot.get("source_video_ref")
        if ref:
            shot["source_video_url"] = f"/api/assets/{job_id}/{quote(ref)}"
    try:
        result["blender_validation"] = _read_json_file(_safe_child(output_dir, assets["blender_validation"]))
    except (OSError, ValueError):
        pass
    return result


def _job_summary(job_id: str, manifest: dict, snapshot: dict, created_at: float) -> dict:
    video = manifest.get("video_meta") or {}
    options = manifest.get("export_options") or {}
    sequence = manifest.get("sequence_info") or {}
    validation = manifest.get("blender_validation") or {}
    character = manifest.get("character_pose") or {}
    camera = (manifest.get("camera_track") or {}).get("reconstruction") or {}
    output_dir = _job_dir(job_id)
    status = snapshot.get("status", "completed")
    actor_count = character.get("actor_count", 0)
    camera_mode = options.get("camera_mode")
    return {
        "job_id": job_id, "status": status, "created_at": created_at,
        **job_engines(manifest),
        "video_name": manifest.get("video_name") or snapshot.get("video_name")
        or Path(video.get("video_path") or "").name,
        "run_mode": manifest.get("run_mode"),
        "is_multi_shot": bool(sequence.get("is_multi_shot", options.get("is_multi_shot"))),
        "shot_count": sequence.get("succeeded_shot_count", options.get("shot_count", int(bool(manifest)))),
        "actor_count": actor_count, "total_frames": video.get("total_frames", 0),
        "fps": video.get("fps", 0), "duration_sec": video.get("duration_sec", 0),
        "solver_mode": validation.get("solver_mode") or options.get("solver_mode"),
        "camera_mode": camera_mode, "keyframe_step": options.get("keyframe_step", validation.get("keyframe_step")),
        "has_master_blend": (output_dir / "master_integrated.blend").is_file(),
        "can_rebake": status == "completed" and can_rebake_manifest(output_dir, manifest),
        "output_dir": str(output_dir.resolve()),
        "master_integrated_blend": str((output_dir / "master_integrated.blend").resolve()),
        "quality_summary": {
            **job_engines(manifest),
            "camera_mode": camera_mode, "camera_method": camera.get("method"),
            "mean_reprojection_error_px": camera.get("mean_reprojection_error_px"),
            "actor_count": actor_count, "failed_shot_count": sequence.get("failed_shot_count", 0),
            "blender_validation_passed": bool(validation) if manifest else None,
        },
    }


def _job_history() -> list[dict]:
    recent = JOB_MANAGER.history()
    candidates = []
    for path in OUTPUTS_DIR.glob("*/pipeline_manifest.json"):
        job_id = path.parent.name
        try:
            candidates.append((recent.get(job_id, {}).get("created_at") or path.stat().st_mtime, job_id))
        except OSError:
            continue
    disk_ids = {job_id for _, job_id in candidates}
    candidates.extend((snapshot["created_at"], job_id) for job_id, snapshot in recent.items() if job_id not in disk_ids)
    jobs = []
    for created_at, job_id in sorted(candidates, reverse=True):
        snapshot = recent.get(job_id) or {}
        try:
            manifest = _load_job_manifest(job_id) if job_id in disk_ids else snapshot.get("result") or {}
            jobs.append(_job_summary(job_id, manifest, snapshot, created_at))
        except (OSError, TypeError, ValueError, AttributeError):
            continue
        if len(jobs) == 50:
            break
    return jobs


def _record_job_inputs(result: dict, output_dir: Path, video_name: str, profile_id: str | None) -> dict:
    result.update(video_name=video_name, retarget_profile_id=profile_id)
    # Replace the on-disk manifest atomically while clients poll job history.
    tmp = output_dir / ".pipeline_manifest.tmp"
    try:
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(output_dir / "pipeline_manifest.json")
    finally:
        tmp.unlink(missing_ok=True)
    return _with_job_paths(result, output_dir)


def parse_person_prompts(header: str | None) -> tuple[str, ...]:
    if not header:
        return ()
    try:
        if len(header) > 16384 or not header.isascii():
            raise ValueError
        values = json.loads(unquote(header, encoding="utf-8", errors="strict"))
        if not isinstance(values, list) or len(values) > 8:
            raise ValueError
        if any(not isinstance(value, str) or len(value) > 160
               or any(ord(char) < 32 or 0xD800 <= ord(char) <= 0xDFFF for char in value)
               for value in values):
            raise ValueError
    except (ValueError, UnicodeError) as exc:
        raise ValueError("人物提示词最多 8 行，每行最多 160 个字符。") from exc
    prompts = [value.strip() for value in values]
    while prompts and not prompts[-1]:
        prompts.pop()
    return tuple(prompts)


def parse_bool_flag(raw: object, default: bool = True) -> bool:
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in {"1", "true", "yes", "on"}:
            return True
        if low in {"0", "false", "no", "off"}:
            return False
    raise ValueError("布尔参数值无效，仅支持 true/false 或 1/0。")


def parse_keyframe_step(raw: object, default: int = 15) -> int:
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        raise ValueError("关键帧间隔必须为 1 到 60 之间的整数。")
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError("关键帧间隔必须为 1 到 60 之间的整数。") from exc
    if not 1 <= value <= 60:
        raise ValueError("关键帧间隔必须为 1 到 60 之间的整数。")
    return value


def parse_solver_mode(raw: object) -> str | None:
    if raw is None:
        return None
    val = str(raw).strip().lower()
    if not val:
        return None
    if val == "ik_fk":
        return "ik_legs"
    if val not in {"fk", "ik_legs", "ik"}:
        raise ValueError("肢体驱动模式无效，仅支持 fk（纯 FK）、ik_legs（腿部 IK + 手臂 FK）或 ik（全四肢 IK）。")
    return val


def parse_camera_mode(raw: object, default: str = "auto") -> str:
    return normalize_camera_mode(raw, default=default)


@contextmanager
def _pipeline_slot(progress_callback, cancel_event):
    acquired = PIPELINE_LOCK.acquire(blocking=False)
    if not acquired and progress_callback:
        progress_callback("等待前一个任务完成…", 1, 0.0)
    try:
        while not acquired:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已被用户取消。")
            acquired = PIPELINE_LOCK.acquire(timeout=0.2)
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已被用户取消。")
        yield
    finally:
        if acquired:
            PIPELINE_LOCK.release()


def execute_video_to_blender_job(
    video_filename: str = "demo_street_walk.mp4",
    raw_video_bytes: bytes | None = None,
    sliding_window_size: int = 64,
    capture_mode: str = "single",
    max_humans: int = 1,
    *,
    use_sample: bool = False,
    uploaded_video: Path | None = None,
    person_prompts: tuple[str, ...] = (),
    selected_actors: list[dict] | None = None,
    profile_id: str | None = None,
    auto_gravity_align: bool = True,
    keyframe_step: int = 15,
    solver_mode: str | None = None,
    camera_mode: str = "auto",
    pose_engine: str = "prompthmr",
    job_id: str | None = None,
    progress_callback: Callable[[str, int, float], None] | None = None,
    cancel_event: Event | None = None,
    isolate_colmap_subprocess: bool = True,
) -> dict:
    """Export an uploaded video, the configured sample, or a synthetic demo."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    clamped_humans = max(1, min(8, int(max_humans)))
    if str(capture_mode).lower() == "multi" and clamped_humans == 1:
        clamped_humans = 3
    normalized_mode = "single" if clamped_humans == 1 else "multi"

    resolved_job_id = job_id or (uploaded_video.parent.name if uploaded_video else f"job_{uuid.uuid4().hex[:12]}")
    if uploaded_video:
        input_path = uploaded_video
        predictions = None
    elif use_sample:
        input_path = SAMPLE_VIDEO_PATH
        predictions = SAMPLE_PREDICTIONS_DIR
        if not input_path.is_file() or not predictions.is_dir():
            raise ValueError("GoodMornin1.mp4 or its PromptHMR cache is missing")
    else:
        predictions = None
        safe_name = Path(video_filename).name or "input_video.mp4"
        input_path = UPLOADS_DIR / f"{resolved_job_id}_{safe_name}"
        input_path.write_bytes(raw_video_bytes or b"V2B_DEMO_MP4_STREAM_" + resolved_job_id.encode("utf-8") * 128)

    template_path, profile_path = RETARGET_STUDIO.resolve_profile_for_pipeline(profile_id)

    hw = HardwareProfileContract(
        sliding_window_size=sliding_window_size,
        capture_mode=normalized_mode,
        max_humans=clamped_humans,
    )
    orchestrator = PipelineOrchestrator(hardware=hw)
    job_out_dir = OUTPUTS_DIR / resolved_job_id

    with _pipeline_slot(progress_callback, cancel_event):
        manifest = orchestrator.run_pipeline(
            job_id=resolved_job_id,
            video_path=input_path,
            output_dir=job_out_dir,
            progress_callback=progress_callback,
            prediction_dir=predictions,
            infer_video=uploaded_video is not None,
            **({"selected_actors": selected_actors} if selected_actors else {}),
            person_prompts=person_prompts,
            character_template=template_path,
            retarget_profile=profile_path,
            auto_gravity_align=bool(auto_gravity_align),
            keyframe_step=parse_keyframe_step(keyframe_step),
            solver_mode=parse_solver_mode(solver_mode),
            camera_mode=parse_camera_mode(camera_mode),
            pose_engine=normalize_pose_engine(pose_engine),
            cancel_event=cancel_event,
            isolate_colmap_subprocess=isolate_colmap_subprocess,
        )
        return _record_job_inputs(manifest.to_dict(), job_out_dir, input_path.name if use_sample else video_filename, profile_id)


def execute_multi_shot_job(
    source_video: Path,
    shots: list[dict],
    *,
    person_prompts: tuple[str, ...] = (),
    profile_id: str | None = None,
    auto_gravity_align: bool = True,
    keyframe_step: int = 15,
    solver_mode: str | None = None,
    camera_mode: str = "auto",
    pose_engine: str = "prompthmr",
    job_id: str | None = None,
    progress_callback: Callable[[str, int, float], None] | None = None,
    cancel_event: Event | None = None,
    isolate_colmap_subprocess: bool = True,
    shot_runner: Callable[..., tuple] | None = None,
    video_name: str | None = None,
) -> dict:
    """Execute a sequenced multi-shot pipeline job and enrich result with local/download asset paths."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    resolved_job_id = job_id or f"job_{uuid.uuid4().hex[:12]}"
    template_path, profile_path = RETARGET_STUDIO.resolve_profile_for_pipeline(profile_id)
    orchestrator = PipelineOrchestrator(hardware=HardwareProfileContract())
    job_out_dir = OUTPUTS_DIR / resolved_job_id

    with _pipeline_slot(progress_callback, cancel_event):
        res = orchestrator.run_multi_shot_pipeline(
            job_id=resolved_job_id,
            source_video_path=source_video,
            shots=shots,
            output_dir=job_out_dir,
            progress_callback=progress_callback,
            person_prompts=person_prompts,
            character_template=template_path,
            retarget_profile=profile_path,
            auto_gravity_align=bool(auto_gravity_align),
            keyframe_step=parse_keyframe_step(keyframe_step),
            solver_mode=parse_solver_mode(solver_mode),
            camera_mode=parse_camera_mode(camera_mode),
            pose_engine=normalize_pose_engine(pose_engine),
            cancel_event=cancel_event,
            isolate_colmap_subprocess=isolate_colmap_subprocess,
            shot_runner=shot_runner,
        )

        return _record_job_inputs(res, job_out_dir, video_name or source_video.name, profile_id)


class V2BRequestHandler(BaseHTTPRequestHandler):
    """零外部重依赖的高兼容 HTTP 服务端处理器（同时兼容 FastAPI/Uvicorn 挂载）。"""

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, status: int, exc_or_msg: Exception | str, extra: dict | None = None) -> None:
        payload = classify_pipeline_error(exc_or_msg)
        if extra:
            payload.update(extra)
        self._send_json(status, payload)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", ", ".join([
            "Content-Type", "Range", "X-V2B-Filename", "X-V2B-Video-Session-Id",
            "X-V2B-Selected-Actors", "X-V2B-Person-Prompts", "X-V2B-Retarget-Profile", "X-V2B-Auto-Gravity-Align",
            "X-V2B-Keyframe-Step", "X-V2B-Ignore-Shot-Cut", "X-V2B-Solver-Mode", "X-V2B-Camera-Mode",
            "X-V2B-Pose-Engine",
        ]))
        self.end_headers()

    def _allow_local_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True  # Native clients may omit Origin.
        try:
            parsed = urlparse(origin)
            host = parsed.hostname
            if parsed.scheme in {"http", "https"} and host and (
                host == "localhost" or ipaddress.ip_address(host).is_loopback
            ):
                return True
        except ValueError:
            pass
        self._send_error(403, "该接口仅接受本地客户端请求。")
        return False

    def _allow_loopback_client(self) -> bool:
        if not self._allow_local_origin():
            return False
        try:
            host = urlparse("//" + self.headers.get("Host", "")).hostname
            if host in ("localhost", "127.0.0.1", "::1") and ipaddress.ip_address(self.client_address[0]).is_loopback:
                return True
        except ValueError:
            pass
        self._send_error(403, "该接口仅接受回环地址请求。")
        return False

    def do_DELETE(self) -> None:  # noqa: N802
        if not self._allow_local_origin():
            return
        path = unquote(urlparse(self.path).path)
        try:
            if match := re.fullmatch(r"/api/retarget/(profiles|models)/([^/]+)", path):
                kind, item_id = match.groups()
                with RETARGET_LOCK:
                    if kind == "profiles":
                        RETARGET_STUDIO.delete_profile(item_id)
                        result = {"ok": True, "deleted_profile_id": item_id}
                    else:
                        RETARGET_STUDIO.delete_model(item_id)
                        result = {"ok": True, "deleted_model_id": item_id}
            elif match := re.fullmatch(r"/api/jobs/([^/]+)", path):
                job_id = match[1]
                output_dir = _job_dir(job_id)
                with RESOURCE_LOCK:
                    if JOB_MANAGER.is_job_in_use(job_id):
                        self._send_error(409, "任务仍在运行或正被重新烘焙使用。")
                        return
                    upload_dir = _safe_child(UPLOADS_DIR, job_id)
                    is_saved = (output_dir / "pipeline_manifest.json").is_file()
                    is_partial = job_id.startswith("job_") and (output_dir.is_dir() or upload_dir.is_dir())
                    if not (is_saved or is_partial or JOB_MANAGER.get(job_id)):
                        raise FileNotFoundError(f"Job not found: {job_id}")
                    for folder in (output_dir, upload_dir):
                        if folder.is_dir() and not (folder == upload_dir and job_id.startswith("src_")):
                            shutil.rmtree(folder)
                    JOB_MANAGER.forget(job_id)
                result = {"ok": True, "deleted_job_id": job_id}
            else:
                self._send_json(404, {"error": "Unknown DELETE endpoint"})
                return
        except ValueError as exc:
            self._send_error(400, exc)
        except FileNotFoundError as exc:
            self._send_error(404, exc)
        except OSError as exc:
            self._send_error(500, exc)
        else:
            self._send_json(200, result)

    def _send_video(self, target: Path, mime: str) -> None:
        size = target.stat().st_size
        first, last = 0, size - 1
        requested = self.headers.get("Range")
        if requested:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
            if match and any(match.groups()):
                start, end = match.groups()
                first = int(start) if start else max(0, size - int(end))
                last = min(last, int(end)) if start and end else last
            if not match or not any(match.groups()) or first > last:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return

        self.send_response(206 if requested else 200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(last - first + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Access-Control-Allow-Origin", "*")
        if requested:
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.end_headers()
        with target.open("rb") as source:
            source.seek(first)
            remaining = last - first + 1
            try:
                while remaining and (data := source.read(min(remaining, 64 * 1024))):
                    self.wfile.write(data)
                    remaining -= len(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        if path in ("/", "/index.html"):
            index_file = WEB_UI_DIR / "index.html"
            data = index_file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path in ("/retarget_studio.js", "/retarget_studio.css", "/shot_slicer.js"):
            static_file = (WEB_UI_DIR / path.lstrip("/")).resolve()
            if static_file.is_file() and static_file.parent == WEB_UI_DIR.resolve():
                ctype = "application/javascript; charset=utf-8" if path.endswith(".js") else "text/css; charset=utf-8"
                data = static_file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

        if path == "/api/blender/live/addon.py":
            data = LIVE_ADDON.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/x-python; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="v2b_live_link_addon.py"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/blender/live/status":
            try:
                self._send_json(200, probe_live_blender(parse_qs(parsed.query).get("port", [9876])[0]))
            except ValueError as exc:
                self._send_error(400, exc)
            return

        if path == "/api/engines/status":
            self._send_json(200, inspect_all_engines())
            return
        if path == "/api/health":
            blender_exe = _find_blender_executable()
            gpu = _detect_gpu_profile()
            active = JOB_MANAGER.active()
            self._send_json(
                200,
                {
                    "status": "ok",
                    "version": "2.3.4",
                    "engines": inspect_all_engines(),
                    "gpu_profile": f"{gpu['name']} ({gpu['total_vram_mb']} MB VRAM)" if gpu["available"]
                    else "CPU / 未检测到 CUDA GPU",
                    "gpu_info": gpu,
                    "hard_limit_vram_mb": _hard_limit_vram_mb(gpu),
                    "active_job_id": active["job_id"] if active else None,
                    "blender_available": blender_exe is not None,
                    "outputs_dir": str(OUTPUTS_DIR.resolve()),
                },
            )
            return

        if match := re.fullmatch(r"/api/video/session/([^/]+)/source\.mp4", path):
            try:
                with _video_session(match[1]) as (source, _meta):
                    self._send_video(source, "video/mp4")
            except (OSError, TypeError, ValueError):
                self._send_json(404, {"error": "Source video session not found"})
            return

        if path == "/api/storage/summary":
            self._send_json(200, _storage_summary())
            return
        if path == "/api/weights/status":
            weights_root = resolve_weights_root(REPO_ROOT, DATA_DIR)
            self._send_json(
                200,
                {
                    "weights": inspect_weights_status(weights_root),
                    "download": WEIGHTS_DOWNLOAD_MANAGER.snapshot(),
                },
            )
            return
        if path == "/api/jobs":
            self._send_json(200, {"jobs": _job_history()})
            return
        if path == "/api/jobs/active":
            self._send_json(200, {"active_job": JOB_MANAGER.active()})
            return
        if match := re.fullmatch(r"/api/jobs/([^/]+)/manifest", path):
            try:
                self._send_json(200, _load_job_manifest(match[1]))
            except (OSError, ValueError, TypeError, AttributeError):
                self._send_error(404, f"Job manifest not found: {match[1]}")
            return

        if path.startswith("/api/jobs/"):
            parts = path.strip("/").split("/")
            if len(parts) == 3:
                job_id = parts[2]
                snapshot = JOB_MANAGER.get(job_id)
                if snapshot is None:
                    self._send_json(404, {"error": f"Job not found: {job_id}"})
                    return
                self._send_json(200, snapshot)
                return

        if path == "/api/retarget/poses":
            self._send_json(200, RETARGET_STUDIO.list_poses_and_clips())
            return

        if path == "/api/retarget/models":
            self._send_json(200, {"models": RETARGET_STUDIO.list_models()})
            return

        if path == "/api/retarget/profiles":
            self._send_json(
                200,
                {
                    "profiles": RETARGET_STUDIO.list_profiles(),
                    "builtin_ik_capabilities": default_rigify_profile()["ik_capabilities"],
                    "builtin_solver_mode": "fk",
                },
            )
            return

        if path.startswith("/api/retarget/profiles/"):
            parts = path.strip("/").split("/")
            if len(parts) == 4:
                profile_id = parts[3]
                params = parse_qs(parsed.query)
                try:
                    profile = RETARGET_STUDIO.get_profile(profile_id)
                except (ValueError, FileNotFoundError) as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                if params.get("download") == ["1"]:
                    body = json.dumps(profile, indent=2, ensure_ascii=False).encode("utf-8")
                    safe_dl = re.sub(r'[^A-Za-z0-9_\-]', '_', profile.get("profile_id", "profile"))
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Disposition", f'attachment; filename="{safe_dl}.retarget.json"')
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self._send_json(200, {"profile": profile})
                return

        if path.startswith("/api/retarget/previews/"):
            parts = path.strip("/").split("/")
            if len(parts) == 5:
                _, _, _, session_id, filename = parts
                target = (RETARGET_STUDIO.previews_dir / session_id / filename).resolve()
                if target.is_file() and RETARGET_STUDIO.previews_dir.resolve() in target.parents:
                    mime, _ = mimetypes.guess_type(target.name)
                    data = target.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", mime or "image/png")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

        if path.startswith("/api/assets/"):
            parts = path.strip("/").split("/")
            if len(parts) == 4:
                _, _, job_id, filename = parts
                target = (OUTPUTS_DIR / job_id / filename).resolve()
                if target.is_file() and OUTPUTS_DIR.resolve() in target.parents:
                    mime, _ = mimetypes.guess_type(target.name)
                    if mime and mime.startswith("video/"):
                        self._send_video(target, mime)
                        return
                    data = target.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", mime or "application/octet-stream")
                    self.send_header(
                        "Content-Disposition", f'attachment; filename="{target.name}"'
                    )
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

        self._send_json(404, {"error": f"Route not found: {path}"})

    def _stream_upload_to_file(self, destination_path: Path, size: int) -> None:
        self.connection.settimeout(30)
        try:
            with destination_path.open("xb") as destination:
                remaining = size
                while remaining:
                    data = self.rfile.read(min(remaining, 1024 * 1024))
                    if not data:
                        raise ValueError("视频上传中断，请重试。")
                    destination.write(data)
                    remaining -= len(data)
        finally:
            self.connection.settimeout(None)

    def _video_upload_size(self) -> int | None:
        if self.headers.get_content_type() not in {"video/mp4", "application/octet-stream"}:
            self._send_error(415, "请选择 MP4 视频。", {"error_code": "INVALID_VIDEO_FORMAT"})
            return None
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= MAX_UPLOAD_BYTES:
            self._send_error(413, "视频必须小于或等于 128 MiB，且不能为空。", {"error_code": "VIDEO_TOO_LARGE"})
            return None
        return size

    def _upload_filename(self, default: str) -> str:
        name = unquote(self.headers.get("X-V2B-Filename") or default, encoding="utf-8", errors="replace")
        return Path(name.replace("\\", "/")).name or default

    def _send_preflight_failure(
        self, report: dict, issue: dict, *, include_cuts: bool = False, status: int = 422,
    ) -> None:
        payload = {
            "error_code": issue["code"], "error_title": issue["title"], "error": issue["message"],
            "suggestions": issue.get("suggestions", []), "preflight": report,
        }
        if include_cuts:
            payload["shot_cuts"] = report.get("shot_cuts", [])
        self._send_json(status, payload)

    @staticmethod
    def _cut_payload(report: dict) -> dict:
        total_frames = int((report.get("meta") or {}).get("frame_count") or 0)
        cuts = report.get("shot_cuts") or []
        return {"shot_cuts": cuts, "default_shots": build_default_shots_from_cuts(total_frames, cuts)}

    def _process_video_session(self, *, preflight_only: bool = False, local_source: Path | None = None) -> None:
        size = self._video_upload_size() if local_source is None else None
        if size is None and local_source is None:
            return
        session_id = f"src_{uuid.uuid4().hex[:12]}"
        filename = local_source.name if local_source else self._upload_filename("source.mp4")
        try:
            UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            temp = TemporaryDirectory(prefix=".video-", dir=UPLOADS_DIR)
        except OSError as exc:
            self._send_error(500, exc)
            return
        with temp as temp_dir:
            folder = Path(temp_dir) / session_id
            folder.mkdir()
            video_path = folder / "source.mp4"
            try:
                if local_source is None:
                    self._stream_upload_to_file(video_path, size)
                else:
                    try:
                        os.link(local_source, video_path)
                    except OSError:
                        video_path = local_source
                report = analyze_video_preflight(video_path, max_bytes=MAX_LOCAL_VIDEO_BYTES) if local_source else (
                    analyze_video_preflight(video_path)
                )
            except (ValueError, OSError) as exc:
                temp.cleanup()
                self._send_error(400, exc)
                return

            fatal = next((err for err in report.get("errors", []) if err.get("code") != "MULTI_SHOT_DETECTED"), None)
            if fatal:
                temp.cleanup()
                if preflight_only:
                    self._send_json(200, report)
                else:
                    status = 415 if local_source and fatal["code"] == "INVALID_VIDEO_FORMAT" else 422
                    self._send_preflight_failure(report, fatal, status=status)
                return

            meta = {
                "video_session_id": session_id,
                "filename": filename,
                "meta": report.get("meta") or {},
                "shot_cuts": report.get("shot_cuts") or [],
                "preflight": report,
            }
            if local_source:
                meta["source_path"] = str(local_source)
            if preflight_only:
                payload = {**report, "video_session_id": session_id}
            else:
                payload = {
                    "video_session_id": session_id, "filename": filename, "meta": meta["meta"],
                    "video_url": f"/api/video/session/{session_id}/source.mp4", **self._cut_payload(report),
                    "filmstrip": extract_filmstrip_thumbnails(video_path, max_thumbs=24, thumb_height=72),
                    "warnings": report.get("warnings") or [], "errors": [],
                }
            (folder / "session_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            with RESOURCE_LOCK:
                folder.rename(UPLOADS_DIR / session_id)
        self._send_json(200, payload)

    def _process_upload(self, *, async_mode: bool = False) -> None:
        if not self._allow_loopback_client():
            return
        try:
            options = {
                "person_prompts": parse_person_prompts(self.headers.get("X-V2B-Person-Prompts")),
                "auto_gravity_align": parse_bool_flag(self.headers.get("X-V2B-Auto-Gravity-Align"), default=True),
                "keyframe_step": parse_keyframe_step(self.headers.get("X-V2B-Keyframe-Step"), default=15),
                "solver_mode": parse_solver_mode(self.headers.get("X-V2B-Solver-Mode")),
                "camera_mode": parse_camera_mode(self.headers.get("X-V2B-Camera-Mode"), default="auto"),
                "pose_engine": normalize_pose_engine(self.headers.get("X-V2B-Pose-Engine")),
                "profile_id": (self.headers.get("X-V2B-Retarget-Profile") or "").strip() or None,
            }
            actor_header = self.headers.get("X-V2B-Selected-Actors")
            if actor_header:
                options["selected_actors"] = normalize_selected_actors(json.loads(unquote(actor_header)))
            ignore_shot_cut = parse_bool_flag(self.headers.get("X-V2B-Ignore-Shot-Cut"), default=False)
        except ValueError as exc:
            self._send_error(400, exc)
            return
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        session_id = self.headers.get("X-V2B-Video-Session-Id") if async_mode else None
        if session_id is not None:
            try:
                with _video_session(session_id) as (video, meta):
                    preflight = meta.get("preflight")
                    if not isinstance(preflight, dict):
                        preflight = analyze_video_preflight(video, max_bytes=MAX_LOCAL_VIDEO_BYTES)
                    options["video_filename"] = meta.get("filename") or video.name
                    self._run_uploaded_video(job_id, video, preflight, options, ignore_shot_cut,
                                             async_mode=True, session_id=session_id)
            except FileNotFoundError as exc:
                self._send_error(404, exc)
            except (ValueError, TypeError, OSError) as exc:
                self._send_error(400, exc)
            return

        size = self._video_upload_size()
        if size is None:
            return
        folder = UPLOADS_DIR / job_id
        video = folder / "input.mp4"
        options["video_filename"] = self._upload_filename(video.name)
        try:
            folder.mkdir(parents=True)
            self._stream_upload_to_file(video, size)
            preflight = analyze_video_preflight(video)
        except (ValueError, OSError) as exc:
            shutil.rmtree(folder, ignore_errors=True)
            self._send_error(400, exc)
            return
        self._run_uploaded_video(job_id, video, preflight, options, ignore_shot_cut, async_mode=async_mode)

    def _run_uploaded_video(
        self, job_id: str, video: Path, preflight: dict, options: dict, ignore_shot_cut: bool, *,
        async_mode: bool, session_id: str | None = None,
    ) -> None:
        blocking = next((err for err in preflight.get("errors", [])
                         if not (ignore_shot_cut and err.get("code") == "MULTI_SHOT_DETECTED")), None)
        if blocking is not None:
            if session_id is None:
                shutil.rmtree(video.parent)
            self._send_preflight_failure(preflight, blocking, include_cuts=True)
            return

        if async_mode:
            snapshot = JOB_MANAGER.submit(
                job_id,
                lambda on_prog, cancel_ev: execute_video_to_blender_job(
                    uploaded_video=video,
                    job_id=job_id,
                    progress_callback=on_prog,
                    cancel_event=cancel_ev,
                    isolate_colmap_subprocess=True,
                    **options,
                ),
                preflight=preflight,
                upload_session_id=session_id,
                video_name=options["video_filename"],
            )
            self._send_json(202, snapshot)
            return

        try:
            result = execute_video_to_blender_job(
                uploaded_video=video,
                job_id=job_id,
                isolate_colmap_subprocess=True,
                **options,
            )
            result["preflight"] = preflight
        except (ValueError, FileNotFoundError) as exc:
            self._send_error(422, exc)
        except (OSError, RuntimeError) as exc:
            self._send_error(500, exc)
        else:
            self._send_json(200, result)

    def _read_json_body(self) -> dict:
        try:
            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"
            data = json.loads(raw_body)
            return data if isinstance(data, dict) else {}
        except (ValueError, UnicodeError):
            return {}

    def _process_model_upload(self) -> None:
        raw_filename = unquote(self.headers.get("X-V2B-Filename") or "character.blend", encoding="utf-8", errors="replace")
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= MAX_MODEL_UPLOAD_BYTES:
            self._send_error(413, "角色模型文件不能为空，且不能超过 256 MiB。")
            return
        try:
            self.connection.settimeout(60)
            chunks: list[bytes] = []
            remaining = size
            while remaining:
                chunk = self.rfile.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError("模型文件上传中断，请重试。")
                chunks.append(chunk)
                remaining -= len(chunk)
            raw_bytes = b"".join(chunks)
        except (ValueError, OSError) as exc:
            self._send_error(400, exc)
            return
        finally:
            self.connection.settimeout(None)

        try:
            with RETARGET_LOCK:
                result = RETARGET_STUDIO.save_uploaded_model(raw_filename, raw_bytes)
        except ValueError as exc:
            self._send_error(400, exc)
        except (OSError, RuntimeError) as exc:
            self._send_error(500, exc)
        else:
            self._send_json(200, result)

    def _process_redetect_cuts(self, session_id: str) -> None:
        raw = self._read_json_body().get("sensitivity", 0.5)
        try:
            sensitivity = float(raw)
            if isinstance(raw, bool) or not 0.1 <= sensitivity <= 1.0:
                raise ValueError
        except (TypeError, ValueError):
            self._send_error(400, "切镜灵敏度必须在 0.1 到 1.0 之间。")
            return
        try:
            with _video_session(session_id) as (source, _meta):
                report = analyze_video_preflight(source, max_bytes=MAX_LOCAL_VIDEO_BYTES, cut_sensitivity=sensitivity)
        except FileNotFoundError as exc:
            self._send_error(404, exc)
            return
        except (TypeError, ValueError, OSError) as exc:
            self._send_error(400, exc)
            return
        fatal = next((err for err in report.get("errors", []) if err.get("code") != "MULTI_SHOT_DETECTED"), None)
        if fatal:
            self._send_preflight_failure(report, fatal)
        else:
            self._send_json(200, self._cut_payload(report))

    def _process_run_shots(self) -> None:
        if not self._allow_loopback_client():
            return
        req = self._read_json_body()
        session_id = str(req.get("video_session_id") or "").strip()
        try:
            with _video_session(session_id) as (source_video, meta):
                options = {
                    "auto_gravity_align": parse_bool_flag(req.get("auto_gravity_align"), default=True),
                    "keyframe_step": parse_keyframe_step(req.get("keyframe_step"), default=15),
                    "solver_mode": parse_solver_mode(req.get("solver_mode")),
                    "camera_mode": parse_camera_mode(req.get("camera_mode"), default="auto"),
                    "pose_engine": normalize_pose_engine(req.get("pose_engine")),
                    "profile_id": (str(req["profile_id"]).strip() or None) if req.get("profile_id") else None,
                }
                raw_prompts = req.get("person_prompts")
                if isinstance(raw_prompts, str):
                    raw_prompts = raw_prompts.splitlines()
                if isinstance(raw_prompts, list):
                    options["person_prompts"] = tuple(str(p).strip() for p in raw_prompts if str(p).strip())
                shots_payload = req.get("shots")
                total_frames = int((meta.get("meta") or {}).get("frame_count") or 0)
                if total_frames > 0:
                    parse_shot_plan(shots_payload, total_frames)
                job_id = f"job_{uuid.uuid4().hex[:12]}"
                video_name = meta.get("filename") or source_video.name
                snapshot = JOB_MANAGER.submit(
                    job_id,
                    lambda on_prog, cancel_ev: execute_multi_shot_job(
                        source_video=source_video, shots=shots_payload, job_id=job_id,
                        progress_callback=on_prog, cancel_event=cancel_ev,
                        isolate_colmap_subprocess=True, video_name=video_name, **options,
                    ),
                    upload_session_id=session_id,
                    video_name=video_name,
                )
        except FileNotFoundError as exc:
            self._send_error(404, exc)
        except (ValueError, TypeError, OSError) as exc:
            self._send_error(400, exc)
        else:
            self._send_json(202, snapshot)

    def _process_rebake(self, source_job_id: str) -> None:
        if not self._allow_local_origin():
            return
        req = self._read_json_body()
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        try:
            source_dir = _job_dir(source_job_id)
            output_dir = _job_dir(job_id)
            keyframe_step = parse_keyframe_step(req["keyframe_step"]) if req.get("keyframe_step") is not None else None
            solver_mode = parse_solver_mode(req.get("solver_mode"))
            with RESOURCE_LOCK:
                source_snapshot = JOB_MANAGER.get(source_job_id)
                if source_snapshot and source_snapshot["status"] in ACTIVE_JOB_STATUSES:
                    self._send_error(409, "源任务仍在运行。")
                    return
                manifest = _load_job_manifest(source_job_id)
                if not can_rebake_manifest(source_dir, manifest):
                    self._send_error(422, "源工程缺少重烘焙所需的轨迹、姿态、场景或参考视频。")
                    return
                profile_id = req.get("profile_id", manifest.get("retarget_profile_id")) or None
                if profile_id is not None and (
                    not isinstance(profile_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", profile_id)
                ):
                    raise ValueError("无效的映射方案 ID。")
                template, profile = RETARGET_STUDIO.resolve_profile_for_pipeline(profile_id)
                if "profile_id" not in req and solver_mode is None:
                    solver_mode = (manifest.get("export_options") or {}).get("solver_mode")
                video_name = manifest.get("video_name") or Path(manifest["video_meta"].get("video_path") or "").name

                def worker(on_progress, cancel_event):
                    with _pipeline_slot(on_progress, cancel_event):
                        result = PipelineOrchestrator().rebake_from_existing_job(
                            source_dir, output_dir, job_id=job_id, character_template=template,
                            retarget_profile=profile, keyframe_step=keyframe_step, solver_mode=solver_mode,
                            progress_callback=on_progress, cancel_event=cancel_event,
                        )
                        return _record_job_inputs(result, output_dir, video_name, profile_id)

                snapshot = JOB_MANAGER.submit(job_id, worker, source_job_id=source_job_id, video_name=video_name)
        except FileNotFoundError as exc:
            self._send_error(404, exc)
        except (ValueError, TypeError, AttributeError) as exc:
            self._send_error(400, exc)
        except OSError as exc:
            self._send_error(500, exc)
        else:
            self._send_json(202, snapshot)

    def _process_storage_cleanup(self) -> None:
        if not self._allow_local_origin():
            return
        scope = self._read_json_body().get("scope")
        if scope not in ("temp_uploads", "previews", "all_cache"):
            self._send_error(400, "无效的缓存清理范围。")
            return
        released = 0
        try:
            if scope in ("temp_uploads", "all_cache"):
                released += cleanup_stale_upload_sessions(max_age_hours=0)
            if scope in ("previews", "all_cache") and RETARGET_LOCK.acquire(blocking=False):
                try:
                    previews = RETARGET_STUDIO.previews_dir
                    if _safe_child(previews.parent, previews.name).is_dir():
                        size = _storage_stats(previews)["bytes"]
                        shutil.rmtree(previews)
                        released += size
                finally:
                    RETARGET_LOCK.release()
        except (ValueError, OSError) as exc:
            self._send_error(500, exc)
            return
        self._send_json(200, {"released_bytes": released, "summary": _storage_summary()})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        detect = re.fullmatch(r"/api/video/session/([^/]+)/detect-people", parsed.path)
        if detect or parsed.path in ("/api/blender/live/install-addon", "/api/blender/live/sync"):
            if not self._allow_loopback_client():
                return
            try:
                req = self._read_json_body()
                if detect:
                    session = detect.group(1)
                    if not SESSION_ID_RE.fullmatch(session):
                        raise FileNotFoundError("视频会话不存在。")
                    with _video_session(session) as (video, meta):
                        count = int((meta.get("meta") or {}).get("frame_count") or 0)
                        frame = req.get("frame_index", 0)
                        if type(frame) is not int or count <= 0:
                            raise ValueError("无效的视频帧号或会话元数据。")
                        result = detect_people_in_video_frame(video, max(0, min(frame, count - 1)),
                                                              cache_dir=_safe_child(UPLOADS_DIR, session))
                elif parsed.path.endswith("/sync"):
                    if "blend_path" in req:
                        raise ValueError("同步接口仅接受任务 ID。")
                    result = sync_live_job(req.get("job_id"), req.get("port", 9876), req.get("mode", "replace_v2b"))
                else:
                    result = install_live_link_addon(LIVE_ADDON)
            except FileNotFoundError as exc:
                self._send_error(404, exc)
            except (ValueError, TypeError) as exc:
                self._send_error(400, exc)
            except ActorDetectorUnavailable as exc:
                self._send_error(503, exc)
            except (RuntimeError, OSError) as exc:
                self._send_error(502, exc)
            else:
                self._send_json(200, result)
            return

        if parsed.path == "/api/retarget/models/upload":
            self._process_model_upload()
            return

        if parsed.path == "/api/retarget/models/inspect":
            req = self._read_json_body()
            model_id = str(req.get("model_id") or "builtin_human_model")
            armature_name = str(req.get("armature_name") or "")
            try:
                with RETARGET_LOCK:
                    result = RETARGET_STUDIO.inspect_model(model_id, armature_name=armature_name)
            except (ValueError, FileNotFoundError) as exc:
                self._send_error(400, exc)
            except (OSError, RuntimeError) as exc:
                self._send_error(500, exc)
            else:
                self._send_json(200, result)
            return

        if parsed.path == "/api/retarget/preview":
            req = self._read_json_body()
            profile = req.get("profile")
            if not isinstance(profile, dict):
                self._send_error(400, "缺少映射参数配置 profile。")
                return
            try:
                with RETARGET_LOCK:
                    result = RETARGET_STUDIO.run_preview(
                        profile,
                        pose_id=str(req.get("pose_id") or "standing"),
                        clip_id=(str(req["clip_id"]).strip() or None) if req.get("clip_id") else None,
                        actor_id=(str(req["actor_id"]).strip() or None) if req.get("actor_id") else None,
                        frame_idx=int(req.get("frame_idx", 0)),
                        render_size=int(req.get("render_size", 512)),
                        test_yaw_deg=float(req.get("test_yaw_deg", 0.0)),
                    )
            except (ValueError, FileNotFoundError) as exc:
                self._send_error(400, exc)
            except (OSError, RuntimeError) as exc:
                self._send_error(500, exc)
            else:
                self._send_json(200, result)
            return

        if parsed.path in ("/api/retarget/profiles/save", "/api/retarget/profiles/import"):
            req = self._read_json_body()
            profile = req.get("profile") if isinstance(req.get("profile"), dict) else req
            try:
                with RETARGET_LOCK:
                    saved = RETARGET_STUDIO.save_profile(profile)
            except (ValueError, FileNotFoundError) as exc:
                self._send_error(400, exc)
            except (OSError, RuntimeError) as exc:
                self._send_error(500, exc)
            else:
                self._send_json(200, saved)
            return

        if parsed.path == "/api/pipeline/preflight":
            self._process_video_session(preflight_only=True)
            return
        if parsed.path == "/api/video/session":
            self._process_video_session()
            return
        if parsed.path == "/api/video/session/from-local":
            if not ipaddress.ip_address(self.client_address[0]).is_loopback:
                self._send_error(403, "仅本机可以导入本地视频。")
                return
            if not self._allow_local_origin():
                return
            try:
                source = _local_video_path(self._read_json_body().get("file_path"))
            except TypeError as exc:
                self._send_error(415, exc, {"error_code": "INVALID_VIDEO_FORMAT"})
            except (ValueError, OSError, RuntimeError) as exc:
                self._send_error(400, exc)
            else:
                self._process_video_session(local_source=source)
            return
        if match := re.fullmatch(r"/api/video/session/([^/]+)/redetect-cuts", unquote(parsed.path)):
            self._process_redetect_cuts(match[1])
            return
        if match := re.fullmatch(r"/api/jobs/([^/]+)/rebake", unquote(parsed.path)):
            self._process_rebake(match[1])
            return
        if parsed.path == "/api/storage/cleanup":
            self._process_storage_cleanup()
            return
        if parsed.path == "/api/weights/download":
            if not self._allow_local_origin():
                return
            req = self._read_json_body()
            weights_root = resolve_weights_root(REPO_ROOT, DATA_DIR)
            pip_index_url = str(req.get("pip_index_url") or DEFAULT_PIP_INDEX).strip() or DEFAULT_PIP_INDEX
            raw_items = req.get("items")
            items = [str(item).strip() for item in raw_items if str(item).strip()] if isinstance(raw_items, list) else None
            try:
                snap = WEIGHTS_DOWNLOAD_MANAGER.start(
                    weights_root,
                    pip_index_url=pip_index_url,
                    items=items,
                )
            except (ValueError, OSError) as exc:
                self._send_error(400, exc)
                return
            if snap is None:
                self._send_error(409, "已有权重下载任务正在进行中。")
                return
            self._send_json(202, {"weights": inspect_weights_status(weights_root), "download": snap})
            return
        if parsed.path == "/api/weights/cancel":
            if not self._allow_local_origin():
                return
            snap = WEIGHTS_DOWNLOAD_MANAGER.cancel()
            weights_root = resolve_weights_root(REPO_ROOT, DATA_DIR)
            self._send_json(200, {"weights": inspect_weights_status(weights_root), "download": snap})
            return
        if parsed.path in ("/api/jobs/run-shots", "/api/jobs/multi-shot"):
            self._process_run_shots()
            return
        if parsed.path == "/api/jobs/upload":
            self._process_upload(async_mode=True)
            return
        if parsed.path in ("/api/jobs/run", "/api/jobs/sample"):
            req = self._read_json_body()
            try:
                auto_gravity_align = parse_bool_flag(req.get("auto_gravity_align"), default=True)
                keyframe_step = parse_keyframe_step(req.get("keyframe_step"), default=15)
                solver_mode = parse_solver_mode(req.get("solver_mode"))
                camera_mode = parse_camera_mode(req.get("camera_mode"), default="auto")
                pose_engine = normalize_pose_engine(req.get("pose_engine"))
                sliding_window = int(req.get("sliding_window_size", 64))
                max_humans = int(req.get("max_humans", 3))
            except (ValueError, TypeError) as exc:
                self._send_error(400, exc)
                return
            job_id = f"job_{uuid.uuid4().hex[:12]}"
            video_name = str(req.get("video_name") or "input_capture.mp4")
            capture_mode = str(req.get("capture_mode", "single"))
            use_sample = parsed.path == "/api/jobs/sample" or req.get("source") == "sample"
            profile_id = (str(req["profile_id"]).strip() or None) if req.get("profile_id") else None
            snapshot = JOB_MANAGER.submit(
                job_id,
                lambda on_prog, cancel_ev: execute_video_to_blender_job(
                    video_filename=video_name,
                    sliding_window_size=sliding_window,
                    capture_mode=capture_mode,
                    max_humans=max_humans,
                    use_sample=use_sample,
                    profile_id=profile_id,
                    auto_gravity_align=auto_gravity_align,
                    keyframe_step=keyframe_step,
                    solver_mode=solver_mode,
                    camera_mode=camera_mode,
                    pose_engine=pose_engine,
                    job_id=job_id,
                    progress_callback=on_prog,
                    cancel_event=cancel_ev,
                    isolate_colmap_subprocess=True,
                ),
                video_name=SAMPLE_VIDEO_PATH.name if use_sample else video_name,
            )
            self._send_json(202, snapshot)
            return
        if parsed.path.startswith("/api/jobs/") and parsed.path.endswith("/cancel"):
            parts = parsed.path.strip("/").split("/")
            if len(parts) == 4 and parts[3] == "cancel":
                snapshot = JOB_MANAGER.cancel(parts[2])
                if snapshot is None:
                    self._send_json(404, {"error": f"Job not found: {parts[2]}"})
                    return
                self._send_json(200, snapshot)
                return
        if parsed.path == "/api/pipeline/upload":
            params = parse_qs(parsed.query, keep_blank_values=True)
            if params.get("backend", ["image"]) != ["image"] or "scene" in params:
                self._send_error(400, "视频上传仅支持 ByteTrack、PromptHMR 单帧推理和 COLMAP 运镜。")
                return
            self._process_upload(async_mode=False)
            return
        if parsed.path == "/api/pipeline/run":
            req = self._read_json_body()

            try:
                auto_gravity_align = parse_bool_flag(req.get("auto_gravity_align"), default=True)
                keyframe_step = parse_keyframe_step(req.get("keyframe_step"), default=15)
                solver_mode = parse_solver_mode(req.get("solver_mode"))
                camera_mode = parse_camera_mode(req.get("camera_mode"), default="auto")
                result = execute_video_to_blender_job(
                    video_filename=req.get("video_name", "input_capture.mp4"),
                    sliding_window_size=int(req.get("sliding_window_size", 64)),
                    capture_mode=str(req.get("capture_mode", "single")),
                    max_humans=int(req.get("max_humans", 3)),
                    use_sample=req.get("source") == "sample",
                    profile_id=(str(req["profile_id"]).strip() or None) if req.get("profile_id") else None,
                    auto_gravity_align=auto_gravity_align,
                    keyframe_step=keyframe_step,
                    solver_mode=solver_mode,
                    camera_mode=camera_mode,
                    pose_engine=normalize_pose_engine(req.get("pose_engine")),
                )
            except (ValueError, FileNotFoundError) as exc:
                self._send_error(400, exc)
                return
            except (OSError, RuntimeError) as exc:
                self._send_error(500, exc)
                return
            self._send_json(200, result)
            return

        self._send_json(404, {"error": "Unknown POST endpoint"})


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), V2BRequestHandler)
    Thread(target=cleanup_stale_upload_sessions, name="v2b-cleanup-uploads", daemon=True).start()
    print("=" * 72)
    print(f"[V2B-ClayEngine Studio] 服务已启动: http://{host}:{port}")
    print("=" * 72)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[V2B-ClayEngine] 正在关闭服务...")
        server.server_close()


if __name__ == "__main__":
    run_server(
        host=os.environ.get("V2B_HOST", "127.0.0.1"),
        port=int(os.environ.get("V2B_PORT", "8000")),
    )
