"""Run video inference in an isolated PromptHMR environment."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
import threading
import time
from typing import Callable

from ..core.base_stage import JobCancelledError


ROOT = Path(__file__).resolve().parents[3]
WORKER = ROOT / "scripts" / "run_prompthmr.py"

_RE_YOLO_PROGRESS = re.compile(r"YOLO tracking\s+(\d+)\s*/\s*(\d+)")
_RE_PHMR_START = re.compile(r"Running the PromptHMR image model for\s+(\d+)\s+tracked people")
_RE_PHMR_FRAME = re.compile(r"PromptHMR frames\s+(\d+)\s*/\s*(\d+)")


def _terminate_process_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt" and proc.pid:
            subprocess.run(
                ["taskkill", "/pid", str(proc.pid), "/T", "/F"],
                capture_output=True, check=False, timeout=5,
            )
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _prompthmr_runtime(required: str):
    configured_root = os.getenv("V2B_PROMPTHMR_IMAGE_ROOT") or os.getenv("V2B_PROMPTHMR_ROOT")
    configured_python = os.getenv("V2B_PROMPTHMR_IMAGE_PYTHON") or os.getenv("V2B_PROMPTHMR_PYTHON")
    data_dir = Path(os.environ["V2B_DATA_DIR"]).resolve() if os.environ.get("V2B_DATA_DIR", "").strip() else ROOT
    local_models = sorted(ROOT.glob("prompthmr-repair-*"))
    data_models = sorted(data_dir.glob("prompthmr-repair-*")) + [data_dir / "weights" / "PromptHMR"]
    default_cwd = ROOT / "weights" / "PromptHMR"
    for cand in [*local_models, *data_models]:
        if (cand / required).is_file():
            default_cwd = cand
            break
    cwd = Path(configured_root).resolve() if configured_root else default_cwd
    if not (cwd / required).is_file():
        raise RuntimeError(f"PromptHMR runtime missing {required}; set V2B_PROMPTHMR_IMAGE_ROOT")
    conda_root = Path(os.environ.get("CONDA_EXE", sys.executable)).resolve()
    base = conda_root.parent.parent if conda_root.parent.name.lower() in {"scripts", "bin"} else conda_root.parent
    candidate = base / "envs" / "prompthmr" / ("python.exe" if os.name == "nt" else "bin/python")
    python = configured_python or (str(candidate) if candidate.is_file() else sys.executable)
    return python, cwd


def _prompthmr_command(video: Path, work: Path, *, keyframe_step: int = 1):
    python, cwd = _prompthmr_runtime("data/pretrain/phmr/checkpoint.ckpt")
    command = [python, "-u", str(WORKER), str(video.resolve()), str(work), "--keyframe-step", str(max(1, int(keyframe_step)))]
    return command, cwd


def run_video_inference(
    video: Path,
    output: Path,
    on_export,
    *,
    selected_actors: list[dict] | None = None,
    person_prompts: tuple[str, ...] = (),
    auto_gravity_align: bool = True,
    keyframe_step: int = 1,
    camera_mode: str = "auto",
    progress_callback: Callable[[str, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    isolate_colmap_subprocess: bool = False,
):
    if not video.is_file():
        raise ValueError(f"Video not found: {video}")
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("任务已被用户取消。")
    log = output / "prompthmr.log"

    def emit(msg: str, pct: int) -> None:
        if progress_callback:
            progress_callback(msg, pct)

    t_phmr_start = time.perf_counter()
    with TemporaryDirectory(prefix=".inference-", dir=output) as temp:
        work = Path(temp).resolve()
        if selected_actors:
            from .actor_picker import normalize_selected_actors
            (work / "selected_actors.json").write_text(json.dumps(normalize_selected_actors(selected_actors)), encoding="utf-8")
        if person_prompts:
            (work / "person_prompts.json").write_text(json.dumps(person_prompts, ensure_ascii=False), encoding="utf-8")
        command, cwd = _prompthmr_command(video, work, keyframe_step=keyframe_step)
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "YOLO_CONFIG_DIR": str(work)}
        emit("阶段 1/3 · 启动 YOLO + ByteTrack 人物检测与追踪…", 6)
        try:
            proc = subprocess.Popen(
                command, cwd=cwd, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            )
        except OSError as exc:
            raise RuntimeError(f"Could not start PromptHMR: {exc}") from exc

        def _read_stream() -> None:
            assert proc.stdout is not None
            with log.open("w", encoding="utf-8", errors="replace") as stream:
                for raw_line in proc.stdout:
                    stream.write(raw_line)
                    stream.flush()
                    line = raw_line.strip()
                    if not line:
                        continue
                    if "Tracking people with YOLO and ByteTrack" in line:
                        emit("阶段 1/3 · YOLO + ByteTrack 逐帧追踪画面人物…", 9)
                    elif (m := _RE_YOLO_PROGRESS.search(line)):
                        cur, tot = int(m.group(1)), max(1, int(m.group(2)))
                        emit(f"阶段 1/3 · YOLO 人物追踪中（第 {cur}/{tot} 帧）…", 9 + int(8 * cur / tot))
                    elif (m := _RE_PHMR_START.search(line)):
                        emit(f"阶段 1/3 · 加载 PromptHMR 模型（追踪到 {m.group(1)} 人）…", 18)
                    elif (m := _RE_PHMR_FRAME.search(line)):
                        cur, tot = int(m.group(1)), max(1, int(m.group(2)))
                        emit(f"阶段 1/3 · PromptHMR 3D 人体推理中（第 {cur}/{tot} 帧）…", 18 + int(32 * cur / tot))

        reader = threading.Thread(target=_read_stream, daemon=True)
        reader.start()
        deadline = time.monotonic() + 3600.0
        try:
            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    _terminate_process_tree(proc)
                    reader.join(timeout=3)
                    raise JobCancelledError("任务已被用户取消（PromptHMR 推理已中止）。")
                if time.monotonic() > deadline:
                    _terminate_process_tree(proc)
                    reader.join(timeout=3)
                    raise RuntimeError(f"PromptHMR exceeded the inference time limit. See {log}")
                time.sleep(0.15)
            reader.join(timeout=5)
        finally:
            if proc.poll() is None:
                _terminate_process_tree(proc)

        prompthmr_duration_ms = round((time.perf_counter() - t_phmr_start) * 1000.0, 2)

        if (prompt_error := work / "prompt_error.txt").is_file():
            raise ValueError(prompt_error.read_text(encoding="utf-8"))
        if proc.returncode or not (work / "inference.json").is_file():
            tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").replace("\x00", "").splitlines()[-4:])
            raise RuntimeError(f"PromptHMR inference failed (exit {proc.returncode}). {tail}\nSee {log}")

        info = json.loads((work / "inference.json").read_text(encoding="utf-8"))
        saved = output / "prompthmr"
        if saved.exists():
            saved = Path(mkdtemp(prefix="prompthmr-", dir=output))
        else:
            saved.mkdir()
        for source in [*work.glob("*.npz"), work / "inference.json"]:
            shutil.move(str(source), saved / source.name)
        info["predictions_dir"] = saved.name
        info["duration_ms"] = prompthmr_duration_ms
        if on_export:
            on_export()

        from .prompthmr_cache import load_cached_motion

        metadata, camera, pose = load_cached_motion(
            video, saved,
            auto_gravity_align=auto_gravity_align,
            camera_mode=camera_mode,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
            isolate_colmap_subprocess=isolate_colmap_subprocess,
            colmap_progress_range=(52, 86),
        )
        camera.reconstruction.update(inference=info)
        camera.reconstruction.setdefault("stage_timings", {})["prompthmr_duration_ms"] = prompthmr_duration_ms
        return metadata, camera, pose
