"""
src/v2b/core/pipeline_orchestrator.py
=====================================
[L1 架构层 Architecture Tier — 全管线四阶段串行调度器]

负责协调 Stage 1 (相机与深度) -> Stage 2 (世界空间人偶姿态) -> Stage 3 (C++ 场景简单几何白模)
-> Stage 4 (Blender 三大资产编译器)，并在阶段切换时强制执行 RTX 5060 8GB 显存回收。
"""

from __future__ import annotations

import inspect
import json
import os
import shlex
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

from .base_stage import AbstractPipelineStage, JobCancelledError, VRAMBudgetManager
from .contracts import (
    AgentTier,
    BlenderAssetBundle,
    HardwareProfileContract,
    PipelineManifest,
    PrimitiveShape,
    SceneBlockoutContract,
    ScenePrimitive,
    SemanticRole,
    StageTelemetry,
)
from ..modules.pose_engines import ENGINE_NAMES, inference_runner, normalize_pose_engine


class BlenderExportError(RuntimeError):
    """Blender could not produce and reopen the requested projects."""


def _find_blender_executable() -> str | None:
    """探测系统 PATH 或 Windows 默认安装路径下的 Blender 可执行文件。"""
    if configured := os.environ.get("V2B_BLENDER_EXECUTABLE"):
        return str(Path(configured).resolve()) if Path(configured).is_file() else None
    in_path = shutil.which("blender")
    if in_path:
        return in_path

    if os.name == "nt":
        import winreg

        try:
            file_type = winreg.QueryValue(winreg.HKEY_CLASSES_ROOT, ".blend")
            command = winreg.QueryValue(winreg.HKEY_CLASSES_ROOT, rf"{file_type}\shell\open\command")
            if command:
                launcher = Path(shlex.split(command, posix=False)[0].strip('"'))
                if launcher.name.lower() in {"blender.exe", "blender-launcher.exe"}:
                    executable = launcher.with_name("blender.exe")
                    if executable.is_file():
                        return str(executable.resolve())
        except (OSError, ValueError):
            pass

    prog_files = Path("C:/Program Files/Blender Foundation")
    if prog_files.exists():
        for exe in sorted(prog_files.glob("Blender */blender.exe"), reverse=True):
            if exe.is_file():
                return str(exe)
    return None


def _build_reference_floor_blockout(char_pose: object) -> SceneBlockoutContract:
    """Build a single horizontal reference ground plane covering tracked actor trajectories."""
    actors = getattr(char_pose, "actors", None) or []
    frames = getattr(char_pose, "frames", None) or []
    if actors:
        roots = [frame.root_translation for actor in actors for frame in actor.frames]
    else:
        roots = [frame.root_translation for frame in frames]
    if roots:
        limits = [(min(axis), max(axis)) for axis in list(zip(*roots))[:2]]
        center = [(low + high) / 2.0 for low, high in limits]
        half_size = [(high - low) / 2.0 + 3.0 for low, high in limits]
    else:
        center, half_size = [0.0, 0.0], [4.0, 4.0]
    return SceneBlockoutContract(
        cpp_accelerated=False,
        reconstruction={"method": "estimated_reference_floor"},
        primitives=[
            ScenePrimitive(
                primitive_id="estimated_reference_floor",
                shape_type=PrimitiveShape.PLANE.value,
                semantic_role=SemanticRole.GROUND.value,
                location=[round(center[0], 4), round(center[1], 4), -0.025],
                rotation_euler=[0.0, 0.0, 0.0],
                scale=[round(half_size[0], 4), round(half_size[1], 4), 0.025],
                inlier_ratio=0.0,
            )
        ],
    )


class BlenderAssetCompilerStage(
    AbstractPipelineStage[tuple[Path, dict], BlenderAssetBundle]
):
    """
    Stage 4: 编译输出整合主工程 Blender 资产:
      - master_integrated.blend
    """

    stage_name = "Stage4_BlenderAssetCompiler"
    agent_tier = AgentTier.L2_CORE
    owner_model = "Blender CLI (离线 bpy)"
    estimated_vram_mb = 0.0

    def __init__(
        self,
        vram_manager: VRAMBudgetManager,
        *,
        cancel_event: threading.Event | None = None,
        log_callback: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(vram_manager)
        self._cancel_event = cancel_event
        self._log_callback = log_callback

    def setup_model(self) -> None:
        pass

    def execute_stage(self, payload: tuple[Path, dict]) -> BlenderAssetBundle:
        out_dir, manifest_dict = payload
        out_dir.mkdir(parents=True, exist_ok=True)

        repo_root = Path(__file__).resolve().parents[3]
        custom_template = manifest_dict.get("character_template_path")
        template = Path(custom_template).resolve() if custom_template else (repo_root / "blender_models" / "human_model.blend")
        custom_profile = manifest_dict.get("retarget_profile_path")
        profile_path = Path(custom_profile).resolve() if custom_profile else None
        scripts = repo_root / "blender_scripts"
        blender_exe = _find_blender_executable()
        if blender_exe is None:
            raise BlenderExportError("Blender is required. Set V2B_BLENDER_EXECUTABLE to the Blender executable.")
        if not template.is_file():
            raise BlenderExportError(f"Character template missing: {template}")
        if profile_path is not None and not profile_path.is_file():
            raise BlenderExportError(f"Retarget profile missing: {profile_path}")

        out_dir = out_dir.resolve()
        names = ("master_integrated.blend",)
        with TemporaryDirectory(prefix=".blender-", dir=out_dir) as temp:
            staging = Path(temp)
            manifest_file = staging / "pipeline_manifest.json"
            manifest_file.write_text(json.dumps(manifest_dict, ensure_ascii=False), encoding="utf-8")
            copied_refs: list[str] = []
            reference = manifest_dict.get("source_video_ref")
            if reference and manifest_dict.get("video_meta", {}).get("video_path"):
                shutil.copyfile(manifest_dict["video_meta"]["video_path"], staging / reference)
                copied_refs.append(reference)
            if isinstance(manifest_dict.get("shots"), list):
                for shot_item in manifest_dict["shots"]:
                    sref = shot_item.get("source_video_ref")
                    spath = (shot_item.get("video_meta") or {}).get("video_path")
                    if sref and spath and Path(spath).is_file() and sref not in copied_refs:
                        shutil.copyfile(spath, staging / sref)
                        copied_refs.append(sref)
            command = [
                blender_exe, "-b", "--disable-autoexec", "--python-exit-code", "1",
                "-P", str(scripts / "build_assets.py"), "--",
                "--manifest", str(manifest_file), "--out-dir", str(staging),
                "--character-template", str(template),
            ]
            if profile_path is not None:
                command.extend(["--retarget-profile", str(profile_path)])
            export_opts = manifest_dict.get("export_options") or {}
            if "keyframe_step" in export_opts:
                command.extend(["--keyframe-step", str(max(1, int(export_opts["keyframe_step"])))])
            if export_opts.get("solver_mode"):
                command.extend(["--solver-mode", str(export_opts["solver_mode"])])
            returncode, log_tail = self._run_blender(command)
            validation = staging / "blender_validation.json"
            if returncode or not validation.is_file() or not all((staging / name).is_file() for name in names):
                raise BlenderExportError(
                    f"Blender export or read-back failed (exit {returncode}):\n{log_tail}"
                )
            report = json.loads(validation.read_text(encoding="utf-8"))
            for name in (*names, validation.name):
                (staging / name).replace(out_dir / name)
            for ref_name in copied_refs:
                if (staging / ref_name).is_file():
                    (staging / ref_name).replace(out_dir / ref_name)

        char_json = out_dir / "character_pose.json"
        char_payload = manifest_dict.get("character_pose")
        if char_payload is None and isinstance(manifest_dict.get("shots"), list) and manifest_dict["shots"]:
            char_payload = manifest_dict["shots"][0].get("character_pose") or {}
        char_json.write_text(
            json.dumps(char_payload, indent=2, ensure_ascii=False), encoding="utf-8",
        )
        builder = out_dir / "build_in_blender.py"
        shutil.copyfile(scripts / "build_assets.py", builder)
        shutil.copyfile(scripts / "retarget.py", out_dir / "retarget.py")

        return BlenderAssetBundle(
            master_integrated_blend=str(out_dir / names[0]),
            scene_blockout_obj=str(out_dir / "scene_blockout.obj"),
            character_pose_json=str(char_json),
            blender_builder_script=str(builder),
            blender_cli_executed=True,
            character_template_sha256=report["template_sha256"],
            blender_validation_json=str(out_dir / validation.name),
        )

    def _run_blender(self, command: list[str]) -> tuple[int, str]:
        tail: deque[str] = deque(maxlen=40)
        try:
            with subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            ) as proc:
                def read_output() -> None:
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        line = line.strip()
                        if line:
                            tail.append(line[-1000:])
                            if self._log_callback:
                                self._log_callback(f"Blender · {line[-500:]}")

                reader = threading.Thread(target=read_output, daemon=True)
                reader.start()
                deadline = time.monotonic() + 600.0
                try:
                    while proc.poll() is None:
                        if self._cancel_event is not None and self._cancel_event.is_set():
                            if os.name == "nt":
                                subprocess.run(
                                    ["taskkill", "/pid", str(proc.pid), "/T", "/F"],
                                    capture_output=True, check=False,
                                )
                            raise JobCancelledError("任务已被用户取消（Blender 资产构建已中止）。")
                        if time.monotonic() > deadline:
                            raise subprocess.TimeoutExpired(command, 600)
                        time.sleep(0.15)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()
                    reader.join()
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise BlenderExportError(f"Could not complete Blender export: {exc}") from exc
        return proc.returncode, "\n".join(tail)[-8000:]


def _rebake_reference(source_dir: Path, name: str) -> Path:
    path = source_dir / name
    if path.name != name or path.resolve().parent != source_dir or not path.is_file():
        raise FileNotFoundError(f"参考视频不存在或路径无效：{name}")
    return path


def _rebake_shots(manifest: dict) -> list[dict]:
    return [shot for shot in (manifest.get("sequence_info") or {}).get("shots", [])
            if shot.get("status", "ok") == "ok"]


def can_rebake_manifest(source_dir: Path, manifest: dict) -> bool:
    """Check that the saved inference results and all requested references are present."""
    source_dir = source_dir.resolve()
    shots = _rebake_shots(manifest)
    sequence = manifest.get("sequence_info") or {}
    if (sequence.get("is_multi_shot") or manifest.get("run_mode") == "multi_shot_sequence") and not shots:
        return False
    try:
        for item in shots or [manifest]:
            if not all(isinstance(item.get(key), dict) for key in ("camera_track", "character_pose", "scene_blockout")):
                return False
            if ref := item.get("source_video_ref"):
                _rebake_reference(source_dir, ref)
            elif shots or manifest.get("run_mode") in {"prompthmr_image_colmap", "flowhmr", "multi_shot_sequence"}:
                return False
    except (OSError, TypeError, ValueError):
        return False
    return isinstance(manifest.get("video_meta"), dict)


class PipelineOrchestrator:
    """
    L1 顶层管线编排器：
    输入视频路径与输出目录，串行执行 4 个阶段，返回完整 `PipelineManifest`。
    """

    def __init__(self, hardware: HardwareProfileContract | None = None) -> None:
        self.hardware = hardware or HardwareProfileContract()
        self.vram_manager = VRAMBudgetManager(self.hardware)

    def rebake_from_existing_job(
        self,
        source_job_dir: str | Path,
        output_dir: str | Path,
        *,
        job_id: str,
        character_template: str | Path | None = None,
        retarget_profile: str | Path | None = None,
        keyframe_step: int | None = None,
        solver_mode: str | None = None,
        progress_callback: Callable[[str, int, float], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict:
        source_dir, out_dir = Path(source_job_dir).resolve(), Path(output_dir).resolve()
        if source_dir == out_dir or source_dir in out_dir.parents or out_dir in source_dir.parents:
            raise ValueError("Re-bake requires a separate output directory.")
        manifest = json.loads((source_dir / "pipeline_manifest.json").read_text(encoding="utf-8"))
        if not can_rebake_manifest(source_dir, manifest):
            raise ValueError("源工程缺少重烘焙所需的轨迹、姿态、场景或参考视频。")
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已被用户取消。")

        options = dict(manifest.get("export_options") or {})
        if keyframe_step is not None:
            options["keyframe_step"] = keyframe_step
        if solver_mode is not None:
            options["solver_mode"] = solver_mode
        elif retarget_profile is not None:
            options.pop("solver_mode", None)

        source_job_id = manifest.get("job_id") or source_dir.name
        if job_id == source_job_id:
            raise ValueError("Re-bake requires a new job ID.")
        video_meta = manifest["video_meta"]
        shots = _rebake_shots(manifest)
        export_shots = []
        for shot in shots:
            camera = shot["camera_track"]
            saved_meta = shot.get("video_meta") or {}
            # Early manifests did not persist per-shot video metadata.
            meta = {
                **video_meta,
                "width": camera.get("width", video_meta.get("width")),
                "height": camera.get("height", video_meta.get("height")),
                "fps": camera.get("fps", video_meta.get("fps")),
                **saved_meta,
                "total_frames": shot.get("frame_count") or saved_meta["total_frames"],
            }
            meta["duration_sec"] = meta["total_frames"] / max(float(meta.get("fps") or 0), 1.0)
            ref = shot["source_video_ref"]
            meta["video_path"] = str(_rebake_reference(source_dir, ref))
            export_shots.append({**shot, "video_meta": meta, "export_options": options})
            shot["source_video_url"] = f"/api/assets/{job_id}/{ref}"
            shot["video_meta"] = {**meta, "video_path": str(out_dir / ref)}

        export = {
            **manifest,
            "job_id": job_id,
            "export_options": options,
            "character_template_path": str(character_template) if character_template else None,
            "retarget_profile_path": str(retarget_profile) if retarget_profile else None,
        }
        export.pop("shots", None)
        if len(export_shots) > 1:
            export["shots"] = export_shots
            export["source_video_ref"] = None  # Each shot supplies its own reference.
        elif export_shots:
            export.update(export_shots[0])
        elif ref := manifest.get("source_video_ref"):
            export["video_meta"] = {**video_meta, "video_path": str(_rebake_reference(source_dir, ref))}

        def notify(message: str, percent: int) -> None:
            if progress_callback:
                progress_callback(message, percent, 0.0)

        notify("复用已保存的相机、人物与场景数据，正在重新烘焙 Blender 工程…", 10)
        out_dir.mkdir(parents=True, exist_ok=True)
        if any(out_dir.iterdir()):
            raise FileExistsError(f"Re-bake output directory is not empty: {out_dir}")
        stage = BlenderAssetCompilerStage(
            self.vram_manager, cancel_event=cancel_event, log_callback=lambda line: notify(line, 10),
        )
        assets, telemetry = stage.run((out_dir, export))
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已被用户取消。")
        scene_obj = source_dir / "scene_blockout.obj"
        if scene_obj.is_file():
            shutil.copyfile(scene_obj, out_dir / scene_obj.name)

        manifest.update(
            job_id=job_id, rebaked_from=source_job_id, assets=asdict(assets),
            telemetry=[asdict(telemetry)], export_options=options,
        )
        if ref := manifest.get("source_video_ref") or (shots[0].get("source_video_ref") if shots else None):
            manifest["source_video_ref"] = ref
            manifest["video_meta"]["video_path"] = str(out_dir / ref)
        (out_dir / "pipeline_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8",
        )
        notify("Blender 重新烘焙完成。", 100)
        return manifest

    def run_pipeline(
        self,
        job_id: str,
        video_path: str | Path,
        output_dir: str | Path,
        progress_callback: Callable[[str, int, float], None] | None = None,
        *,
        prediction_dir: str | Path | None = None,
        infer_video: bool = False,
        selected_actors: list[dict] | None = None,
        person_prompts: tuple[str, ...] = (),
        character_template: str | Path | None = None,
        retarget_profile: str | Path | None = None,
        auto_gravity_align: bool = True,
        keyframe_step: int = 15,
        solver_mode: str | None = None,
        camera_mode: str = "auto",
        pose_engine: str = "prompthmr",
        cancel_event: threading.Event | None = None,
        isolate_colmap_subprocess: bool = False,
    ) -> PipelineManifest:
        from ..modules.background_camera import normalize_camera_mode
        from ..modules.human3r_adapter import Human3RJoint4DStage
        from ..modules.scene_reconstructor import (
            SceneReconstructorStage,
            export_scene_blockout_obj,
        )

        step = int(keyframe_step)
        if not 1 <= step <= 60:
            raise ValueError("keyframe_step must be an integer between 1 and 60")
        norm_cam_mode = normalize_camera_mode(camera_mode, default="auto")
        norm_pose_engine = normalize_pose_engine(pose_engine)
        norm_solver: str | None = None
        if solver_mode is not None and str(solver_mode).strip():
            raw_mode = str(solver_mode).strip().lower()
            if raw_mode == "ik_fk":
                raw_mode = "ik_legs"
            if raw_mode not in {"fk", "ik_legs", "ik"}:
                raise ValueError(f"Unsupported solver_mode: {solver_mode!r}. Expected 'fk', 'ik_legs', or 'ik'.")
            norm_solver = raw_mode
        gravity_align = bool(auto_gravity_align)
        export_options: dict[str, object] = {
            "auto_gravity_align": gravity_align,
            "keyframe_step": step,
            "camera_mode": norm_cam_mode,
            "pose_engine": norm_pose_engine,
        }
        if norm_solver is not None:
            export_options["solver_mode"] = norm_solver

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        telemetry_log: list[StageTelemetry] = []

        def notify(msg: str, pct: int) -> None:
            if progress_callback:
                progress_callback(msg, pct, self.vram_manager.query_current_vram_mb())

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已被用户取消。")

        def _format_camera_engine_label(recon_info: dict) -> str:
            method = str(recon_info.get("method") or "")
            if method.startswith("flowhmr_"):
                return f"FlowHMR · {method[8:]}"
            if method == "static_tripod":
                return "固定机位零耗时校准（跳过 COLMAP + 深度防抖/锁地）"
            if method == "tripod_pure_rotation":
                err = recon_info.get("mean_reprojection_error_px", 0.0)
                return f"三脚架纯旋转单应性反求（3-DoF · 误差 {err:.2f}px）"
            return f"PyCOLMAP (CPU · 步长 {recon_info.get('colmap_stride', 2)} · {recon_info.get('colmap_threads', 6)} 线程)"

        source_video_ref = None
        if infer_video or prediction_dir is not None:
            if infer_video:
                run_video_inference = inference_runner(norm_pose_engine)
                is_flow = norm_pose_engine == "flowhmr"
                run_mode = "flowhmr" if is_flow else "prompthmr_image_colmap"
                model = "FlowHMR" if is_flow else "YOLO + ByteTrack + PromptHMR"
                notify(f"阶段 1/3 · 启动 {model} 3D 推理…", 5)
                video_meta, camera_track, char_pose = run_video_inference(
                    Path(video_path), out_path, lambda: notify("阶段 2/3 · 准备背景运镜求解与轨迹对齐…", 52),
                    person_prompts=person_prompts,
                    **({"selected_actors": selected_actors} if selected_actors else {}),
                    auto_gravity_align=gravity_align,
                    keyframe_step=step,
                    camera_mode=norm_cam_mode,
                    progress_callback=notify,
                    cancel_event=cancel_event,
                    isolate_colmap_subprocess=isolate_colmap_subprocess,
                )
                recon = camera_track.reconstruction or {}
                inf = recon.get("inference") or {}
                timings = recon.get("stage_timings") or {}
                peak_vram = round(float(inf.get("peak_allocated_mib") or inf.get("peak_reserved_mib") or 0.0), 1)
                telemetry_log.append(StageTelemetry(
                    stage_name="Stage1_HumanPoseInference",
                    agent_tier=AgentTier.L2_CORE.value,
                    owner_model=f"{model} ({inf.get('gpu', 'CUDA')})",
                    peak_vram_mb=peak_vram,
                    vram_after_purge_mb=0.0,
                    duration_ms=round(float(timings.get(f"{norm_pose_engine}_duration_ms", 0.0)), 2),
                ))
                telemetry_log.append(StageTelemetry(
                    stage_name="Stage2_BackgroundCameraSfM",
                    agent_tier=AgentTier.L2_CORE.value,
                    owner_model=_format_camera_engine_label(recon),
                    peak_vram_mb=0.0,
                    vram_after_purge_mb=0.0,
                    duration_ms=round(float(timings.get("cache_load_duration_ms" if is_flow else "colmap_duration_ms", 0.0)), 2),
                ))
            else:
                from ..modules.prompthmr_cache import load_cached_motion

                run_mode = "prompthmr_cache"
                notify("阶段 1/3 · 加载 PromptHMR 预缓存动作数据…", 12)
                video_meta, camera_track, char_pose = load_cached_motion(
                    Path(video_path), Path(prediction_dir),
                    auto_gravity_align=gravity_align,
                    camera_mode=norm_cam_mode,
                    progress_callback=notify,
                    cancel_event=cancel_event,
                    isolate_colmap_subprocess=isolate_colmap_subprocess,
                    colmap_progress_range=(20, 84),
                )
                recon = camera_track.reconstruction or {}
                timings = recon.get("stage_timings") or {}
                telemetry_log.append(StageTelemetry(
                    stage_name="Stage1_PromptHMRCache",
                    agent_tier=AgentTier.L2_CORE.value,
                    owner_model="PromptHMR 预缓存加载 (CPU)",
                    peak_vram_mb=0.0,
                    vram_after_purge_mb=0.0,
                    duration_ms=round(float(timings.get("cache_load_duration_ms", 0.0)), 2),
                ))
                telemetry_log.append(StageTelemetry(
                    stage_name="Stage2_BackgroundCameraSfM",
                    agent_tier=AgentTier.L2_CORE.value,
                    owner_model=_format_camera_engine_label(recon),
                    peak_vram_mb=0.0,
                    vram_after_purge_mb=0.0,
                    duration_ms=round(float(timings.get("colmap_duration_ms", 0.0)), 2),
                ))
            source_video_ref = f"source_video{Path(video_path).suffix.lower()}"
            scene_blockout = _build_reference_floor_blockout(char_pose)
        else:
            run_mode = "demo"
            notify("阶段 1/3 · 生成演示人物动作、相机与场景点云…", 28)
            joint_out, telemetry = Human3RJoint4DStage(self.vram_manager).run(str(video_path))
            telemetry_log.append(telemetry)
            video_meta = joint_out.video_meta
            camera_track = joint_out.camera_track
            char_pose = joint_out.character_pose
            notify("阶段 2/3 · 拟合演示场景几何白模…", 68)
            scene_blockout, telemetry = SceneReconstructorStage(self.vram_manager).run(
                (joint_out.scene_point_cloud_xyz, char_pose)
            )
            telemetry.peak_vram_mb = 0.0
            telemetry.vram_after_purge_mb = 0.0
            telemetry_log.append(telemetry)

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已被用户取消。")

        notify("阶段 3/3 · 调用本地 Blender CLI 构建整合工程 (master_integrated.blend)…", 88)
        prelim_manifest_dict = {
            "job_id": job_id,
            "hardware": asdict(self.hardware),
            "video_meta": asdict(video_meta),
            "camera_track": asdict(camera_track),
            "character_pose": asdict(char_pose),
            "scene_blockout": asdict(scene_blockout),
            "run_mode": run_mode,
            "source_video_ref": source_video_ref,
            "character_template_path": str(character_template) if character_template else None,
            "retarget_profile_path": str(retarget_profile) if retarget_profile else None,
            "export_options": export_options,
        }
        stage4 = BlenderAssetCompilerStage(
            self.vram_manager, cancel_event=cancel_event, log_callback=lambda line: notify(line, 88),
        )
        asset_bundle, t4 = stage4.run((out_path, prelim_manifest_dict))
        t4.peak_vram_mb = 0.0
        t4.vram_after_purge_mb = 0.0
        telemetry_log.append(t4)
        export_scene_blockout_obj(scene_blockout, out_path / "scene_blockout.obj")

        manifest = PipelineManifest(
            job_id=job_id,
            hardware=self.hardware,
            video_meta=video_meta,
            camera_track=camera_track,
            character_pose=char_pose,
            scene_blockout=scene_blockout,
            assets=asset_bundle,
            telemetry=telemetry_log,
            run_mode=run_mode,
            source_video_ref=source_video_ref,
            export_options=export_options,
        )
        manifest.save_json(out_path / "pipeline_manifest.json")
        notify("全部处理完成！Blender 主工程 (master_integrated.blend) 已就绪。", 100)
        return manifest

    def run_multi_shot_pipeline(
        self,
        job_id: str,
        source_video_path: str | Path,
        shots: list[dict],
        output_dir: str | Path,
        progress_callback: Callable[[str, int, float], None] | None = None,
        *,
        selected_actors: list[dict] | None = None,
        person_prompts: tuple[str, ...] = (),
        character_template: str | Path | None = None,
        retarget_profile: str | Path | None = None,
        auto_gravity_align: bool = True,
        keyframe_step: int = 15,
        solver_mode: str | None = None,
        camera_mode: str = "auto",
        pose_engine: str = "prompthmr",
        cancel_event: threading.Event | None = None,
        isolate_colmap_subprocess: bool = False,
        shot_runner: Callable[..., tuple] | None = None,
        min_shot_frames: int | None = None,
    ) -> dict:
        """Process user-ordered shot slices sequentially and stitch succeeded shots into a Multi-Scene + VSE master_integrated.blend."""
        import cv2
        from ..modules.background_camera import normalize_camera_mode
        from ..modules.scene_reconstructor import export_scene_blockout_obj
        from ..modules.video_slicer import MIN_SHOT_FRAMES, parse_shot_plan, slice_video_clip_clean
        from ..modules.video_validator import classify_pipeline_error

        src_path = Path(source_video_path).resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"源视频不存在: {src_path}")

        cap = cv2.VideoCapture(str(src_path))
        try:
            if not cap.isOpened():
                raise ValueError(f"无法打开源视频: {src_path}")
            src_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
            src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
            src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        finally:
            cap.release()
        if src_total_frames <= 0:
            raise ValueError("无法读取源视频总帧数。")

        step = int(keyframe_step)
        if not 1 <= step <= 60:
            raise ValueError("keyframe_step must be an integer between 1 and 60")
        norm_cam_mode = normalize_camera_mode(camera_mode, default="auto")
        norm_pose_engine = normalize_pose_engine(pose_engine)
        norm_solver: str | None = None
        if solver_mode is not None and str(solver_mode).strip():
            raw_m = str(solver_mode).strip().lower()
            if raw_m == "ik_fk":
                raw_m = "ik_legs"
            if raw_m not in {"fk", "ik_legs", "ik"}:
                raise ValueError(f"Unsupported solver_mode: {solver_mode!r}")
            norm_solver = raw_m

        specs = parse_shot_plan(
            shots,
            src_total_frames,
            min_frames=min_shot_frames if min_shot_frames is not None else MIN_SHOT_FRAMES,
        )
        out_path = Path(output_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)

        def notify(msg: str, pct: int) -> None:
            if progress_callback:
                progress_callback(msg, pct, self.vram_manager.query_current_vram_mb())

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已被用户取消。")

        from ..modules.actor_picker import normalize_selected_actors

        def local_selection(spec, start, end):
            actors = normalize_selected_actors(spec.selected_actors or selected_actors)
            if not actors:
                return {}
            return {"selected_actors": [
                {**actor, "reference_frame": max(0, min(end - start, actor["reference_frame"] - start))}
                for actor in actors
            ]}

        # 100% single-shot backward-compatible fast path when only 1 shot is active (and no custom runner injection)
        if len(specs) == 1 and shot_runner is None:
            only = specs[0]
            eff_cam = only.camera_mode or norm_cam_mode
            eff_engine = only.pose_engine or norm_pose_engine
            eff_grav = only.auto_gravity_align if only.auto_gravity_align is not None else bool(auto_gravity_align)
            eff_prompts = only.person_prompts if only.person_prompts is not None else person_prompts
            is_full_clip = (only.start_frame == 0 and only.end_frame == src_total_frames - 1)
            with TemporaryDirectory(prefix=".single-slice-", dir=out_path) as slice_tmp:
                eff_start = only.start_frame
                eff_end = only.end_frame
                single_trim = None
                if is_full_clip:
                    target_video = src_path
                else:
                    notify(f"正在裁剪单镜头片段 [{only.start_frame}–{only.end_frame}]…", 3)
                    target_video = Path(slice_tmp) / f"{only.shot_id}_source.mp4"
                    slice_info = slice_video_clip_clean(
                        src_path,
                        only.start_frame,
                        only.end_frame,
                        target_video,
                        min_frames=min_shot_frames if min_shot_frames is not None else MIN_SHOT_FRAMES,
                    )
                    eff_start = int(slice_info["start_frame"])
                    eff_end = int(slice_info["end_frame"])
                    single_trim = slice_info.get("boundary_trim")
                manifest = self.run_pipeline(
                    job_id=job_id,
                    video_path=target_video,
                    output_dir=out_path,
                    progress_callback=progress_callback,
                    infer_video=True,
                    person_prompts=eff_prompts,
                    **local_selection(only, eff_start, eff_end),
                    character_template=character_template,
                    retarget_profile=retarget_profile,
                    auto_gravity_align=eff_grav,
                    keyframe_step=step,
                    solver_mode=norm_solver,
                    camera_mode=eff_cam,
                    pose_engine=eff_engine,
                    cancel_event=cancel_event,
                    isolate_colmap_subprocess=isolate_colmap_subprocess,
                )
            res = manifest.to_dict()
            res["sequence_info"] = {
                "is_multi_shot": False,
                "requested_shot_count": 1,
                "succeeded_shot_count": 1,
                "failed_shot_count": 0,
                "total_frames": manifest.video_meta.total_frames,
                "fps": manifest.video_meta.fps,
                "shots": [{
                    "shot_id": only.shot_id,
                    "shot_name": only.name,
                    "pose_engine": eff_engine,
                    "status": "ok",
                    "source_start_frame": eff_start,
                    "source_end_frame": eff_end,
                    "boundary_trim": single_trim,
                    "output_start_frame": 0,
                    "output_end_frame": manifest.video_meta.total_frames - 1,
                    "frame_count": manifest.video_meta.total_frames,
                    "actor_count": manifest.character_pose.actor_count,
                    "camera_method": (manifest.camera_track.reconstruction or {}).get("method", ""),
                    "source_video_ref": manifest.source_video_ref,
                    "source_video_url": f"/api/assets/{job_id}/{manifest.source_video_ref}" if manifest.source_video_ref else None,
                    "camera_track": res["camera_track"],
                    "character_pose": res["character_pose"],
                    "scene_blockout": res["scene_blockout"],
                }],
                "failed_shots": [],
            }
            (out_path / "pipeline_manifest.json").write_text(
                json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8",
            )
            return res

        # Multi-shot sequential execution with per-shot failure skipping
        pass_engine = False
        if shot_runner is not None:
            try:
                params = inspect.signature(shot_runner).parameters.values()
                pass_engine = any(p.kind == p.VAR_KEYWORD or
                                  (p.name == "pose_engine" and p.kind != p.POSITIONAL_ONLY) for p in params)
            except (TypeError, ValueError):
                pass

        def _format_cam_label(recon_info: dict) -> str:
            method = str(recon_info.get("method") or "")
            if method.startswith("flowhmr_"):
                return method[8:]
            if method == "static_tripod":
                return "固定机位（跳过 COLMAP）"
            if method == "tripod_pure_rotation":
                return "三脚架纯旋转单应性"
            return f"PyCOLMAP (步长 {recon_info.get('colmap_stride', 2)})"

        telemetry_log: list[StageTelemetry] = []
        succeeded_shots: list[dict] = []
        failed_shots: list[dict] = []
        total_shots = len(specs)

        def _persist_failed_shot_diagnostics(
            shot_order: int,
            shot_spec,
            s_dir: Path,
            err_payload: dict | None = None,
        ) -> str | None:
            saved_log_rel: str | None = None
            for src_log in (s_dir / "prompthmr.log", s_dir / "flowhmr.log"):
                if not src_log.is_file():
                    continue
                try:
                    logs_dir = out_path / "failed_shots_logs"
                    logs_dir.mkdir(parents=True, exist_ok=True)
                    dst_log = logs_dir / f"{shot_order:02d}_{shot_spec.shot_id}_{src_log.name}"
                    shutil.copyfile(src_log, dst_log)
                    saved_log_rel = str(dst_log.relative_to(out_path)).replace("\\", "/")
                except OSError:
                    continue
            if err_payload is not None:
                if saved_log_rel:
                    err_payload["log_file"] = saved_log_rel
                try:
                    report = {
                        "job_id": job_id,
                        "source_video": str(src_path),
                        "requested_shot_count": total_shots,
                        "succeeded_shot_count": len(succeeded_shots),
                        "failed_shot_count": len(failed_shots),
                        "failed_shots": failed_shots,
                    }
                    (out_path / "failed_shots_report.json").write_text(
                        json.dumps(report, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                except OSError:
                    pass
            return saved_log_rel

        with TemporaryDirectory(prefix=".shots-work-", dir=out_path) as shots_temp:
            shots_work = Path(shots_temp)
            for s_idx, spec in enumerate(specs):
                if cancel_event is not None and cancel_event.is_set():
                    raise JobCancelledError("任务已被用户取消。")

                p_lo = 2 + int(80 * s_idx / total_shots)
                p_hi = 2 + int(80 * (s_idx + 1) / total_shots)
                prefix = f"镜头 {s_idx + 1}/{total_shots}（{spec.name}）"
                notify(f"{prefix} · 裁剪片段 [{spec.start_frame}–{spec.end_frame}]（{spec.frame_count} 帧）…", p_lo)

                shot_dir = shots_work / f"{s_idx + 1:02d}_{spec.shot_id}"
                shot_dir.mkdir(parents=True, exist_ok=True)
                ref_filename = f"{spec.shot_id}_source.mp4"
                clip_path = shot_dir / ref_filename

                eff_cam = spec.camera_mode or norm_cam_mode
                eff_engine = spec.pose_engine or norm_pose_engine
                eff_grav = spec.auto_gravity_align if spec.auto_gravity_align is not None else bool(auto_gravity_align)
                eff_prompts = spec.person_prompts if spec.person_prompts is not None else person_prompts

                def _shot_prog(sub_msg: str, sub_pct: int) -> None:
                    mapped = p_lo + int((p_hi - p_lo) * max(0, min(100, int(sub_pct))) / 100.0)
                    notify(f"{prefix} · {sub_msg}", mapped)

                try:
                    slice_info = slice_video_clip_clean(
                        src_path,
                        spec.start_frame,
                        spec.end_frame,
                        clip_path,
                        min_frames=min_shot_frames if min_shot_frames is not None else MIN_SHOT_FRAMES,
                    )
                    eff_start_frame = int(slice_info["start_frame"])
                    eff_end_frame = int(slice_info["end_frame"])
                    boundary_trim = slice_info.get("boundary_trim")
                    if boundary_trim:
                        parts = []
                        if boundary_trim.get("head_trimmed"):
                            parts.append(f"头部 {boundary_trim['head_trimmed']} 帧")
                        if boundary_trim.get("tail_trimmed"):
                            parts.append(f"尾部 {boundary_trim['tail_trimmed']} 帧")
                        notify(
                            f"{prefix} · 自动修剪边界串镜（{'、'.join(parts)}），精准区间 [{eff_start_frame}–{eff_end_frame}]…",
                            p_lo + 1,
                        )
                    if cancel_event is not None and cancel_event.is_set():
                        raise JobCancelledError("任务已被用户取消。")

                    runner = shot_runner if shot_runner is not None else inference_runner(eff_engine)
                    vmeta, ctrack, cpose = runner(
                        clip_path,
                        shot_dir,
                        lambda: _shot_prog("准备背景运镜求解…", 52),
                        person_prompts=eff_prompts,
                        **({"pose_engine": eff_engine} if pass_engine else {}),
                        **local_selection(spec, eff_start_frame, eff_end_frame),
                        auto_gravity_align=eff_grav,
                        keyframe_step=step,
                        camera_mode=eff_cam,
                        progress_callback=_shot_prog,
                        cancel_event=cancel_event,
                        isolate_colmap_subprocess=isolate_colmap_subprocess,
                    )
                except JobCancelledError:
                    _persist_failed_shot_diagnostics(s_idx + 1, spec, shot_dir)
                    raise
                except Exception as exc:
                    err_info = classify_pipeline_error(exc)
                    failed_entry = {
                        "shot_id": spec.shot_id,
                        "shot_name": spec.name,
                        "pose_engine": eff_engine,
                        "order": s_idx + 1,
                        "start_frame": spec.start_frame,
                        "end_frame": spec.end_frame,
                        "frame_count": spec.frame_count,
                        "error_code": err_info.get("error_code", "SHOT_FAILED"),
                        "error_title": err_info.get("error_title", "镜头处理失败"),
                        "error": err_info.get("error", str(exc)),
                        "suggestions": err_info.get("suggestions", []),
                    }
                    failed_shots.append(failed_entry)
                    _persist_failed_shot_diagnostics(s_idx + 1, spec, shot_dir, failed_entry)
                    notify(f"{prefix} 处理失败已跳过（{err_info.get('error_title', '错误')}），继续下一镜头…", p_hi)
                    continue

                s_blockout = _build_reference_floor_blockout(cpose)

                recon = ctrack.reconstruction or {}
                inf = recon.get("inference") or {}
                timings = recon.get("stage_timings") or {}
                peak_vram = round(float(inf.get("peak_allocated_mib") or inf.get("peak_reserved_mib") or 0.0), 1)
                telemetry_log.append(StageTelemetry(
                    stage_name=f"{spec.name} · 姿态与运镜",
                    agent_tier=AgentTier.L2_CORE.value,
                    owner_model=f"{ENGINE_NAMES[eff_engine]} + {_format_cam_label(recon)}",
                    peak_vram_mb=peak_vram,
                    vram_after_purge_mb=0.0,
                    duration_ms=round(
                        float(timings.get(f"{eff_engine}_duration_ms", 0.0))
                        + float(timings.get("cache_load_duration_ms" if eff_engine == "flowhmr" else "colmap_duration_ms", 0.0)),
                        2,
                    ),
                ))

                succeeded_shots.append({
                    "shot_id": spec.shot_id,
                    "shot_name": spec.name,
                    "pose_engine": eff_engine,
                    "source_start_frame": eff_start_frame,
                    "source_end_frame": eff_end_frame,
                    "boundary_trim": boundary_trim,
                    "source_video_ref": ref_filename,
                    "video_meta": asdict(vmeta),
                    "camera_track": asdict(ctrack),
                    "character_pose": asdict(cpose),
                    "scene_blockout": asdict(s_blockout),
                    "scene_blockout_obj": s_blockout,
                    "camera_method": str(recon.get("method") or ""),
                    "actor_count": cpose.actor_count,
                    "frame_count": vmeta.total_frames,
                })

            if not succeeded_shots:
                reasons = "; ".join(f"{f['shot_name']}: {f['error']}" for f in failed_shots)
                raise ValueError(f"全部 {total_shots} 个镜头均处理失败，无法生成拼接工程（{reasons}）。")

            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已被用户取消。")

            export_options: dict[str, object] = {
                "auto_gravity_align": bool(auto_gravity_align),
                "keyframe_step": step,
                "camera_mode": norm_cam_mode,
                "pose_engine": norm_pose_engine,
                "is_multi_shot": len(succeeded_shots) >= 2,
                "shot_count": len(succeeded_shots),
            }
            if norm_solver is not None:
                export_options["solver_mode"] = norm_solver

            notify(
                f"阶段 3/3 · 调用本地 Blender CLI 拼接 {len(succeeded_shots)} 个镜头并构建主工程 (master_integrated.blend)…",
                86,
            )

            blender_shots = [
                {
                    "shot_id": s["shot_id"],
                    "shot_name": s["shot_name"],
                    "pose_engine": s["pose_engine"],
                    "source_video_ref": s["source_video_ref"],
                    "video_meta": s["video_meta"],
                    "camera_track": s["camera_track"],
                    "character_pose": s["character_pose"],
                    "scene_blockout": s["scene_blockout"],
                    "export_options": export_options,
                }
                for s in succeeded_shots
            ]
            if len(blender_shots) == 1:
                prelim_manifest = {
                    **blender_shots[0],
                    "job_id": job_id,
                    "hardware": asdict(self.hardware),
                    "run_mode": "flowhmr" if blender_shots[0]["pose_engine"] == "flowhmr" else "prompthmr_image_colmap",
                    "character_template_path": str(character_template) if character_template else None,
                    "retarget_profile_path": str(retarget_profile) if retarget_profile else None,
                }
            else:
                prelim_manifest = {
                    "job_id": job_id,
                    "hardware": asdict(self.hardware),
                    "run_mode": "multi_shot_sequence",
                    "character_template_path": str(character_template) if character_template else None,
                    "retarget_profile_path": str(retarget_profile) if retarget_profile else None,
                    "export_options": export_options,
                    "shots": blender_shots,
                    "character_pose": blender_shots[0]["character_pose"],
                }

            stage4 = BlenderAssetCompilerStage(
                self.vram_manager, cancel_event=cancel_event, log_callback=lambda line: notify(line, 86),
            )
            asset_bundle, t4 = stage4.run((out_path, prelim_manifest))
            t4.peak_vram_mb = 0.0
            t4.vram_after_purge_mb = 0.0
            telemetry_log.append(t4)
            export_scene_blockout_obj(succeeded_shots[0]["scene_blockout_obj"], out_path / "scene_blockout.obj")

        # Assemble sequence_info & top-level stitched preview summary
        seq_shots: list[dict] = []
        cursor = 0
        max_actors = 1
        for s in succeeded_shots:
            fc = int(s["frame_count"])
            max_actors = max(max_actors, int(s["actor_count"]))
            seq_shots.append({
                "shot_id": s["shot_id"],
                "shot_name": s["shot_name"],
                "pose_engine": s["pose_engine"],
                "status": "ok",
                "source_start_frame": s["source_start_frame"],
                "source_end_frame": s["source_end_frame"],
                "boundary_trim": s.get("boundary_trim"),
                "output_start_frame": cursor,
                "output_end_frame": cursor + fc - 1,
                "frame_count": fc,
                "actor_count": s["actor_count"],
                "camera_method": s["camera_method"],
                "source_video_ref": s["source_video_ref"],
                "source_video_url": f"/api/assets/{job_id}/{s['source_video_ref']}",
                "video_meta": {**s["video_meta"], "video_path": str(out_path / s["source_video_ref"])},
                "camera_track": s["camera_track"],
                "character_pose": s["character_pose"],
                "scene_blockout": s["scene_blockout"],
            })
            cursor += fc

        first_s = succeeded_shots[0]
        total_out_frames = cursor
        result_dict = {
            "job_id": job_id,
            "hardware": asdict(self.hardware),
            "video_meta": {
                "video_path": str(src_path),
                "width": int(first_s["video_meta"].get("width", src_w)),
                "height": int(first_s["video_meta"].get("height", src_h)),
                "fps": float(first_s["video_meta"].get("fps", src_fps)),
                "total_frames": total_out_frames,
                "duration_sec": round(total_out_frames / max(float(first_s["video_meta"].get("fps", src_fps)), 1.0), 3),
            },
            "camera_track": first_s["camera_track"],
            "character_pose": {
                **first_s["character_pose"],
                "actor_count": max_actors,
            },
            "scene_blockout": first_s["scene_blockout"],
            "assets": asdict(asset_bundle),
            "telemetry": [asdict(t) for t in telemetry_log],
            "run_mode": prelim_manifest["run_mode"],
            "source_video_ref": first_s["source_video_ref"],
            "export_options": export_options,
            "sequence_info": {
                "is_multi_shot": len(succeeded_shots) >= 2,
                "requested_shot_count": total_shots,
                "succeeded_shot_count": len(succeeded_shots),
                "failed_shot_count": len(failed_shots),
                "total_frames": total_out_frames,
                "fps": float(first_s["video_meta"].get("fps", src_fps)),
                "shots": seq_shots,
                "failed_shots": failed_shots,
            },
        }
        (out_path / "pipeline_manifest.json").write_text(
            json.dumps(result_dict, indent=2, ensure_ascii=False), encoding="utf-8",
        )
        notify(
            f"全部处理完成！已拼接 {len(succeeded_shots)} 个镜头（共 {total_out_frames} 帧），master_integrated.blend 已就绪。",
            100,
        )
        return result_dict
