"""Model Context Protocol (MCP) server for V2B Studio.

Exposes V2B Studio's video-to-Blender pipeline, shot-cut analysis, async job queue,
and Retarget Studio (rig inspection, 3-view preview rendering, profile management,
and fast re-baking) as standard MCP tools and resources.

Run over stdio (default, for Claude Desktop / Cursor / Antigravity):
    python -m v2b.mcp_server

Run over Streamable HTTP:
    python -m v2b.mcp_server --transport streamable-http --host 127.0.0.1 --port 8765
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import logging
import os
from pathlib import Path
import re
import sys
from typing import Any, Literal
import uuid

try:
    from mcp.server.mcpserver import Image, MCPServer

    _MCP_V2 = True
except ImportError:  # pragma: no cover - fallback for mcp 1.x environments
    try:
        from mcp.server.fastmcp import FastMCP as MCPServer, Image  # type: ignore[no-redef]

        _MCP_V2 = False
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "MCP SDK is required to run V2B MCP Server. Install it with: python -m pip install mcp"
        ) from exc

LOGGER = logging.getLogger("v2b.mcp")
_PROFILE_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _api():
    """Import `v2b.api.server` lazily so V2B_DATA_DIR overrides take effect first."""
    from .api import server as api_server

    return api_server


def _normalize_prompts(person_prompts: list[str] | str | None) -> tuple[str, ...]:
    if not person_prompts:
        return ()
    if isinstance(person_prompts, str):
        lines = person_prompts.splitlines()
    else:
        lines = [str(item) for item in person_prompts]
    return tuple(line.strip() for line in lines if line.strip())


def _resolve_local_video(video_path: str) -> Path:
    raw = str(video_path or "").strip()
    if not raw:
        raise ValueError("video_path 不能为空。")
    path = Path(raw).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"本地视频文件不存在: {path}")
    return path


def _health_payload() -> dict[str, Any]:
    api_server = _api()
    from .core.pipeline_orchestrator import _find_blender_executable

    blender_exe = _find_blender_executable()
    gpu = api_server._detect_gpu_profile()
    active = api_server.JOB_MANAGER.active()
    return {
        "status": "ok",
        "version": "2.3.4",
        "engines": api_server.inspect_all_engines(),
        "gpu_profile": (
            f"{gpu['name']} ({gpu['total_vram_mb']} MB VRAM)"
            if gpu["available"]
            else "CPU / 未检测到 CUDA GPU"
        ),
        "gpu_info": gpu,
        "hard_limit_vram_mb": api_server._hard_limit_vram_mb(gpu),
        "active_job_id": active["job_id"] if active else None,
        "blender_available": blender_exe is not None,
        "blender_executable": str(blender_exe) if blender_exe else None,
        "outputs_dir": str(api_server.OUTPUTS_DIR.resolve()),
        "uploads_dir": str(api_server.UPLOADS_DIR.resolve()),
    }


def _compact_manifest_summary(job_id: str, manifest: dict[str, Any]) -> dict[str, Any]:
    """Return a concise, LLM-friendly summary of a job manifest without large frame arrays."""
    assets = manifest.get("assets") or {}
    video_meta = manifest.get("video_meta") or {}
    cam = manifest.get("camera_track") or {}
    pose = manifest.get("character_pose") or {}
    actors = pose.get("actors") or []
    shots = (manifest.get("sequence_info") or {}).get("shots") or manifest.get("shots") or []

    summary: dict[str, Any] = {
        "job_id": job_id,
        **_api().job_engines(manifest),
        "pipeline_mode": manifest.get("pipeline_mode", "single_shot"),
        "video_name": manifest.get("video_name") or Path(str(video_meta.get("video_path") or "")).name,
        "retarget_profile_id": manifest.get("retarget_profile_id"),
        "export_options": manifest.get("export_options") or {},
        "video_meta": {
            "width": video_meta.get("width"),
            "height": video_meta.get("height"),
            "fps": video_meta.get("fps"),
            "frame_count": video_meta.get("frame_count"),
        },
        "assets": assets,
        "local_paths": manifest.get("local_paths") or {},
        "actor_count": len(actors) if actors else (1 if pose.get("frames") else 0),
        "camera_frame_count": len(cam.get("frames") or []),
    }
    if shots:
        summary["shots"] = [
            {
                "shot_index": s.get("shot_index"),
                "pose_engine": s.get("pose_engine"),
                "start_frame": s.get("start_frame"),
                "end_frame": s.get("end_frame"),
                "status": s.get("status"),
                "assets": s.get("assets") or {},
                "local_paths": s.get("local_paths") or {},
            }
            for s in shots
        ]
    return summary


def create_mcp_server(name: str = "v2b-studio", *, allow_live_sync: bool = True) -> MCPServer:
    """Create and configure the V2B Studio MCP server instance."""
    instructions = (
        "V2B Studio converts monocular videos (single-shot or multi-shot) into editable "
        "Blender 3D clay mannequin animations, recovered cameras, and retargeted rigs. "
        "Long-running video inference and Blender export jobs are asynchronous: submit a job "
        "with v2b_run_video_job / v2b_run_multi_shot_job / v2b_rebake_job, then poll "
        "v2b_get_job_status until status is 'completed', 'failed', or 'cancelled'. "
        "Use v2b_preflight_video first to inspect resolution, FPS, and shot-cut boundaries."
    )
    if _MCP_V2:
        mcp = MCPServer(
            name=name,
            title="V2B Studio MCP Server",
            description="Video-to-Blender 3D character animation, camera recovery & Retarget Studio",
            instructions=instructions,
            version="2.3.4",
        )
    else:  # pragma: no cover
        mcp = MCPServer(name=name, instructions=instructions)

    # ------------------------------------------------------------------
    # 1. Health, Storage & Preflight Tools
    # ------------------------------------------------------------------

    @mcp.tool(name="v2b_blender_live_status", description="Check the local Blender Live Link listener.")
    def v2b_blender_live_status(port: int = 9876) -> dict[str, Any]:
        return _api().probe_live_blender(port)

    @mcp.tool(name="v2b_sync_to_live_blender", description="Sync an exported V2B job into the running Blender instance.")
    def v2b_sync_to_live_blender(job_id: str, port: int = 9876, mode: str = "replace_v2b") -> dict[str, Any]:
        if not allow_live_sync:
            raise ValueError("Blender 工程同步仅限本地 stdio 或回环地址 MCP 服务。")
        return _api().sync_live_job(job_id, port, mode)

    @mcp.tool(
        name="v2b_health",
        description="Check V2B Studio runtime health, GPU/VRAM budget, Blender availability, and active job status.",
    )
    def v2b_health() -> dict[str, Any]:
        with redirect_stdout(sys.stderr):
            return _health_payload()

    @mcp.tool(
        name="v2b_storage_summary",
        description="Inspect local disk usage for V2B outputs, temporary uploads, and Retarget preview caches.",
    )
    def v2b_storage_summary() -> dict[str, Any]:
        with redirect_stdout(sys.stderr):
            return _api()._storage_summary()

    @mcp.tool(
        name="v2b_preflight_video",
        description=(
            "Validate a local MP4/video file and detect shot cuts before running the pipeline. "
            "Returns metadata (resolution, FPS, frame count), default shot segments, warnings, and blocking errors."
        ),
    )
    def v2b_preflight_video(
        video_path: str,
        cut_sensitivity: float = 0.5,
    ) -> dict[str, Any]:
        if isinstance(cut_sensitivity, bool) or not 0.1 <= float(cut_sensitivity) <= 1.0:
            raise ValueError("cut_sensitivity 必须在 0.1 到 1.0 之间。")
        with redirect_stdout(sys.stderr):
            api_server = _api()
            from .modules.video_slicer import build_default_shots_from_cuts
            from .modules.video_validator import analyze_video_preflight

            source = _resolve_local_video(video_path)
            report = analyze_video_preflight(
                source,
                max_bytes=api_server.MAX_LOCAL_VIDEO_BYTES,
                cut_sensitivity=float(cut_sensitivity),
            )
            meta = report.get("meta") or {}
            frame_count = int(meta.get("frame_count") or 0)
            fps = float(meta.get("fps") or 24.0)
            shot_cuts = report.get("shot_cuts") or []
            default_shots = (
                build_default_shots_from_cuts(frame_count, shot_cuts, fps=fps)
                if frame_count > 0
                else []
            )
            return {
                "video_path": str(source),
                "ok": report.get("ok", False),
                "meta": meta,
                "shot_cuts": shot_cuts,
                "default_shots": default_shots,
                "warnings": report.get("warnings") or [],
                "errors": report.get("errors") or [],
            }

    # ------------------------------------------------------------------
    # 2. Async Pipeline Job Tools
    # ------------------------------------------------------------------

    @mcp.tool(
        name="v2b_run_video_job",
        description=(
            "Submit an asynchronous single-shot Video-to-Blender job for a local video file. "
            "Returns a job_id and initial status immediately; poll v2b_get_job_status for completion."
        ),
    )
    def v2b_run_video_job(
        video_path: str,
        person_prompts: list[str] | None = None,
        profile_id: str | None = None,
        auto_gravity_align: bool = True,
        keyframe_step: int = 15,
        solver_mode: Literal["fk", "ik_legs", "ik"] | None = None,
        camera_mode: Literal["auto", "tripod_pan", "moving", "static"] = "auto",
        ignore_shot_cut: bool = False,
        capture_mode: Literal["single", "multi"] = "single",
        max_humans: int = 1,
        pose_engine: str = "prompthmr",
    ) -> dict[str, Any]:
        with redirect_stdout(sys.stderr):
            api_server = _api()
            from .modules.video_validator import analyze_video_preflight

            source = _resolve_local_video(video_path)
            preflight = analyze_video_preflight(source, max_bytes=api_server.MAX_LOCAL_VIDEO_BYTES)
            blocking = next(
                (
                    err
                    for err in preflight.get("errors", [])
                    if not (ignore_shot_cut and err.get("code") == "MULTI_SHOT_DETECTED")
                ),
                None,
            )
            if blocking is not None:
                return {
                    "submitted": False,
                    "error": blocking,
                    "preflight": preflight,
                }

            resolved_step = api_server.parse_keyframe_step(keyframe_step, default=15)
            resolved_solver = api_server.parse_solver_mode(solver_mode)
            resolved_camera = api_server.parse_camera_mode(camera_mode, default="auto")
            engine = api_server.normalize_pose_engine(pose_engine)
            prompts = _normalize_prompts(person_prompts)
            clean_profile = (profile_id.strip() or None) if isinstance(profile_id, str) else None
            if clean_profile is not None and not _PROFILE_ID_RE.fullmatch(clean_profile):
                raise ValueError(f"无效的映射方案 ID: {clean_profile}")

            job_id = f"job_{uuid.uuid4().hex[:12]}"
            snapshot = api_server.JOB_MANAGER.submit(
                job_id,
                lambda on_prog, cancel_ev: api_server.execute_video_to_blender_job(
                    video_filename=source.name,
                    uploaded_video=source,
                    capture_mode=capture_mode,
                    max_humans=max_humans,
                    person_prompts=prompts,
                    profile_id=clean_profile,
                    auto_gravity_align=bool(auto_gravity_align),
                    keyframe_step=resolved_step,
                    solver_mode=resolved_solver,
                    camera_mode=resolved_camera,
                    pose_engine=engine,
                    job_id=job_id,
                    progress_callback=on_prog,
                    cancel_event=cancel_ev,
                    isolate_colmap_subprocess=True,
                ),
                preflight=preflight,
                video_name=source.name,
            )
            return {"submitted": True, **snapshot}

    @mcp.tool(
        name="v2b_run_multi_shot_job",
        description=(
            "Submit an asynchronous multi-shot Video-to-Blender job for a local video using explicit shot segments "
            "(each shot dict has start_frame, end_frame, and optional enabled / pose_engine / camera_mode / person_prompts). "
            "Use v2b_preflight_video first to obtain default_shots."
        ),
    )
    def v2b_run_multi_shot_job(
        video_path: str,
        shots: list[dict[str, Any]],
        person_prompts: list[str] | None = None,
        profile_id: str | None = None,
        auto_gravity_align: bool = True,
        keyframe_step: int = 15,
        solver_mode: Literal["fk", "ik_legs", "ik"] | None = None,
        camera_mode: Literal["auto", "tripod_pan", "moving", "static"] = "auto",
        pose_engine: str = "prompthmr",
    ) -> dict[str, Any]:
        with redirect_stdout(sys.stderr):
            api_server = _api()
            from .modules.video_slicer import parse_shot_plan
            from .modules.video_validator import analyze_video_preflight

            source = _resolve_local_video(video_path)
            preflight = analyze_video_preflight(source, max_bytes=api_server.MAX_LOCAL_VIDEO_BYTES)
            fatal = next(
                (err for err in preflight.get("errors", []) if err.get("code") != "MULTI_SHOT_DETECTED"),
                None,
            )
            if fatal is not None:
                return {"submitted": False, "error": fatal, "preflight": preflight}

            total_frames = int((preflight.get("meta") or {}).get("frame_count") or 0)
            if total_frames > 0:
                parse_shot_plan(shots, total_frames)

            resolved_step = api_server.parse_keyframe_step(keyframe_step, default=15)
            resolved_solver = api_server.parse_solver_mode(solver_mode)
            resolved_camera = api_server.parse_camera_mode(camera_mode, default="auto")
            engine = api_server.normalize_pose_engine(pose_engine)
            prompts = _normalize_prompts(person_prompts)
            clean_profile = (profile_id.strip() or None) if isinstance(profile_id, str) else None
            if clean_profile is not None and not _PROFILE_ID_RE.fullmatch(clean_profile):
                raise ValueError(f"无效的映射方案 ID: {clean_profile}")

            job_id = f"job_{uuid.uuid4().hex[:12]}"
            snapshot = api_server.JOB_MANAGER.submit(
                job_id,
                lambda on_prog, cancel_ev: api_server.execute_multi_shot_job(
                    source_video=source,
                    shots=shots,
                    person_prompts=prompts,
                    profile_id=clean_profile,
                    auto_gravity_align=bool(auto_gravity_align),
                    keyframe_step=resolved_step,
                    solver_mode=resolved_solver,
                    camera_mode=resolved_camera,
                    pose_engine=engine,
                    job_id=job_id,
                    progress_callback=on_prog,
                    cancel_event=cancel_ev,
                    isolate_colmap_subprocess=True,
                    video_name=source.name,
                ),
                preflight=preflight,
                video_name=source.name,
            )
            return {"submitted": True, **snapshot}

    @mcp.tool(
        name="v2b_run_demo_job",
        description=(
            "Submit an asynchronous synthetic demo or cached sample job to verify the Blender export pipeline "
            "without providing an external MP4 file."
        ),
    )
    def v2b_run_demo_job(
        source: Literal["demo", "sample"] = "demo",
        capture_mode: Literal["single", "multi"] = "single",
        max_humans: int = 1,
        profile_id: str | None = None,
        auto_gravity_align: bool = True,
        keyframe_step: int = 15,
        solver_mode: Literal["fk", "ik_legs", "ik"] | None = None,
    ) -> dict[str, Any]:
        with redirect_stdout(sys.stderr):
            api_server = _api()
            use_sample = source == "sample"
            resolved_step = api_server.parse_keyframe_step(keyframe_step, default=15)
            resolved_solver = api_server.parse_solver_mode(solver_mode)
            clean_profile = (profile_id.strip() or None) if isinstance(profile_id, str) else None
            if clean_profile is not None and not _PROFILE_ID_RE.fullmatch(clean_profile):
                raise ValueError(f"无效的映射方案 ID: {clean_profile}")

            job_id = f"job_{uuid.uuid4().hex[:12]}"
            video_name = "GoodMornin1.mp4" if use_sample else "demo_street_walk.mp4"
            snapshot = api_server.JOB_MANAGER.submit(
                job_id,
                lambda on_prog, cancel_ev: api_server.execute_video_to_blender_job(
                    video_filename=video_name,
                    use_sample=use_sample,
                    capture_mode=capture_mode,
                    max_humans=max_humans,
                    profile_id=clean_profile,
                    auto_gravity_align=bool(auto_gravity_align),
                    keyframe_step=resolved_step,
                    solver_mode=resolved_solver,
                    job_id=job_id,
                    progress_callback=on_prog,
                    cancel_event=cancel_ev,
                    isolate_colmap_subprocess=True,
                ),
                video_name=video_name,
            )
            return {"submitted": True, **snapshot}

    @mcp.tool(
        name="v2b_list_jobs",
        description="List active and historical V2B Studio jobs along with their status and exported asset summaries.",
    )
    def v2b_list_jobs(limit: int = 20) -> dict[str, Any]:
        with redirect_stdout(sys.stderr):
            api_server = _api()
            clamped = max(1, min(100, int(limit)))
            jobs = api_server._job_history()
            active = api_server.JOB_MANAGER.active()
            return {
                "active_job_id": active["job_id"] if active else None,
                "total": len(jobs),
                "jobs": jobs[:clamped],
            }

    @mcp.tool(
        name="v2b_get_job_status",
        description=(
            "Get real-time progress, stage, ETA, logs, error details, or completed Blender asset paths for a job_id. "
            "Falls back to persisted outputs/<job_id>/pipeline_manifest.json for historical jobs."
        ),
    )
    def v2b_get_job_status(job_id: str) -> dict[str, Any]:
        with redirect_stdout(sys.stderr):
            api_server = _api()
            snapshot = api_server.JOB_MANAGER.get(job_id)
            if snapshot is not None:
                return snapshot
            manifest = api_server._load_job_manifest(job_id)
            return {
                "job_id": job_id,
                "status": "completed",
                "progress": 100,
                "stage": "历史任务已完成（来自本地 outputs 归档）",
                "result": _compact_manifest_summary(job_id, manifest),
            }

    @mcp.tool(
        name="v2b_cancel_job",
        description="Request cancellation of a currently queued or running V2B job.",
    )
    def v2b_cancel_job(job_id: str) -> dict[str, Any]:
        with redirect_stdout(sys.stderr):
            snapshot = _api().JOB_MANAGER.cancel(job_id)
            if snapshot is None:
                raise FileNotFoundError(f"未找到运行中的任务: {job_id}")
            return snapshot

    @mcp.tool(
        name="v2b_get_job_manifest",
        description=(
            "Read a completed job's pipeline_manifest.json. Set include_full=False (default) for a compact summary "
            "with Blender .blend paths, or include_full=True for the complete raw manifest JSON."
        ),
    )
    def v2b_get_job_manifest(job_id: str, include_full: bool = False) -> dict[str, Any]:
        with redirect_stdout(sys.stderr):
            manifest = _api()._load_job_manifest(job_id)
            if include_full:
                return manifest
            return _compact_manifest_summary(job_id, manifest)

    @mcp.tool(
        name="v2b_rebake_job",
        description=(
            "Fast-rebake an existing completed job onto a different character retarget profile, keyframe_step, "
            "or solver_mode ('fk', 'ik_legs', 'ik') without re-running GPU video inference."
        ),
    )
    def v2b_rebake_job(
        source_job_id: str,
        profile_id: str | None = None,
        keyframe_step: int | None = None,
        solver_mode: Literal["fk", "ik_legs", "ik"] | None = None,
    ) -> dict[str, Any]:
        with redirect_stdout(sys.stderr):
            api_server = _api()
            from .core.pipeline_orchestrator import PipelineOrchestrator, can_rebake_manifest

            job_id = f"job_{uuid.uuid4().hex[:12]}"
            source_dir = api_server._job_dir(source_job_id)
            output_dir = api_server._job_dir(job_id)
            resolved_step = (
                api_server.parse_keyframe_step(keyframe_step)
                if keyframe_step is not None
                else None
            )
            resolved_solver = api_server.parse_solver_mode(solver_mode)
            with api_server.RESOURCE_LOCK:
                source_snapshot = api_server.JOB_MANAGER.get(source_job_id)
                if source_snapshot and source_snapshot["status"] in api_server.ACTIVE_JOB_STATUSES:
                    raise RuntimeError(f"源任务仍在运行中，无法重烘焙: {source_job_id}")
                manifest = api_server._load_job_manifest(source_job_id)
                if not can_rebake_manifest(source_dir, manifest):
                    raise ValueError("源工程缺少重烘焙所需的轨迹、姿态、场景或参考视频。")

                resolved_profile_id = (
                    (profile_id.strip() or None)
                    if profile_id is not None
                    else manifest.get("retarget_profile_id")
                )
                if resolved_profile_id is not None and not _PROFILE_ID_RE.fullmatch(str(resolved_profile_id)):
                    raise ValueError(f"无效的映射方案 ID: {resolved_profile_id}")

                template, profile = api_server.RETARGET_STUDIO.resolve_profile_for_pipeline(resolved_profile_id)
                if profile_id is None and resolved_solver is None:
                    resolved_solver = (manifest.get("export_options") or {}).get("solver_mode")
                video_name = (
                    manifest.get("video_name")
                    or Path(str((manifest.get("video_meta") or {}).get("video_path") or "")).name
                )

                def _worker(on_progress, cancel_event):
                    with api_server._pipeline_slot(on_progress, cancel_event):
                        result = PipelineOrchestrator().rebake_from_existing_job(
                            source_dir,
                            output_dir,
                            job_id=job_id,
                            character_template=template,
                            retarget_profile=profile,
                            keyframe_step=resolved_step,
                            solver_mode=resolved_solver,
                            progress_callback=on_progress,
                            cancel_event=cancel_event,
                        )
                        return api_server._record_job_inputs(result, output_dir, video_name, resolved_profile_id)

                snapshot = api_server.JOB_MANAGER.submit(
                    job_id,
                    _worker,
                    source_job_id=source_job_id,
                    video_name=video_name,
                )
            return {"submitted": True, **snapshot}

    # ------------------------------------------------------------------
    # 3. Retarget Studio Tools (Models, Profiles, Rig Inspection, Preview)
    # ------------------------------------------------------------------

    @mcp.tool(
        name="v2b_list_models",
        description="List available character models (builtin and custom .blend/.fbx) plus built-in calibration poses.",
    )
    def v2b_list_models() -> dict[str, Any]:
        with redirect_stdout(sys.stderr):
            studio = _api().RETARGET_STUDIO
            return {
                "models": studio.list_models(),
                "poses_and_clips": studio.list_poses_and_clips(),
            }

    @mcp.tool(
        name="v2b_list_profiles",
        description="List all saved retarget profiles (.retarget.json) and built-in IK capabilities.",
    )
    def v2b_list_profiles() -> dict[str, Any]:
        with redirect_stdout(sys.stderr):
            from .modules.retarget_profile import default_rigify_profile

            studio = _api().RETARGET_STUDIO
            return {
                "profiles": studio.list_profiles(),
                "builtin_ik_capabilities": default_rigify_profile()["ik_capabilities"],
                "builtin_solver_mode": "fk",
            }

    @mcp.tool(
        name="v2b_inspect_character_model",
        description=(
            "Inspect a character model (.blend or .fbx) via Blender to discover its armatures, bones, "
            "and auto-generated SMPL-X retargeting profile. Pass a model_id (e.g. 'builtin_human_model') "
            "or a path inside blender_models/."
        ),
    )
    def v2b_inspect_character_model(
        model_id_or_path: str = "builtin_human_model",
        armature_name: str = "",
    ) -> dict[str, Any]:
        with redirect_stdout(sys.stderr):
            api_server = _api()
            with api_server.RETARGET_LOCK:
                return api_server.RETARGET_STUDIO.inspect_model(
                    model_id_or_path,
                    armature_name=armature_name,
                )

    @mcp.tool(
        name="v2b_preview_retarget",
        description=(
            "Render 3-view (front, side, top) retarget calibration previews via Blender for a retarget profile "
            "or saved profile_id on a calibration pose ('standing', 'a_pose', 't_pose', 'walk', 'squat', 'arms_raised') "
            "or a real clip frame. Optionally returns rendered PNG images inline via return_images."
        ),
        structured_output=False,
    )
    def v2b_preview_retarget(
        profile_id: str | None = None,
        profile: dict[str, Any] | None = None,
        pose_id: str = "standing",
        clip_id: str | None = None,
        actor_id: str | None = None,
        frame_idx: int = 0,
        render_size: int = 512,
        return_images: Literal["none", "front", "side", "top", "all"] = "front",
    ) -> list[Any]:
        with redirect_stdout(sys.stderr):
            api_server = _api()
            studio = api_server.RETARGET_STUDIO
            if profile is not None:
                resolved_profile = profile
            elif profile_id:
                resolved_profile = studio.get_profile(profile_id)
            else:
                inspected = studio.inspect_model("builtin_human_model")
                resolved_profile = inspected["auto_profile"]

            with api_server.RETARGET_LOCK:
                preview = studio.run_preview(
                    resolved_profile,
                    pose_id=pose_id,
                    clip_id=clip_id,
                    actor_id=actor_id,
                    frame_idx=int(frame_idx),
                    render_size=int(render_size),
                )

            session_id = str(preview.get("session_id") or "")
            session_dir = studio.previews_dir / session_id
            views = preview.get("views") or {}
            local_images = {
                view_name: str((session_dir / fname).resolve())
                for view_name, fname in views.items()
                if (session_dir / fname).is_file()
            }
            summary = {
                "session_id": session_id,
                "pose_id": preview.get("pose_id", pose_id),
                "blender_version": preview.get("blender_version"),
                "camera_framing": preview.get("camera_framing"),
                "bone_direction_errors": preview.get("bone_direction_errors"),
                "local_images": local_images,
                "profile_id": (preview.get("profile") or {}).get("profile_id"),
            }

            result_items: list[Any] = [summary]
            selected_views: list[str]
            if return_images == "all":
                selected_views = ["front", "side", "top"]
            elif return_images in ("front", "side", "top"):
                selected_views = [return_images]
            else:
                selected_views = []

            for view_name in selected_views:
                img_path_str = local_images.get(view_name)
                if img_path_str and Path(img_path_str).is_file():
                    result_items.append(Image(path=img_path_str))
            return result_items

    @mcp.tool(
        name="v2b_save_retarget_profile",
        description="Validate and persist a retarget profile JSON for reuse in future video jobs or fast re-baking.",
    )
    def v2b_save_retarget_profile(profile: dict[str, Any]) -> dict[str, Any]:
        with redirect_stdout(sys.stderr):
            api_server = _api()
            with api_server.RETARGET_LOCK:
                return api_server.RETARGET_STUDIO.save_profile(profile)

    # ------------------------------------------------------------------
    # 4. Read-Only MCP Resources
    # ------------------------------------------------------------------

    @mcp.resource(
        "v2b://health",
        name="v2b_health_resource",
        description="Current V2B Studio runtime health, GPU profile, and Blender availability.",
        mime_type="application/json",
    )
    def resource_health() -> str:
        with redirect_stdout(sys.stderr):
            return json.dumps(_health_payload(), indent=2, ensure_ascii=False)

    @mcp.resource(
        "v2b://jobs",
        name="v2b_jobs_resource",
        description="Recent and historical V2B Studio pipeline jobs.",
        mime_type="application/json",
    )
    def resource_jobs() -> str:
        with redirect_stdout(sys.stderr):
            return json.dumps({"jobs": _api()._job_history()}, indent=2, ensure_ascii=False)

    @mcp.resource(
        "v2b://jobs/{job_id}/manifest",
        name="v2b_job_manifest_resource",
        description="Compact manifest summary and Blender asset paths for a completed V2B job.",
        mime_type="application/json",
    )
    def resource_job_manifest(job_id: str) -> str:
        with redirect_stdout(sys.stderr):
            manifest = _api()._load_job_manifest(job_id)
            return json.dumps(_compact_manifest_summary(job_id, manifest), indent=2, ensure_ascii=False)

    @mcp.resource(
        "v2b://retarget/models",
        name="v2b_retarget_models_resource",
        description="Available character models (.blend / .fbx) for Retarget Studio.",
        mime_type="application/json",
    )
    def resource_models() -> str:
        with redirect_stdout(sys.stderr):
            return json.dumps({"models": _api().RETARGET_STUDIO.list_models()}, indent=2, ensure_ascii=False)

    @mcp.resource(
        "v2b://retarget/profiles",
        name="v2b_retarget_profiles_resource",
        description="Saved retarget profiles (.retarget.json).",
        mime_type="application/json",
    )
    def resource_profiles() -> str:
        with redirect_stdout(sys.stderr):
            return json.dumps({"profiles": _api().RETARGET_STUDIO.list_profiles()}, indent=2, ensure_ascii=False)

    return mcp


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V2B Studio Model Context Protocol (MCP) Server")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "sse"),
        default="stdio",
        help="MCP transport protocol (default: stdio)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host for HTTP/SSE transports (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Bind port for HTTP/SSE transports (default: 8765)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Optional override for V2B_DATA_DIR (outputs/uploads/profiles directory)",
    )
    args = parser.parse_args(argv)

    # Always route logging to stderr so stdio JSON-RPC framing stays clean.
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="[v2b-mcp] %(levelname)s %(message)s",
    )

    if args.data_dir:
        os.environ["V2B_DATA_DIR"] = str(Path(args.data_dir).expanduser().resolve())

    local_transport = args.transport == "stdio" or args.host.lower() in {"127.0.0.1", "localhost", "::1"}
    server = create_mcp_server(allow_live_sync=local_transport)
    if args.transport == "stdio":
        server.run(transport="stdio")
    elif _MCP_V2:
        server.run(transport=args.transport, host=args.host, port=args.port)
    else:  # pragma: no cover
        server.settings.host = args.host
        server.settings.port = args.port
        server.run(transport=args.transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
