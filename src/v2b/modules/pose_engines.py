"""Engine selection and file-only readiness checks (no GPU or model imports)."""
from __future__ import annotations

import os
from pathlib import Path
import sys

DEFAULT_POSE_ENGINE = "prompthmr"
SUPPORTED_POSE_ENGINES = ("prompthmr", "flowhmr")
ENGINE_NAMES = {"prompthmr": "PromptHMR", "flowhmr": "FlowHMR"}


def normalize_pose_engine(raw, default="prompthmr", allow_inherit=False) -> str | None:
    value = "" if raw is None else str(raw).strip().lower()
    if allow_inherit and value in ("", "inherit"):
        return None
    value = value or str(default).strip().lower()
    for engine in SUPPORTED_POSE_ENGINES:
        if value in (engine, engine.replace("hmr", "_hmr")):
            return engine
    raise ValueError(f"无效的姿态推理引擎 {raw!r}，仅支持 PromptHMR 或 FlowHMR。")


def inference_runner(engine: str):
    if engine == "flowhmr":
        from .flowhmr_video import run_video_inference
    else:
        from .prompthmr_video import run_video_inference
    return run_video_inference


def job_engines(manifest: dict) -> dict:
    default = (manifest.get("export_options") or {}).get("pose_engine") or DEFAULT_POSE_ENGINE
    shots = (manifest.get("sequence_info") or {}).get("shots") or manifest.get("shots") or [manifest]
    engines = set()
    for shot in shots:
        if shot.get("status", "ok") == "ok":
            name = shot.get("pose_engine") or (shot.get("character_pose") or {}).get("pose_engine") or default
            engines.add(name.lower() if name.lower() in SUPPORTED_POSE_ENGINES else name)
    engines = sorted(engines or {default})
    return {"pose_engine": engines[0] if len(engines) == 1 else "mixed", "pose_engines": engines}


def inspect_all_engines() -> dict:
    from .flowhmr_video import inspect_runtime
    from .prompthmr_video import ROOT, _prompthmr_runtime
    from .weights_downloader import inspect_weights_status, resolve_weights_root

    try:
        python, root = _prompthmr_runtime("data/pretrain/phmr/checkpoint.ckpt")
    except RuntimeError:
        root = resolve_weights_root(ROOT, Path(os.getenv("V2B_DATA_DIR") or ROOT))
        python = os.getenv("V2B_PROMPTHMR_IMAGE_PYTHON") or os.getenv("V2B_PROMPTHMR_PYTHON") or sys.executable
    missing = [item["rel_path"] for item in inspect_weights_status(root)["items"] if not item["exists"]]
    if not Path(python).is_file():
        missing.append(python)
    try:
        flow = inspect_runtime()
    except (OSError, ValueError, RuntimeError) as exc:
        # A broken optional installation must not take down the health endpoint.
        flow = dict(available=False, root="", python="", missing=[str(exc)], description="请检查 FlowHMR 环境路径。")
    return {
        "prompthmr": dict(available=not missing, root=str(root), python=python, missing=missing,
                          description="默认引擎，适合快速多人推理与体型提示词。"),
        "flowhmr": flow,
    }
