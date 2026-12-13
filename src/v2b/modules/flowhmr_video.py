"""File-only FlowHMR discovery and isolated subprocess lifecycle."""
from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
import threading
import time

from ..core.base_stage import JobCancelledError
from .prompthmr_video import ROOT, _terminate_process_tree

WORKER = ROOT / "scripts" / "run_flowhmr.py"
ENTRY = "flowhmr/pipeline/v2m_inference.py"
REQUIRED = (
    "ckpts/sam-3d-body-dinov3/model.ckpt", "ckpts/sam-3d-body-dinov3/assets/mhr_model.pt",
    "assets/body_models/smplh/neutral/model.npz", "assets/body_models/smpl_neutral_J_regressor.pt",
)
DETECTORS = {"yolo26m": "ckpts/yolo26m/yolo26m.pt", "yolox": "ckpts/yolox/yolox_l.pth"}
CAMERAS = {"pi4": "ckpts/pi4/model.safetensors", "vggt": "ckpts/vggt-omega/vggt_omega_1b_512.pt"}


def _setting(name, default=""):
    return os.getenv(f"V2B_FLOWHMR_{name}", "").strip() or default


def _python_path():
    if _setting("PYTHON"):
        return Path(_setting("PYTHON")).expanduser().resolve()
    exe = Path(os.environ.get("CONDA_EXE") or sys.executable).resolve()
    base = exe.parent.parent if exe.parent.name.lower() in {"scripts", "bin", "condabin"} else exe.parent
    if base.parent.name == "envs":
        base = base.parent.parent
    bases = [base, Path.home() / "anaconda3", Path.home() / "miniconda3"]
    if os.name == "nt":
        bases += [Path("D:/anaconda"), Path("C:/ProgramData/anaconda3")]
    paths = [p / "envs/flowhmr" / ("python.exe" if os.name == "nt" else "bin/python") for p in bases]
    return next((p for p in paths if p.is_file()), paths[0])


def inspect_runtime(camera_mode="auto"):
    roots = [Path(os.getenv("V2B_DATA_DIR") or ROOT) / "weights/FlowHMR", ROOT / "weights/FlowHMR"]
    root = (Path(_setting("ROOT")) if _setting("ROOT") else
            next((p for p in roots if (p / ENTRY).is_file()), roots[0])).expanduser().resolve()
    python = _python_path()
    detector = _setting("DETECTOR", "yolo26m").lower()
    backend = {"static": "static", "tripod_pan": "simplevo"}.get(camera_mode, _setting("CAMERA_BACKEND").lower())
    latest = root / "checkpoints/flowhmr_latest/flowhmr_latest.ckpt"
    base = root / "checkpoints/flowhmr_base/flowhmr_base.ckpt"
    latest_ready = latest.is_file() and latest.with_name("config.yml").is_file()
    ckpt = latest if latest_ready or not base.is_file() else base
    if _setting("CKPT"):
        ckpt = root / _setting("CKPT")
    config = ckpt.with_name("config.yml")
    if ckpt == base and not config.is_file():
        config = root / "configs/base/model_basic05B.yml"
    env_missing = [str(p) for p in (python, root / ENTRY, WORKER) if not p.is_file()]
    if detector not in DETECTORS:
        env_missing.append("V2B_FLOWHMR_DETECTOR (yolo26m / yolox)")
    if backend not in ("", "static", "simplevo", *CAMERAS):
        env_missing.append("V2B_FLOWHMR_CAMERA_BACKEND (pi4 / vggt / simplevo / static)")
    files = [*REQUIRED, DETECTORS.get(detector), CAMERAS.get(backend), str(ckpt), str(config)]
    missing = env_missing + [f for f in files if f and not (root / f).is_file()]
    return dict(available=not missing, root=str(root), python=str(python), missing=missing,
                environment_missing=bool(env_missing), checkpoint=str(ckpt), config=str(config),
                detector=detector, backend=backend, description="可选物理精修引擎，8 GB 显存建议使用 simplevo。")


def parse_progress(line):
    match = re.match(r"V2B_PROGRESS (\d+) (.+)", line.strip())
    if match:
        return f"阶段 1/3 · FlowHMR {match[2]}", 6 + min(100, int(match[1])) * 45 // 100


def _run_worker(command, cwd, work, log, progress_callback, cancel_event):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", YOLO_CONFIG_DIR=str(work))
    env.pop("PYTHONPATH", None)
    tail = deque(maxlen=12)
    try:
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
    except OSError as exc:
        raise RuntimeError(f"FLOWHMR_ENV_MISSING: {exc}") from exc

    def read_stream():
        with proc.stdout, log.open("w", encoding="utf-8") as stream:
            for line in proc.stdout:
                stream.write(line)
                stream.flush()
                tail.append(line)
                if progress_callback and (update := parse_progress(line)):
                    progress_callback(*update)

    reader = threading.Thread(target=read_stream, daemon=True)
    reader.start()
    deadline = time.monotonic() + 3600
    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已被用户取消（FlowHMR 推理已中止）。")
            if time.monotonic() > deadline:
                raise RuntimeError(f"FlowHMR 推理超时。日志：{log}")
            time.sleep(.15)
    finally:
        if proc.poll() is None:
            _terminate_process_tree(proc)
            proc.wait(timeout=5)
        reader.join(timeout=5)
    if proc.returncode or not (work / "inference.json").is_file():
        raise RuntimeError(f"FlowHMR inference failed (exit {proc.returncode}). {''.join(tail)}\nSee {log}")


def run_video_inference(video, output, on_export, *, selected_actors=None, person_prompts=(),
                        auto_gravity_align=True, keyframe_step=1, camera_mode="auto",
                        progress_callback=None, cancel_event=None, isolate_colmap_subprocess=False):
    from .actor_picker import normalize_selected_actors
    from .background_camera import normalize_camera_mode
    from .flowhmr_cache import load_cached_motion

    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("任务已被用户取消。")
    mode = normalize_camera_mode(camera_mode)
    runtime = inspect_runtime(mode)
    log = output / "flowhmr.log"
    if not runtime["available"]:
        code = "FLOWHMR_ENV_MISSING" if runtime["environment_missing"] else "FLOWHMR_WEIGHTS_MISSING"
        message = f"{code}: " + ", ".join(runtime["missing"])
        log.write_text(message, encoding="utf-8")
        raise RuntimeError(message)
    opts = dict(mode=mode, checkpoint=runtime["checkpoint"], config=runtime["config"],
                backend=runtime["backend"], detector=runtime["detector"], actors=normalize_selected_actors(selected_actors),
                chunk=int(_setting("SAM_CHUNK_SIZE", "0")), interval=int(_setting("CAMERA_INTERVAL", "1")),
                postprocess=_setting("POSTPROCESS").lower() in ("1", "true", "yes", "on"))
    if opts["chunk"] < 0 or opts["interval"] < 1:
        raise ValueError("FlowHMR SAM_CHUNK_SIZE / CAMERA_INTERVAL 设置无效。")
    started = time.perf_counter()
    with TemporaryDirectory(prefix=".flowhmr-", dir=output) as temp:
        work = Path(temp).resolve()
        (work / "options.json").write_text(json.dumps(opts), encoding="utf-8")
        command = [runtime["python"], "-u", str(WORKER), str(video.resolve()), str(work)]
        _run_worker(command, runtime["root"], work, log, progress_callback, cancel_event)
        info = json.loads((work / "inference.json").read_text(encoding="utf-8"))
        saved = output / "flowhmr"
        if saved.exists():
            saved = Path(mkdtemp(prefix="flowhmr-", dir=output))
        else:
            saved.mkdir()
        info.update(predictions_dir=saved.name, duration_ms=round((time.perf_counter() - started) * 1000, 2))
        for path in work.glob("*.npz"):
            path.replace(saved / path.name)
        (saved / "inference.json").write_text(json.dumps(info), encoding="utf-8")
    if on_export:
        on_export()
    return load_cached_motion(video, saved, auto_gravity_align=auto_gravity_align, cancel_event=cancel_event)
