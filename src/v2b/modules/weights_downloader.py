"""Inspect and download PromptHMR model weights and supplementary assets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event
from typing import Any, Callable
import urllib.error
import urllib.request
import zipfile

DEFAULT_PIP_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"

PROMPTHMR_REPO_URL = "https://github.com/yufu-wang/PromptHMR"
PROMPTHMR_ARCHIVE_URL = "https://github.com/yufu-wang/PromptHMR/archive/refs/heads/main.zip"
PROMPTHMR_CHECKPOINT_FOLDER_URL = (
    "https://drive.google.com/drive/folders/1EQ7arZz135T-WpxkS_K1R_hjZp3prh-y?usp=share_link"
)
PROMPTHMR_THIRDPARTY_FOLDER_URL = (
    "https://drive.google.com/drive/folders/1OKhTdL1QVFH3f4hbIEa7jLANx4azuPi1?usp=sharing"
)
PROMPTHMR_SUPPLEMENTARY_FOLDER_URL = (
    "https://drive.google.com/drive/folders/1JU7CuU2rKkwD7WWjvSZJKpQFFk_Z6NL7?usp=share_link"
)
SMPLX_SUPPLEMENTARY_FILE_ID = "1v9Qy7ZXWcTM8_a9K2nSLyyVrJMFYcUOk"
SMPLX_SUPPLEMENTARY_FILE_URL = f"https://drive.google.com/file/d/{SMPLX_SUPPLEMENTARY_FILE_ID}/view"
YOLOV8X_URL = "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8x.pt"
SMPLX_OFFICIAL_URL = "https://smpl-x.is.tue.mpg.de/"
SMPL_OFFICIAL_URL = "https://smpl.is.tue.mpg.de/"

OFFICIAL_LINKS: dict[str, str] = {
    "prompthmr_repo": PROMPTHMR_REPO_URL,
    "prompthmr_archive": PROMPTHMR_ARCHIVE_URL,
    "phmr_checkpoint_folder": PROMPTHMR_CHECKPOINT_FOLDER_URL,
    "thirdparty_folder": PROMPTHMR_THIRDPARTY_FOLDER_URL,
    "supplementary_folder": PROMPTHMR_SUPPLEMENTARY_FOLDER_URL,
    "smplx_supplementary_file": SMPLX_SUPPLEMENTARY_FILE_URL,
    "yolov8x": YOLOV8X_URL,
    "smplx_official": SMPLX_OFFICIAL_URL,
    "smpl_official": SMPL_OFFICIAL_URL,
}


@dataclass(frozen=True)
class WeightSpec:
    item_id: str
    label: str
    rel_path: str
    description: str
    approx_size_mb: float
    url: str
    requires_registration: bool = False


WEIGHT_SPECS: tuple[WeightSpec, ...] = (
    WeightSpec(
        item_id="prompthmr_repo",
        label="PromptHMR 推理源码 (prompt_hmr)",
        rel_path="prompt_hmr/__init__.py",
        description="官方模型定义与图像推理代码（自动从 GitHub 拉取）",
        approx_size_mb=2.0,
        url=PROMPTHMR_REPO_URL,
    ),
    WeightSpec(
        item_id="phmr_checkpoint",
        label="PromptHMR 主模型权重 (checkpoint.ckpt)",
        rel_path="data/pretrain/phmr/checkpoint.ckpt",
        description="单帧人体 SMPL-X 主推理权重（Google Drive）",
        approx_size_mb=2192.0,
        url=PROMPTHMR_CHECKPOINT_FOLDER_URL,
    ),
    WeightSpec(
        item_id="yolov8x",
        label="YOLOv8x 人体检测权重 (yolov8x.pt)",
        rel_path="data/pretrain/yolov8x.pt",
        description="ByteTrack 多人检测与跟踪骨干权重（GitHub Releases）",
        approx_size_mb=130.5,
        url=YOLOV8X_URL,
    ),
    WeightSpec(
        item_id="smpl_supplementary",
        label="SMPL/SMPL-X 映射补充文件 (smpl_mean_params / smplx2smpl)",
        rel_path="data/body_models/smplx2smpl.pkl",
        description="PromptHMR 所需的骨架转换与均值参数文件（Google Drive）",
        approx_size_mb=552.5,
        url=PROMPTHMR_SUPPLEMENTARY_FOLDER_URL,
    ),
    WeightSpec(
        item_id="smplx_neutral",
        label="SMPL-X 中性人体模型 (SMPLX_NEUTRAL.npz)",
        rel_path="data/body_models/smplx/SMPLX_NEUTRAL.npz",
        description="需前往 SMPL-X 官网免费注册登录后下载解压至此路径",
        approx_size_mb=103.7,
        url=SMPLX_OFFICIAL_URL,
        requires_registration=True,
    ),
    WeightSpec(
        item_id="smpl_neutral",
        label="SMPL 中性人体模型 (SMPL_NEUTRAL.pkl)",
        rel_path="data/body_models/smpl/SMPL_NEUTRAL.pkl",
        description="需前往 SMPL 官网免费注册登录后下载解压至此路径",
        approx_size_mb=42.7,
        url=SMPL_OFFICIAL_URL,
        requires_registration=True,
    ),
)

PUBLIC_ITEM_IDS: tuple[str, ...] = tuple(
    spec.item_id for spec in WEIGHT_SPECS if not spec.requires_registration
)


class WeightsDownloadCancelledError(RuntimeError):
    """Raised when a weight download task is cancelled by the user."""


def _is_non_empty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def resolve_weights_root(
    repo_root: Path,
    data_dir: Path | None = None,
    explicit_root: str | Path | None = None,
) -> Path:
    """Resolve the active PromptHMR root directory or return the default target path."""
    if explicit_root is not None and str(explicit_root).strip():
        return Path(explicit_root).expanduser().resolve()

    for env_key in ("V2B_PROMPTHMR_IMAGE_ROOT", "V2B_PROMPTHMR_ROOT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return Path(val).expanduser().resolve()

    bases = [repo_root]
    if data_dir is not None and data_dir.resolve() != repo_root.resolve():
        bases.append(data_dir)

    candidates: list[Path] = []
    for base in bases:
        candidates.extend(sorted(base.glob("prompthmr-repair-*")))
        candidates.append(base / "weights" / "PromptHMR")

    for cand in candidates:
        if (cand / "data" / "pretrain" / "phmr" / "checkpoint.ckpt").is_file():
            return cand.resolve()

    for cand in candidates:
        if cand.is_dir():
            return cand.resolve()

    target_base = data_dir if data_dir is not None else repo_root
    return (target_base / "weights" / "PromptHMR").resolve()


def inspect_weights_status(root_dir: Path) -> dict[str, Any]:
    """Inspect presence and sizes of all required PromptHMR weights and body models."""
    resolved = Path(root_dir).resolve()
    items: list[dict[str, Any]] = []
    missing_public: list[str] = []
    missing_registration: list[str] = []

    for spec in WEIGHT_SPECS:
        target = resolved / spec.rel_path
        extra_ok = True
        if spec.item_id == "smpl_supplementary":
            extra_ok = _is_non_empty_file(resolved / "data" / "smpl_mean_params.npz")
        exists = _is_non_empty_file(target) and extra_ok
        size_mb = round(target.stat().st_size / (1024 * 1024), 2) if _is_non_empty_file(target) else 0.0
        if not exists:
            if spec.requires_registration:
                missing_registration.append(spec.item_id)
            else:
                missing_public.append(spec.item_id)
        items.append({
            "id": spec.item_id,
            "label": spec.label,
            "rel_path": spec.rel_path,
            "full_path": str(target),
            "description": spec.description,
            "approx_size_mb": spec.approx_size_mb,
            "size_mb": size_mb,
            "exists": exists,
            "requires_registration": spec.requires_registration,
            "auto_downloadable": not spec.requires_registration,
            "url": spec.url,
        })

    return {
        "root_dir": str(resolved),
        "items": items,
        "missing_public": missing_public,
        "missing_registration": missing_registration,
        "all_public_ready": len(missing_public) == 0,
        "all_ready": len(missing_public) == 0 and len(missing_registration) == 0,
        "official_links": dict(OFFICIAL_LINKS),
    }


def _check_cancelled(cancel_event: Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise WeightsDownloadCancelledError("权重下载已取消")


def _emit(
    progress_callback: Callable[[str, int], None] | None,
    message: str,
    percent: int,
) -> None:
    if progress_callback is not None:
        progress_callback(message, max(0, min(100, int(percent))))


def _run_subprocess_streamed(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    cancel_event: Event | None = None,
    on_line: Callable[[str], None] | None = None,
) -> None:
    _check_cancelled(cancel_event)
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
    )
    output_lines: list[str] = []
    try:
        assert proc.stdout is not None
        for raw in proc.stdout:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise WeightsDownloadCancelledError("权重下载已取消")
            line = raw.rstrip()
            if line:
                output_lines.append(line)
                if len(output_lines) > 40:
                    output_lines.pop(0)
                if on_line is not None:
                    on_line(line)
        rc = proc.wait()
        if rc != 0:
            tail = "\n".join(output_lines[-10:])
            raise RuntimeError(f"命令执行失败 (exit={rc}): {' '.join(cmd)}\n{tail}")
    finally:
        if proc.stdout is not None:
            proc.stdout.close()


def _download_http_file(
    url: str,
    dest_path: Path,
    *,
    label: str,
    cancel_event: Event | None = None,
    on_progress: Callable[[int, int, int], None] | None = None,
) -> Path:
    _check_cancelled(cancel_event)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "V2B-Studio-Weights-Downloader/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            total = int(resp.headers.get("Content-Length") or "0")
            received = 0
            last_pct = -5
            with part_path.open("wb") as out:
                while True:
                    _check_cancelled(cancel_event)
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    received += len(chunk)
                    if total > 0 and on_progress is not None:
                        pct = int(received * 100 / total)
                        if pct >= last_pct + 5 or pct >= 100:
                            last_pct = pct
                            on_progress(pct, received, total)
        part_path.replace(dest_path)
        return dest_path
    except Exception:
        part_path.unlink(missing_ok=True)
        raise


def _ensure_gdown(
    python_exe: str,
    pip_index_url: str,
    *,
    cancel_event: Event | None = None,
    progress_callback: Callable[[str, int], None] | None = None,
    base_pct: int = 15,
) -> None:
    _check_cancelled(cancel_event)
    probe = subprocess.run(
        [python_exe, "-c", "import gdown"],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode == 0:
        return
    _emit(progress_callback, "正在安装 Google Drive 下载工具 gdown…", base_pct)
    _run_subprocess_streamed(
        [python_exe, "-m", "pip", "install", "-i", pip_index_url, "gdown"],
        cancel_event=cancel_event,
        on_line=lambda line: _emit(progress_callback, line, base_pct),
    )


def _install_prompthmr_source(
    dest_dir: Path,
    *,
    cancel_event: Event | None = None,
    progress_callback: Callable[[str, int], None] | None = None,
    base_pct: int = 10,
) -> None:
    if _is_non_empty_file(dest_dir / "prompt_hmr" / "__init__.py"):
        return
    _emit(progress_callback, "正在从 GitHub 下载 PromptHMR 推理源码…", base_pct)
    zip_path = dest_dir / ".prompthmr-src.zip"
    _download_http_file(
        PROMPTHMR_ARCHIVE_URL,
        zip_path,
        label="PromptHMR 源码",
        cancel_event=cancel_event,
        on_progress=lambda pct, rec, tot: _emit(
            progress_callback,
            f"下载 PromptHMR 源码: {pct}% ({rec / 1048576:.1f}/{tot / 1048576:.1f} MB)",
            base_pct,
        ),
    )
    tmp_extract = dest_dir / ".prompthmr-extract"
    try:
        if tmp_extract.exists():
            shutil.rmtree(tmp_extract, ignore_errors=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_extract)
        top_dirs = [p for p in tmp_extract.iterdir() if p.is_dir()]
        src_root = top_dirs[0] if len(top_dirs) == 1 else tmp_extract
        for sub_name in ("prompt_hmr", "data_config.py"):
            src_item = src_root / sub_name
            dst_item = dest_dir / sub_name
            if src_item.is_dir():
                shutil.copytree(src_item, dst_item, dirs_exist_ok=True)
            elif src_item.is_file():
                dst_item.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_item, dst_item)
        if not _is_non_empty_file(dest_dir / "prompt_hmr" / "__init__.py"):
            raise RuntimeError("解压 PromptHMR 源码后未找到 prompt_hmr/__init__.py")
    finally:
        zip_path.unlink(missing_ok=True)
        shutil.rmtree(tmp_extract, ignore_errors=True)


def _download_phmr_checkpoint(
    dest_dir: Path,
    python_exe: str,
    pip_index_url: str,
    *,
    cancel_event: Event | None = None,
    progress_callback: Callable[[str, int], None] | None = None,
    base_pct: int = 30,
) -> None:
    target = dest_dir / "data" / "pretrain" / "phmr" / "checkpoint.ckpt"
    if _is_non_empty_file(target):
        return
    _ensure_gdown(
        python_exe,
        pip_index_url,
        cancel_event=cancel_event,
        progress_callback=progress_callback,
        base_pct=base_pct,
    )
    pretrain_dir = dest_dir / "data" / "pretrain"
    pretrain_dir.mkdir(parents=True, exist_ok=True)
    _emit(progress_callback, "正在从 Google Drive 下载 PromptHMR 主模型权重 (约 2.19 GB)…", base_pct + 5)
    _run_subprocess_streamed(
        [
            python_exe,
            "-m",
            "gdown",
            "--folder",
            "--remaining-ok",
            "-O",
            str(pretrain_dir),
            PROMPTHMR_CHECKPOINT_FOLDER_URL,
        ],
        cancel_event=cancel_event,
        on_line=lambda line: _emit(progress_callback, line, base_pct + 10),
    )
    # Normalize nested folder layout if gdown saved directly into pretrain/phmr or pretrain/<folder>/phmr
    if not _is_non_empty_file(target):
        for candidate in pretrain_dir.rglob("checkpoint.ckpt"):
            if candidate.is_file() and candidate.stat().st_size > 0:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(candidate), str(target))
                break
    if not _is_non_empty_file(target):
        raise RuntimeError(
            "Google Drive 下载后未找到 data/pretrain/phmr/checkpoint.ckpt；"
            "若遇到 Google Drive 限流，请手动打开官网链接下载后导入。"
        )


def _download_yolov8x(
    dest_dir: Path,
    *,
    cancel_event: Event | None = None,
    progress_callback: Callable[[str, int], None] | None = None,
    base_pct: int = 65,
) -> None:
    target = dest_dir / "data" / "pretrain" / "yolov8x.pt"
    if _is_non_empty_file(target):
        return
    _emit(progress_callback, "正在下载 YOLOv8x 检测权重 (约 130 MB)…", base_pct)
    _download_http_file(
        YOLOV8X_URL,
        target,
        label="yolov8x.pt",
        cancel_event=cancel_event,
        on_progress=lambda pct, rec, tot: _emit(
            progress_callback,
            f"下载 yolov8x.pt: {pct}% ({rec / 1048576:.1f}/{tot / 1048576:.1f} MB)",
            base_pct + int(pct * 0.15),
        ),
    )


def _download_smpl_supplementary(
    dest_dir: Path,
    python_exe: str,
    pip_index_url: str,
    *,
    cancel_event: Event | None = None,
    progress_callback: Callable[[str, int], None] | None = None,
    base_pct: int = 82,
) -> None:
    mean_file = dest_dir / "data" / "smpl_mean_params.npz"
    map_file = dest_dir / "data" / "body_models" / "smplx2smpl.pkl"
    if _is_non_empty_file(mean_file) and _is_non_empty_file(map_file):
        return
    _ensure_gdown(
        python_exe,
        pip_index_url,
        cancel_event=cancel_event,
        progress_callback=progress_callback,
        base_pct=base_pct,
    )
    data_dir = dest_dir / "data"
    smplx_dir = data_dir / "body_models" / "smplx"
    smplx_dir.mkdir(parents=True, exist_ok=True)
    _emit(progress_callback, "正在从 Google Drive 下载 SMPL 补充映射参数 (约 552 MB)…", base_pct + 3)
    _run_subprocess_streamed(
        [
            python_exe,
            "-m",
            "gdown",
            "--folder",
            "--remaining-ok",
            "-O",
            str(data_dir),
            PROMPTHMR_SUPPLEMENTARY_FOLDER_URL,
        ],
        cancel_event=cancel_event,
        on_line=lambda line: _emit(progress_callback, line, base_pct + 6),
    )
    _run_subprocess_streamed(
        [
            python_exe,
            "-m",
            "gdown",
            "--fuzzy",
            "-O",
            str(smplx_dir) + os.sep,
            SMPLX_SUPPLEMENTARY_FILE_URL,
        ],
        cancel_event=cancel_event,
        on_line=lambda line: _emit(progress_callback, line, base_pct + 10),
    )
    if not _is_non_empty_file(map_file):
        for candidate in data_dir.rglob("smplx2smpl.pkl"):
            if candidate.is_file() and candidate.stat().st_size > 0:
                map_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(candidate), str(map_file))
                break
    if not _is_non_empty_file(mean_file):
        for candidate in data_dir.rglob("smpl_mean_params.npz"):
            if candidate.is_file() and candidate.stat().st_size > 0:
                mean_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(candidate), str(mean_file))
                break


def download_public_weights(
    dest_dir: Path,
    *,
    python_exe: str | None = None,
    pip_index_url: str | None = None,
    items: list[str] | None = None,
    progress_callback: Callable[[str, int], None] | None = None,
    cancel_event: Event | None = None,
) -> dict[str, Any]:
    """Download all publicly hosted PromptHMR weights into `dest_dir`."""
    resolved_dest = Path(dest_dir).resolve()
    resolved_dest.mkdir(parents=True, exist_ok=True)
    py_exe = (python_exe or sys.executable).strip() or sys.executable
    pip_idx = (pip_index_url or DEFAULT_PIP_INDEX).strip() or DEFAULT_PIP_INDEX

    selected = set(items) if items else set(PUBLIC_ITEM_IDS)
    unknown = selected - set(PUBLIC_ITEM_IDS)
    if unknown:
        raise ValueError(f"不支持自动下载的权重项: {', '.join(sorted(unknown))}")

    _emit(progress_callback, f"目标权重目录: {resolved_dest}", 2)
    _check_cancelled(cancel_event)

    if "prompthmr_repo" in selected:
        _install_prompthmr_source(
            resolved_dest,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
            base_pct=8,
        )

    if "phmr_checkpoint" in selected:
        _download_phmr_checkpoint(
            resolved_dest,
            py_exe,
            pip_idx,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
            base_pct=25,
        )

    if "yolov8x" in selected:
        _download_yolov8x(
            resolved_dest,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
            base_pct=65,
        )

    if "smpl_supplementary" in selected:
        _download_smpl_supplementary(
            resolved_dest,
            py_exe,
            pip_idx,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
            base_pct=82,
        )

    status = inspect_weights_status(resolved_dest)
    if status["missing_registration"]:
        _emit(
            progress_callback,
            "公开权重下载完成！请按提示前往 SMPL-X / SMPL 官网注册下载受限人体模型。",
            100,
        )
    else:
        _emit(progress_callback, "全部 PromptHMR 权重与人体模型已就绪！", 100)
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect or download PromptHMR public weights.")
    parser.add_argument("--dest", type=Path, required=True, help="Target PromptHMR root directory")
    parser.add_argument("--status", action="store_true", help="Print JSON status and exit")
    parser.add_argument("--python", type=str, default=None, help="Python executable for gdown")
    parser.add_argument("--pip-index", type=str, default=DEFAULT_PIP_INDEX, help="Pip mirror URL")
    parser.add_argument(
        "--items",
        nargs="*",
        default=None,
        help="Optional subset of public weight item IDs to download",
    )
    args = parser.parse_args(argv)

    if args.status:
        print(json.dumps(inspect_weights_status(args.dest), indent=2, ensure_ascii=False))
        return 0

    try:
        result = download_public_weights(
            args.dest,
            python_exe=args.python,
            pip_index_url=args.pip_index,
            items=args.items,
            progress_callback=lambda msg, pct: print(f"[{pct:3d}%] {msg}", flush=True),
        )
    except Exception as exc:
        print(f"[weights-downloader] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1

    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
