"""Inspect and download PromptHMR model weights and supplementary assets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from threading import Event
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request
import zipfile

DEFAULT_PIP_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"

PROMPTHMR_REPO_URL = "https://github.com/yufu-wang/PromptHMR"
PROMPTHMR_ARCHIVE_URL = "https://github.com/yufu-wang/PromptHMR/archive/refs/heads/main.zip"
PROMPTHMR_CHECKPOINT_FOLDER_URL = (
    "https://drive.google.com/drive/folders/1EQ7arZz135T-WpxkS_K1R_hjZp3prh-y?usp=share_link"
)
PROMPTHMR_CHECKPOINT_FILE_URL = (
    "https://drive.google.com/file/d/1uQwMCkkqtyQIwuBeWwE83XcOlISKbTHB/view"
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

PROMPTHMR_CHECKPOINT_MIRROR_URLS: tuple[str, ...] = (
    "https://www.modelscope.cn/models/jijibaojiji/prompt_hmr/resolve/master/pretrain/checkpoint.ckpt",
    "https://www.modelscope.cn/api/v1/models/jijibaojiji/prompt_hmr/repo?Revision=master&FilePath=pretrain%2Fcheckpoint.ckpt",
)
PROMPTHMR_CONFIG_MIRROR_URLS: tuple[str, ...] = (
    "https://www.modelscope.cn/models/jijibaojiji/prompt_hmr/resolve/master/pretrain/config.yaml",
    "https://www.modelscope.cn/api/v1/models/jijibaojiji/prompt_hmr/repo?Revision=master&FilePath=pretrain%2Fconfig.yaml",
)
YOLOV8X_MIRROR_URLS: tuple[str, ...] = (
    "https://www.modelscope.cn/models/Ultralytics/YOLOv8/resolve/master/yolov8x.pt",
    "https://hf-mirror.com/Ultralytics/YOLOv8/resolve/main/yolov8x.pt",
    "https://huggingface.co/Ultralytics/YOLOv8/resolve/main/yolov8x.pt",
    YOLOV8X_URL,
)
SMPL_MEAN_PARAMS_MIRROR_URLS: tuple[str, ...] = (
    "https://hf-mirror.com/qiushuocheng/PromptHMR/resolve/main/pipeline/gvhmr/hmr4d/network/hmr2/configs/smpl_mean_params.npz",
    "https://huggingface.co/qiushuocheng/PromptHMR/resolve/main/pipeline/gvhmr/hmr4d/network/hmr2/configs/smpl_mean_params.npz",
)
SMPLX2SMPL_MIRROR_URLS: tuple[str, ...] = (
    "https://hf-mirror.com/camenduru/WHAM/resolve/main/smplx2smpl.pkl",
    "https://huggingface.co/camenduru/WHAM/resolve/main/smplx2smpl.pkl",
)

OFFICIAL_LINKS: dict[str, str] = {
    "prompthmr_repo": PROMPTHMR_REPO_URL,
    "prompthmr_archive": PROMPTHMR_ARCHIVE_URL,
    "phmr_checkpoint_folder": PROMPTHMR_CHECKPOINT_FOLDER_URL,
    "phmr_checkpoint_file": PROMPTHMR_CHECKPOINT_FILE_URL,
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
        description="单帧人体 SMPL-X 主推理权重（优先 ModelScope 镜像；失败请前往 Google Drive 手动下载）",
        approx_size_mb=2192.0,
        url=PROMPTHMR_CHECKPOINT_FOLDER_URL,
    ),
    WeightSpec(
        item_id="yolov8x",
        label="YOLOv8x 人体检测权重 (yolov8x.pt)",
        rel_path="data/pretrain/yolov8x.pt",
        description="ByteTrack 多人检测与跟踪骨干权重（优先 ModelScope / Hugging Face 镜像）",
        approx_size_mb=130.5,
        url=YOLOV8X_URL,
    ),
    WeightSpec(
        item_id="smpl_supplementary",
        label="SMPL/SMPL-X 映射补充文件 (smpl_mean_params / smplx2smpl)",
        rel_path="data/body_models/smplx2smpl.pkl",
        description="PromptHMR 所需的骨架转换与均值参数文件（优先 Hugging Face 镜像；失败请前往 Google Drive 手动下载）",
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
        "smplx2smpl_joints_exists": _is_non_empty_file(resolved / "data" / "body_models" / "smplx2smpl_joints.npy"),
        "official_links": dict(OFFICIAL_LINKS),
    }


_RE_CLIP_PRETRAINED = re.compile(
    r"(open_clip\.create_model\(\s*['\"]ViT-L-14-quickgelu['\"]\s*,\s*pretrained\s*=\s*)(['\"][^'\"]+['\"])",
    re.DOTALL,
)
_RE_DINO_PRETRAINED = re.compile(
    r"(Dinov2Backbone\([^\n)]*?\bpretrained\s*=\s*)True\b"
)
_SMPL_JOINTS_ORIG = (
    "self.register_buffer('smpl_joints', torch.from_numpy(np.load(SMPLX2SMPL_JOINTS)).float())"
)
_SMPL_JOINTS_PATCHED = (
    "self.register_buffer('smpl_joints', "
    "torch.from_numpy(np.load(SMPLX2SMPL_JOINTS)).float() "
    "if __import__('os').path.isfile(SMPLX2SMPL_JOINTS) "
    "else torch.zeros((33, 10475), dtype=torch.float32))"
)


def patch_prompthmr_offline_source(dest_dir: Path) -> dict[str, bool]:
    """Idempotently patch PromptHMR inference source so loading checkpoint.ckpt never downloads HF/Hub weights.

    `checkpoint.ckpt` already stores all 152 `clip_encoder` weights, all 343 `image_encoder.backbone`
    weights, and the exact `(33, 10475)` `smplx.smpl_joints` buffer, and `load_model_from_folder`
    immediately overwrites them with `load_state_dict(..., strict=True)`.
    """
    root = Path(dest_dir).resolve()
    patched = {"clip_encoder": False, "image_encoder": False, "smpl_wrapper": False}

    clip_file = root / "prompt_hmr" / "models" / "components" / "clip_encoder.py"
    if clip_file.is_file():
        text = clip_file.read_text(encoding="utf-8", errors="replace")
        updated, count = _RE_CLIP_PRETRAINED.subn(r"\1None", text)
        if count > 0 and updated != text:
            clip_file.write_text(updated, encoding="utf-8")
            patched["clip_encoder"] = True

    img_file = root / "prompt_hmr" / "models" / "components" / "image_encoder.py"
    if img_file.is_file():
        text = img_file.read_text(encoding="utf-8", errors="replace")
        updated, count = _RE_DINO_PRETRAINED.subn(r"\1False", text)
        if count > 0 and updated != text:
            img_file.write_text(updated, encoding="utf-8")
            patched["image_encoder"] = True

    smpl_file = root / "prompt_hmr" / "smpl_family" / "smpl_wrapper.py"
    if smpl_file.is_file():
        text = smpl_file.read_text(encoding="utf-8", errors="replace")
        if _SMPL_JOINTS_ORIG in text and _SMPL_JOINTS_PATCHED not in text:
            updated = text.replace(_SMPL_JOINTS_ORIG, _SMPL_JOINTS_PATCHED, 1)
            smpl_file.write_text(updated, encoding="utf-8")
            patched["smpl_wrapper"] = True

    return patched


def materialize_smplx2smpl_joints(dest_dir: Path, *, python_exe: str | None = None) -> bool:
    """Extract bit-for-bit exact `smplx2smpl_joints.npy` from `checkpoint.ckpt` if absent on disk."""
    root = Path(dest_dir).resolve()
    target = root / "data" / "body_models" / "smplx2smpl_joints.npy"
    if _is_non_empty_file(target):
        return True
    ckpt = root / "data" / "pretrain" / "phmr" / "checkpoint.ckpt"
    if not _is_non_empty_file(ckpt):
        return False

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp.npy")

    # 1. Try in-process when torch + numpy are installed in the active Python environment.
    try:
        import numpy as np
        import torch

        payload = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        sd = payload.get("state_dict") if isinstance(payload, dict) else None
        tensor = sd.get("smplx.smpl_joints") if isinstance(sd, dict) else None
        if tensor is not None:
            arr = tensor.detach().cpu().numpy().astype(np.float32)
            np.save(tmp_path, arr)
            tmp_path.replace(target)
            return _is_non_empty_file(target)
    except Exception:
        tmp_path.unlink(missing_ok=True)

    # 2. Fallback to the provided PromptHMR Python executable (which has torch + numpy).
    if python_exe and Path(python_exe).is_file():
        script = (
            "import sys, numpy as np, torch\n"
            "ckpt, tmp, dst = sys.argv[1], sys.argv[2], sys.argv[3]\n"
            "data = torch.load(ckpt, map_location='cpu', weights_only=True)\n"
            "sd = data.get('state_dict') if isinstance(data, dict) else None\n"
            "t = sd.get('smplx.smpl_joints') if isinstance(sd, dict) else None\n"
            "if t is None: sys.exit(2)\n"
            "np.save(tmp, t.detach().cpu().numpy().astype(np.float32))\n"
            "import os; os.replace(tmp, dst)\n"
        )
        try:
            proc = subprocess.run(
                [str(python_exe), "-c", script, str(ckpt), str(tmp_path), str(target)],
                capture_output=True, text=True, timeout=60, check=False,
            )
            if proc.returncode == 0 and _is_non_empty_file(target):
                return True
        except Exception:
            pass
        finally:
            tmp_path.unlink(missing_ok=True)

    return False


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


def _describe_mirror(url: str) -> str:
    host = (urllib.parse.urlsplit(url).netloc or "").lower()
    if "modelscope.cn" in host:
        return "ModelScope 镜像"
    if "hf-mirror.com" in host:
        return "HF-Mirror 镜像"
    if "huggingface.co" in host:
        return "Hugging Face"
    if "github.com" in host or "githubusercontent.com" in host:
        return "GitHub"
    return host or "镜像源"


def _parse_total_bytes(headers: Any, content_length: int, resumed_offset: int, status: int) -> int:
    if status == 206:
        cr = str(headers.get("Content-Range") or "")
        if "/" in cr:
            tail = cr.rsplit("/", 1)[-1].strip()
            if tail.isdigit():
                return int(tail)
        return resumed_offset + content_length if content_length > 0 else 0
    return content_length


def _download_http_file(
    url: str,
    dest_path: Path,
    *,
    label: str,
    cancel_event: Event | None = None,
    on_progress: Callable[[int, int, int], None] | None = None,
    _allow_range_reset: bool = True,
) -> Path:
    _check_cancelled(cancel_event)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")
    existing_size = part_path.stat().st_size if part_path.is_file() else 0
    headers = {"User-Agent": "V2B-Studio-Weights-Downloader/1.0"}
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            status = getattr(resp, "status", 200)
            ct = str(resp.headers.get("Content-Type") or "").lower()
            if (
                dest_path.suffix.lower() in {".ckpt", ".pt", ".pkl", ".npz", ".zip"}
                and ct.startswith("text/html")
            ):
                part_path.unlink(missing_ok=True)
                raise RuntimeError(f"镜像返回 HTML 页面而非模型文件 ({url})")

            cl = int(resp.headers.get("Content-Length") or "0")
            resumed = existing_size > 0 and status == 206
            total = _parse_total_bytes(resp.headers, cl, existing_size if resumed else 0, status)
            received = existing_size if resumed else 0
            last_pct = int(received * 100 / total) if total > 0 else -5
            mode = "ab" if resumed else "wb"
            with part_path.open(mode) as out:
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
    except WeightsDownloadCancelledError:
        part_path.unlink(missing_ok=True)
        raise
    except urllib.error.HTTPError as err:
        if err.code == 416 and existing_size > 0 and _allow_range_reset:
            part_path.unlink(missing_ok=True)
            return _download_http_file(
                url,
                dest_path,
                label=label,
                cancel_event=cancel_event,
                on_progress=on_progress,
                _allow_range_reset=False,
            )
        raise


def _download_from_mirrors(
    urls: tuple[str, ...],
    dest_path: Path,
    *,
    label: str,
    manual_url: str,
    cancel_event: Event | None = None,
    progress_callback: Callable[[str, int], None] | None = None,
    base_pct: int = 0,
    span_pct: int = 10,
) -> Path:
    last_err: Exception | None = None
    part_path = dest_path.with_name(dest_path.name + ".part")
    for idx, url in enumerate(urls):
        _check_cancelled(cancel_event)
        mirror_name = _describe_mirror(url)
        _emit(progress_callback, f"尝试从 {mirror_name} 下载 {label}…", base_pct)
        if idx > 0:
            part_path.unlink(missing_ok=True)
        for attempt in range(2):
            _check_cancelled(cancel_event)
            try:
                return _download_http_file(
                    url,
                    dest_path,
                    label=label,
                    cancel_event=cancel_event,
                    on_progress=lambda pct, rec, tot: _emit(
                        progress_callback,
                        f"[{mirror_name}] 下载 {label}: {pct}% ({rec / 1048576:.1f}/{tot / 1048576:.1f} MB)",
                        base_pct + int(pct * span_pct / 100),
                    ),
                )
            except WeightsDownloadCancelledError:
                raise
            except urllib.error.HTTPError as err:
                last_err = err
                if err.code in (403, 404, 410) or attempt == 1:
                    _emit(progress_callback, f"[{mirror_name}] HTTP {err.code}，切换下一个镜像…", base_pct)
                    break
            except Exception as err:
                last_err = err
                if attempt == 1:
                    _emit(progress_callback, f"[{mirror_name}] 下载失败 ({err})，尝试下一镜像…", base_pct)

    fallback_target = "Google Drive" if "drive.google.com" in manual_url else "官方链接"
    msg = (
        f"{label} 从 ModelScope / Hugging Face 镜像拉取失败，"
        f"请前往 {fallback_target} 手动下载并放到 {dest_path}：{manual_url}"
        f"（最后错误：{last_err}）"
    )
    _emit(progress_callback, msg, base_pct)
    raise RuntimeError(msg)


def _install_prompthmr_source(
    dest_dir: Path,
    *,
    cancel_event: Event | None = None,
    progress_callback: Callable[[str, int], None] | None = None,
    base_pct: int = 10,
) -> None:
    if _is_non_empty_file(dest_dir / "prompt_hmr" / "__init__.py"):
        patch_prompthmr_offline_source(dest_dir)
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
        patch_prompthmr_offline_source(dest_dir)
    finally:
        zip_path.unlink(missing_ok=True)
        shutil.rmtree(tmp_extract, ignore_errors=True)


def _download_phmr_checkpoint(
    dest_dir: Path,
    *,
    cancel_event: Event | None = None,
    progress_callback: Callable[[str, int], None] | None = None,
    base_pct: int = 25,
) -> None:
    phmr_dir = dest_dir / "data" / "pretrain" / "phmr"
    cfg_target = phmr_dir / "config.yaml"
    target = phmr_dir / "checkpoint.ckpt"
    if not _is_non_empty_file(cfg_target):
        try:
            _download_from_mirrors(
                PROMPTHMR_CONFIG_MIRROR_URLS,
                cfg_target,
                label="config.yaml",
                manual_url=PROMPTHMR_CHECKPOINT_FOLDER_URL,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
                base_pct=base_pct,
                span_pct=2,
            )
        except WeightsDownloadCancelledError:
            raise
        except Exception:
            pass
    if _is_non_empty_file(target):
        return
    _emit(progress_callback, "正在从 ModelScope 镜像下载 PromptHMR 主模型权重 (约 2.14 GB)…", base_pct + 2)
    _download_from_mirrors(
        PROMPTHMR_CHECKPOINT_MIRROR_URLS,
        target,
        label="checkpoint.ckpt",
        manual_url=PROMPTHMR_CHECKPOINT_FOLDER_URL,
        cancel_event=cancel_event,
        progress_callback=progress_callback,
        base_pct=base_pct + 2,
        span_pct=36,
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
    _emit(progress_callback, "正在从 ModelScope / Hugging Face 镜像下载 YOLOv8x 检测权重 (约 130 MB)…", base_pct)
    _download_from_mirrors(
        YOLOV8X_MIRROR_URLS,
        target,
        label="yolov8x.pt",
        manual_url=YOLOV8X_URL,
        cancel_event=cancel_event,
        progress_callback=progress_callback,
        base_pct=base_pct,
        span_pct=15,
    )


def _download_smpl_supplementary(
    dest_dir: Path,
    *,
    cancel_event: Event | None = None,
    progress_callback: Callable[[str, int], None] | None = None,
    base_pct: int = 82,
) -> None:
    mean_file = dest_dir / "data" / "smpl_mean_params.npz"
    map_file = dest_dir / "data" / "body_models" / "smplx2smpl.pkl"
    if _is_non_empty_file(mean_file) and _is_non_empty_file(map_file):
        return
    if not _is_non_empty_file(mean_file):
        _download_from_mirrors(
            SMPL_MEAN_PARAMS_MIRROR_URLS,
            mean_file,
            label="smpl_mean_params.npz",
            manual_url=PROMPTHMR_SUPPLEMENTARY_FOLDER_URL,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
            base_pct=base_pct,
            span_pct=4,
        )
    if not _is_non_empty_file(map_file):
        _emit(progress_callback, "正在从 Hugging Face 镜像下载 SMPL-X 映射文件 smplx2smpl.pkl (约 551 MB)…", base_pct + 4)
        _download_from_mirrors(
            SMPLX2SMPL_MIRROR_URLS,
            map_file,
            label="smplx2smpl.pkl",
            manual_url=PROMPTHMR_SUPPLEMENTARY_FOLDER_URL,
            cancel_event=cancel_event,
            progress_callback=progress_callback,
            base_pct=base_pct + 4,
            span_pct=12,
        )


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
    del pip_index_url  # Preserved for CLI/caller backwards compatibility.
    resolved_dest = Path(dest_dir).resolve()
    resolved_dest.mkdir(parents=True, exist_ok=True)

    selected = set(items) if items else set(PUBLIC_ITEM_IDS)
    unknown = selected - set(PUBLIC_ITEM_IDS)
    if unknown:
        raise ValueError(f"不支持自动下载的权重项: {', '.join(sorted(unknown))}")

    _emit(progress_callback, f"目标权重目录: {resolved_dest}", 2)
    _check_cancelled(cancel_event)

    failures: list[str] = []
    steps: list[tuple[str, Callable[[], None]]] = [
        (
            "prompthmr_repo",
            lambda: _install_prompthmr_source(
                resolved_dest,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
                base_pct=8,
            ),
        ),
        (
            "phmr_checkpoint",
            lambda: _download_phmr_checkpoint(
                resolved_dest,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
                base_pct=25,
            ),
        ),
        (
            "yolov8x",
            lambda: _download_yolov8x(
                resolved_dest,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
                base_pct=65,
            ),
        ),
        (
            "smpl_supplementary",
            lambda: _download_smpl_supplementary(
                resolved_dest,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
                base_pct=82,
            ),
        ),
    ]
    for item_id, fn in steps:
        if item_id not in selected:
            continue
        try:
            fn()
        except WeightsDownloadCancelledError:
            raise
        except Exception as exc:
            failures.append(str(exc))

    if failures:
        summary = (
            "部分公开权重无法从 ModelScope / Hugging Face 镜像拉取，请前往 Google Drive 手动下载后放入对应目录：\n- "
            + "\n- ".join(failures)
        )
        _emit(progress_callback, summary, 100)
        raise RuntimeError(summary)

    # Ensure offline inference patches and smplx2smpl_joints.npy are always materialized when possible.
    patch_prompthmr_offline_source(resolved_dest)
    materialize_smplx2smpl_joints(resolved_dest, python_exe=python_exe)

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
