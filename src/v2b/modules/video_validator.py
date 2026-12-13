"""Video pre-flight validation (shot-cut detection, decode checks) and structured Chinese pipeline error classification."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any


MAX_UPLOAD_BYTES = 128 * 1024**2
MIN_VIDEO_FRAMES = 16
MAX_VIDEO_FPS = 60.0


def _make_issue(
    code: str,
    title: str,
    message: str,
    suggestions: list[str],
    *,
    severity: str = "error",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    issue: dict[str, Any] = {
        "code": code,
        "severity": severity,
        "title": title,
        "message": message,
        "suggestions": suggestions,
    }
    if details:
        issue["details"] = details
    return issue


def detect_shot_cuts(
    hist_diffs: list[float],
    luma_diffs: list[float],
    fps: float,
    *,
    min_gap_frames: int = 5,
    cut_sensitivity: float = 0.5,
) -> list[dict[str, Any]]:
    """Detect hard shot cuts from consecutive-frame HSV histogram and luma MAD curves.

    Combines absolute thresholds with local rolling-median contrast so smooth fast camera
    pans do not trigger false positives while genuine scene edits are caught reliably.
    """
    if isinstance(cut_sensitivity, bool) or not 0.1 <= cut_sensitivity <= 1.0:
        raise ValueError("cut_sensitivity must be between 0.1 and 1.0")
    threshold_scale = 1.0 + (0.5 - cut_sensitivity)
    n = min(len(hist_diffs), len(luma_diffs))
    if n < 3:
        return []

    raw_cuts: list[dict[str, Any]] = []
    window = 6
    for i in range(n):
        h_val = float(hist_diffs[i])
        l_val = float(luma_diffs[i])
        # Build local neighborhood excluding [i-1, i, i+1] to avoid bleed from a 2-frame transition
        lo = max(0, i - window)
        hi = min(n, i + window + 1)
        neighbors_h = [hist_diffs[j] for j in range(lo, hi) if abs(j - i) > 1]
        neighbors_l = [luma_diffs[j] for j in range(lo, hi) if abs(j - i) > 1]
        if not neighbors_h:
            neighbors_h = [hist_diffs[j] for j in range(lo, hi) if j != i]
            neighbors_l = [luma_diffs[j] for j in range(lo, hi) if j != i]
        neighbors_h_sorted = sorted(neighbors_h)
        neighbors_l_sorted = sorted(neighbors_l)
        local_h_med = neighbors_h_sorted[len(neighbors_h_sorted) // 2] if neighbors_h_sorted else 0.0
        local_l_med = neighbors_l_sorted[len(neighbors_l_sorted) // 2] if neighbors_l_sorted else 0.0

        # A genuine hard cut causes an abrupt simultaneous jump in both color distribution and luminance.
        strong_spike = (
            h_val >= 0.42 * threshold_scale
            and l_val >= 0.14 * threshold_scale
            and h_val >= (local_h_med * 2.8 + 0.16) * threshold_scale
            and l_val >= (local_l_med * 2.2 + 0.06) * threshold_scale
        )
        extreme_jump = (
            h_val >= 0.62 * threshold_scale
            and l_val >= 0.22 * threshold_scale
            and h_val >= (local_h_med * 2.0 + 0.12) * threshold_scale
        )
        # Also catch same-palette hard cuts (e.g. two shots in the same white room) where structure jumps sharply.
        structural_cut = (
            l_val >= 0.26 * threshold_scale
            and h_val >= 0.25 * threshold_scale
            and l_val >= (local_l_med * 3.5 + 0.12) * threshold_scale
        )
        # Same-scene camera angle cuts (shared color palette, sudden framing switch with very high local contrast).
        angle_cut = (
            h_val >= 0.28 * threshold_scale
            and l_val >= 0.13 * threshold_scale
            and h_val >= (local_h_med * 3.5 + 0.14) * threshold_scale
            and l_val >= (local_l_med * 4.0 + 0.09) * threshold_scale
        )

        if strong_spike or extreme_jump or structural_cut or angle_cut:
            frame_idx = i + 1  # transition between frame i and frame i+1
            score = round(min(1.0, 0.6 * h_val + 0.8 * l_val), 3)
            raw_cuts.append({
                "frame": frame_idx,
                "time_sec": round(frame_idx / max(fps, 1.0), 2),
                "hist_diff": round(h_val, 3),
                "luma_diff": round(l_val, 3),
                "score": score,
            })

    # Merge cuts within min_gap_frames, keeping the strongest spike in each cluster.
    merged: list[dict[str, Any]] = []
    for cut in raw_cuts:
        if merged and cut["frame"] - merged[-1]["frame"] <= min_gap_frames:
            if cut["score"] > merged[-1]["score"]:
                merged[-1] = cut
        else:
            merged.append(cut)
    return merged


def analyze_video_preflight(
    video_path: Path,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
    min_frames: int = MIN_VIDEO_FRAMES,
    max_fps: float = MAX_VIDEO_FPS,
    cut_sensitivity: float = 0.5,
) -> dict[str, Any]:
    """Run fast video validation: container/codec decode, bounds, and single-shot cut detection."""
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    shot_cuts: list[dict[str, Any]] = []
    meta: dict[str, Any] = {
        "width": 0,
        "height": 0,
        "fps": 0.0,
        "frame_count": 0,
        "duration_sec": 0.0,
        "file_size_bytes": 0,
    }

    if not video_path.is_file():
        errors.append(_make_issue(
            "INVALID_VIDEO_FORMAT",
            "找不到视频文件",
            f"视频文件不存在：{video_path.name}",
            ["请重新选择有效的本地 MP4 视频文件。"],
        ))
        return {"ok": False, "meta": meta, "shot_cuts": shot_cuts, "errors": errors, "warnings": warnings}

    file_size = video_path.stat().st_size
    meta["file_size_bytes"] = file_size
    if file_size <= 0 or file_size > max_bytes:
        errors.append(_make_issue(
            "VIDEO_TOO_LARGE",
            "视频文件大小不符合要求",
            f"当前文件大小 {file_size / (1024 ** 2):.1f} MiB，允许范围为 0 ~ {max_bytes // (1024 ** 2)} MiB。",
            [
                "请裁剪为较短的单镜头片段，或适当压缩码率至 128 MiB 以内。",
            ],
        ))
        return {"ok": False, "meta": meta, "shot_cuts": shot_cuts, "errors": errors, "warnings": warnings}

    try:
        import cv2
        import numpy as np
    except ImportError:
        warnings.append(_make_issue(
            "PREFLIGHT_OPENCV_MISSING",
            "无法执行本地视频预检",
            "当前 Python 环境缺少 OpenCV / NumPy，跳过自动切镜预检。",
            ["如需启用切镜自动检测，请安装 opencv-python 与 numpy。"],
            severity="warning",
        ))
        return {"ok": True, "meta": meta, "shot_cuts": shot_cuts, "errors": errors, "warnings": warnings}

    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            errors.append(_make_issue(
                "INVALID_VIDEO_FORMAT",
                "视频无法解码或格式损坏",
                "OpenCV 无法打开该视频文件，可能是封装格式非标准 MP4、编码损坏或文件不完整。",
                [
                    "请使用 H.264 编码的标准 MP4（.mp4）文件。",
                    "可使用 FFmpeg 重新封装：ffmpeg -i input.mov -c:v libx264 -pix_fmt yuv420p output.mp4",
                ],
            ))
            return {"ok": False, "meta": meta, "shot_cuts": shot_cuts, "errors": errors, "warnings": warnings}

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        meta["width"] = width
        meta["height"] = height
        meta["fps"] = round(fps, 3) if math.isfinite(fps) else 0.0

        if width <= 0 or height <= 0:
            errors.append(_make_issue(
                "INVALID_VIDEO_FORMAT",
                "视频画面尺寸无效",
                "无法读取有效的视频宽和高，文件可能缺少视频流或已损坏。",
                ["请确认文件包含正常画面流，并重新导出为标准 H.264 MP4。"],
            ))
            return {"ok": False, "meta": meta, "shot_cuts": shot_cuts, "errors": errors, "warnings": warnings}

        if not math.isfinite(fps) or fps <= 0.0 or fps > max_fps:
            errors.append(_make_issue(
                "VIDEO_FPS_UNSUPPORTED",
                "视频帧率超出支持范围",
                f"检测到帧率为 {fps:.2f} FPS，当前支持固定帧率且不超过 {int(max_fps)} FPS 的视频。",
                [
                    "请将视频转为 24 / 25 / 30 / 60 FPS 的固定帧率（CFR）MP4。",
                    "手机拍摄的可变帧率（VFR）视频建议先转固定帧率以避免音画和运镜错位。",
                ],
                details={"fps": fps, "max_fps": max_fps},
            ))

        # Decode frames at low resolution (160x90) for fast, accurate shot-cut & motion analysis.
        decoded = 0
        prev_hist = None
        prev_gray = None
        hist_diffs: list[float] = []
        luma_diffs: list[float] = []

        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            decoded += 1
            small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
            cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

            if prev_hist is not None and prev_gray is not None:
                h_dist = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                l_diff = float(np.mean(np.abs(gray - prev_gray)))
                hist_diffs.append(h_dist)
                luma_diffs.append(l_diff)

            prev_hist = hist
            prev_gray = gray

        frame_count = decoded or reported_frames
        meta["frame_count"] = frame_count
        meta["duration_sec"] = round(frame_count / fps, 2) if (fps > 0 and math.isfinite(fps)) else 0.0

        if decoded < min_frames:
            errors.append(_make_issue(
                "VIDEO_TOO_SHORT",
                "视频帧数过短",
                f"仅解码出 {decoded} 帧（要求至少 {min_frames} 帧连续画面），无法稳定恢复人物运动与背景运镜。",
                [
                    f"请上传至少包含 {min_frames} 帧（建议 2 秒以上）的连续单镜头片段。",
                ],
                details={"decoded_frames": decoded, "min_frames": min_frames},
            ))
            return {"ok": False, "meta": meta, "shot_cuts": shot_cuts, "errors": errors, "warnings": warnings}

        # Shot-cut detection
        effective_fps = fps if (math.isfinite(fps) and fps > 0) else 24.0
        shot_cuts = detect_shot_cuts(hist_diffs, luma_diffs, effective_fps, cut_sensitivity=cut_sensitivity)
        if shot_cuts:
            cut_desc = "、".join(f"第 {c['frame']} 帧 ({c['time_sec']:.2f}s)" for c in shot_cuts[:5])
            if len(shot_cuts) > 5:
                cut_desc += f" 等共 {len(shot_cuts)} 处"
            errors.append(_make_issue(
                "MULTI_SHOT_DETECTED",
                "检测到非同一镜头视频（存在剪辑/切镜）",
                f"在 {cut_desc} 处检测到明显画面切镜。当前流程要求单个连续镜头，否则背景运镜求解和人物跟踪会断裂。",
                [
                    "请先使用剪辑工具按切镜点拆分，只上传单个连续镜头片段。",
                    "如果该处仅是闪光灯、曝光突变或极快甩镜导致的误判，可勾选下方「忽略切镜预检强制继续」。",
                ],
                details={"cut_count": len(shot_cuts), "shot_cuts": shot_cuts},
            ))

        # Low-motion warning (non-blocking): static camera may lack parallax for COLMAP.
        if luma_diffs:
            mean_luma = float(sum(luma_diffs) / len(luma_diffs))
            p90_luma = float(sorted(luma_diffs)[int(0.9 * (len(luma_diffs) - 1))])
            if mean_luma < 0.008 and p90_luma < 0.015:
                warnings.append(_make_issue(
                    "LOW_CAMERA_MOTION_WARNING",
                    "画面整体变化极小（可能为固定机位）",
                    "检测到整段视频像素变化很小。如果机位完全静止且缺少背景视差，COLMAP 背景运镜反求可能会失败。",
                    [
                        "建议优先使用带有平移/推拉/环绕运动的单镜头视频以获得稳定相机轨迹。",
                    ],
                    severity="warning",
                ))
        if meta["duration_sec"] > 30.0:
            warnings.append(_make_issue(
                "LONG_CLIP_WARNING",
                "视频时长较长，处理耗时将显著增加",
                f"当前片段共 {frame_count} 帧（约 {meta['duration_sec']:.1f} 秒），在 8GB 显存本机逐帧推理预计耗时较长。",
                [
                    "建议单次测试先截取 3–15 秒的连续镜头验证效果。",
                ],
                severity="warning",
            ))
    finally:
        capture.release()

    return {
        "ok": len(errors) == 0,
        "meta": meta,
        "shot_cuts": shot_cuts,
        "errors": errors,
        "warnings": warnings,
    }


def classify_pipeline_error(exc_or_msg: Exception | str) -> dict[str, Any]:
    """Map raw Python/COLMAP/PromptHMR/Blender errors to clear structured Chinese diagnostics."""
    raw = str(exc_or_msg).strip() or "未知错误"
    low = raw.lower()

    if "SELECTED_ACTOR_NOT_TRACKED" in raw:
        return dict(error_code="SELECTED_ACTOR_NOT_TRACKED", error_title="点选主角未能持续追踪",
                    error=raw, suggestions=["选择人物清晰且无遮挡的参考帧，或缩短切片后重新点选。"], raw_detail=raw)
    if getattr(exc_or_msg, "error_code", None) == "ACTOR_DETECTOR_UNAVAILABLE":
        return dict(error_code="ACTOR_DETECTOR_UNAVAILABLE", error_title="人物检测器未就绪",
                    error=raw, suggestions=["可清除筛选并继续全员自动追踪。"], raw_detail=raw)

    if "flowhmr" in low:
        if any(token in low for token in ("out of memory", "outofmemory", "flowhmr_oom", "cuda oom")):
            return dict(error_code="FLOWHMR_OOM", error_title="FlowHMR 显存不足", error=raw,
                        suggestions=["8 GB 显卡请降低 sam_chunk_size（V2B_FLOWHMR_SAM_CHUNK_SIZE=8 或 4）。",
                                     "设置 V2B_FLOWHMR_CAMERA_BACKEND=simplevo，或切回 PromptHMR。"], raw_detail=raw)
        if "flowhmr_env_missing" in low or "no module named" in low or "importerror" in low:
            return dict(error_code="FLOWHMR_ENV_MISSING", error_title="FlowHMR 环境未就绪", error=raw,
                        suggestions=["请在环境向导选择 FlowHMR 仓库和独立 CUDA 环境，检查 V2B_FLOWHMR_ROOT 与 V2B_FLOWHMR_PYTHON。",
                                     "也可切回默认 PromptHMR。"], raw_detail=raw)
        if any(token in low for token in ("flowhmr_weights_missing", "missing weights", "weights missing",
                                          ".ckpt", "smplh", "smpl-h", "sam-3d-body", "safetensors")):
            return dict(error_code="FLOWHMR_WEIGHTS_MISSING", error_title="FlowHMR 缺少模型文件", error=raw,
                        suggestions=["检查主权重和 config.yml，申请 SAM 3D Body 的 Hugging Face (HF) 授权并安装 SMPL-H 模型。",
                                     "核对检测器与相机权重，或改用 simplevo。"], raw_detail=raw)

    if "non-single-shot" in low or "非同一镜头" in raw or "切镜" in raw:
        return {
            "error_code": "MULTI_SHOT_DETECTED",
            "error_title": "检测到非同一镜头视频（存在剪辑/切镜）",
            "error": raw,
            "suggestions": [
                "请将视频按镜头切换点裁成单个连续镜头后再重新上传。",
                "若仅为闪光或曝光跳变，可勾选「忽略切镜预检」再次尝试。",
            ],
            "raw_detail": raw,
        }

    if "background reconstruction could not connect the full shot" in low:
        match = re.search(r"recovered frames (\d+)[–-](\d+)\s+of\s+0[–-](\d+),\s+largest gap\s+(\d+)", raw)
        extra = ""
        if match:
            extra = f"（仅连通了第 {match.group(1)}–{match.group(2)} 帧 / 共 0–{match.group(3)} 帧，最大断档 {match.group(4)} 帧）"
        return {
            "error_code": "CAMERA_SHOT_DISCONNECTED",
            "error_title": "相机运镜重建中断（可能存在切镜或背景遮挡）",
            "error": f"背景特征无法贯通整段视频{extra}。常见原因包括：视频内含隐藏切镜、快速运动模糊、大面积前景遮挡背景或纯旋转/静止机位。",
            "suggestions": [
                "检查视频是否在断档帧附近发生了镜头切换、黑屏或大幅遮挡，必要时裁剪为更干净的单镜头片段。",
                "确保画面中保留一定比例清晰且有纹理的静态背景。",
            ],
            "raw_detail": raw,
        }

    if "could not recover camera motion from the visible background" in low:
        return {
            "error_code": "CAMERA_STATIC_OR_LOW_TEXTURE",
            "error_title": "无法从静态背景恢复相机运镜",
            "error": "COLMAP 未能从背景中提取并匹配足够的三维特征点，无法求解相机轨迹。",
            "suggestions": [
                "确认视频不是纯固定机位、纯白墙/虚化背景或人物占满整个画面导致无背景可见。",
                "建议使用有明确静态背景纹理且带轻微运镜位移的片段。",
            ],
            "raw_detail": raw,
        }

    if "estimate camera translation scale" in low or "too short to estimate camera translation scale" in low:
        return {
            "error_code": "CAMERA_SCALE_FAILED",
            "error_title": "无法通过脚部接触估计场景尺度",
            "error": "相机轨迹已初步解出，但视频中缺少足够稳定的低运动脚部支撑帧，无法将相机位移对齐到真实人体尺度。",
            "suggestions": [
                "确保画面中至少有一名人物的下半身与双脚可见，且包含正常站立或行走落脚帧。",
                "半身特写或双脚全程出画的片段目前无法自动标定平移尺度。",
            ],
            "raw_detail": raw,
        }

    if "no person was tracked throughout the clip" in low:
        return {
            "error_code": "NO_PERSISTENT_PERSON",
            "error_title": "未能全程持续跟踪到同一人物",
            "error": "YOLO + ByteTrack 未找到从头到尾持续出现在镜头中的角色（可能画面无人、角色中途进出画面、严重遮挡或存在切镜）。",
            "suggestions": [
                "请裁剪视频，确保至少有一名主要人物在片段首尾全程可见。",
                "若存在人物被长时间完全遮挡或镜头切换，请分段截取后再生成。",
            ],
            "raw_detail": raw,
        }

    if "人物提示词" in raw and ("跟踪到" in raw or "最多" in raw):
        return {
            "error_code": "TOO_MANY_PROMPTS",
            "error_title": "人物提示词行数与人数不匹配",
            "error": raw,
            "suggestions": [
                "人物提示词按首帧人物从左到右每人一行填写，总行数不能超过实际全程跟踪到的人数。",
                "不确定人数时可留空人物提示词直接生成。",
            ],
            "raw_detail": raw,
        }

    if "at least 16 frames" in low or "video ended before" in low:
        return {
            "error_code": "VIDEO_TOO_SHORT",
            "error_title": "视频帧数不足或尾部读取异常",
            "error": "视频有效帧数不足 16 帧或结尾帧损坏，无法完成连续运镜与动作恢复。",
            "suggestions": [
                "请上传至少 16 帧（建议 2 秒以上）且封装完整的标准 MP4 视频。",
            ],
            "raw_detail": raw,
        }

    if "up to 60 fps" in low or "dimensions, frame count and fps" in low or "cannot decode video" in low:
        return {
            "error_code": "VIDEO_FPS_UNSUPPORTED",
            "error_title": "视频编码或帧率不受支持",
            "error": "无法读取有效帧率/尺寸，或视频帧率超过 60 FPS。",
            "suggestions": [
                "请将视频转为 H.264 编码、固定帧率（≤ 60 FPS）的标准 MP4 文件。",
            ],
            "raw_detail": raw,
        }

    if "cuda" in low or "out of memory" in low or "vram" in low:
        return {
            "error_code": "GPU_OOM_OR_CUDA_MISSING",
            "error_title": "GPU 环境不可用或显存不足",
            "error": "PromptHMR 人体推理需要可用的 NVIDIA CUDA GPU，且当前可用显存需满足推理预算。",
            "suggestions": [
                "关闭其他占用显存的程序（如多余的 Blender 渲染窗口或游戏）后重试。",
                "确认已安装带 CUDA 支持的 PyTorch 环境，并尝试缩短视频时长或降低分辨率。",
            ],
            "raw_detail": raw,
        }

    if "MISSING_BODY_MODEL_FILES" in raw or "smplx_neutral" in low or "smpl_neutral" in low or "smplx2smpl_joints" in low:
        return {
            "error_code": "MISSING_BODY_MODEL_FILES",
            "error_title": "缺少必需的 SMPL / SMPL-X 人体模型文件",
            "error": raw,
            "suggestions": [
                "前往「环境配置」将 PromptHMR 目录指向已包含 SMPLX_NEUTRAL.npz 与 SMPL_NEUTRAL.pkl 的完整目录。",
                "若为新下载的权重目录，请将官网注册下载的 SMPLX_NEUTRAL.npz 与 SMPL_NEUTRAL.pkl 放入 data/body_models/ 对应子目录后重试。",
            ],
            "raw_detail": raw,
        }

    if "prompthmr" in low or "pycolmap" in low:
        return {
            "error_code": "PROMPTHMR_ENV_MISSING",
            "error_title": "推理环境或依赖组件缺失",
            "error": raw,
            "suggestions": [
                "检查环境变量 V2B_PROMPTHMR_IMAGE_ROOT / V2B_PROMPTHMR_IMAGE_PYTHON 是否指向有效的 PromptHMR 目录与 Conda 环境。",
                "确认当前 Python 环境已安装 pycolmap==4.2.1、opencv-python、numpy 与 scipy。",
            ],
            "raw_detail": raw,
        }

    if "blender" in low:
        return {
            "error_code": "BLENDER_MISSING_OR_FAILED",
            "error_title": "Blender 未找到或导出回读失败",
            "error": raw,
            "suggestions": [
                "确认本机已安装 Blender 4.5+，或设置环境变量 V2B_BLENDER_EXECUTABLE 指向 blender.exe。",
                "若使用了自定义角色映射，请返回步骤 1 点击「重新映射预览」确认无骨架报错。",
            ],
            "raw_detail": raw,
        }

    if "armature" in low or "unsupported character model format" in low or "mapping profile" in low or "映射" in raw:
        return {
            "error_code": "INVALID_MODEL_OR_PROFILE",
            "error_title": "角色模型或骨骼映射配置异常",
            "error": raw,
            "suggestions": [
                "确认导入的 .blend / .fbx 模型包含有效的骨骼对象（Armature）。",
                "返回步骤 1 重新解析模型骨架或切换回默认内置 Rigify 白模。",
            ],
            "raw_detail": raw,
        }

    if "关键帧间隔" in raw or "布尔参数" in raw or "keyframe_step" in low:
        return {
            "error_code": "INVALID_PARAMS",
            "error_title": "参数填写有误",
            "error": raw,
            "suggestions": ["请将关键帧间隔设置为 1 到 60 之间的整数。"],
            "raw_detail": raw,
        }

    return {
        "error_code": "UNKNOWN_PIPELINE_ERROR",
        "error_title": "处理过程发生错误",
        "error": raw,
        "suggestions": [
            "请展开下方技术详情排查原因，或先使用内置 GoodMornin1 样片验证当前环境是否正常。",
        ],
        "raw_detail": raw,
    }
