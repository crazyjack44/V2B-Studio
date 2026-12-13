"""Multi-shot video slicing, filmstrip thumbnail generation, and shot-plan validation (V2B Studio 2.0)."""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from .actor_picker import normalize_selected_actors
from .background_camera import normalize_camera_mode
from .pose_engines import normalize_pose_engine
from .video_validator import MIN_VIDEO_FRAMES

MIN_SHOT_FRAMES = MIN_VIDEO_FRAMES
MAX_SHOTS_PER_SEQUENCE = 32


@dataclass
class ShotSpec:
    shot_id: str
    name: str
    start_frame: int
    end_frame: int
    enabled: bool = True
    camera_mode: str | None = None
    auto_gravity_align: bool | None = None
    person_prompts: tuple[str, ...] | None = None
    selected_actors: list[dict[str, Any]] | None = None
    pose_engine: str | None = None

    @property
    def frame_count(self) -> int:
        return self.end_frame - self.start_frame + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_actors": normalize_selected_actors(self.selected_actors),
            "shot_id": self.shot_id,
            "name": self.name,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "frame_count": self.frame_count,
            "enabled": self.enabled,
            "camera_mode": self.camera_mode,
            "pose_engine": self.pose_engine,
            "auto_gravity_align": self.auto_gravity_align,
            "person_prompts": list(self.person_prompts) if self.person_prompts is not None else None,
        }


def _parse_optional_prompts(raw: Any) -> tuple[str, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        lines = [line.strip() for line in raw.splitlines()]
        while lines and not lines[-1]:
            lines.pop()
        return tuple(lines) if any(lines) else None
    if isinstance(raw, (list, tuple)):
        lines = [str(item).strip() for item in raw]
        while lines and not lines[-1]:
            lines.pop()
        if len(lines) > 8 or any(len(line) > 160 for line in lines):
            raise ValueError("单镜头人物提示词最多 8 行，每行最多 160 个字符。")
        return tuple(lines) if any(lines) else None
    raise ValueError("单镜头人物提示词格式无效。")


def parse_shot_plan(
    raw_shots: Any,
    total_frames: int,
    *,
    min_frames: int = MIN_SHOT_FRAMES,
) -> list[ShotSpec]:
    """Validate and normalize an ordered list of user-edited shot slices into enabled ShotSpecs."""
    if not isinstance(raw_shots, list) or not raw_shots:
        raise ValueError("镜头切片列表不能为空，至少需要 1 个有效镜头。")
    if len(raw_shots) > MAX_SHOTS_PER_SEQUENCE:
        raise ValueError(f"单次最多支持拼接 {MAX_SHOTS_PER_SEQUENCE} 个镜头。")
    if total_frames <= 0:
        raise ValueError("源视频帧数无效。")

    result: list[ShotSpec] = []
    used_ids: set[str] = set()

    for idx, item in enumerate(raw_shots):
        if not isinstance(item, dict):
            raise ValueError(f"第 {idx + 1} 个切片参数格式无效。")
        enabled = bool(item.get("enabled", True))
        if not enabled:
            continue

        raw_name = str(item.get("name") or f"镜头 {len(result) + 1}").strip()
        name = raw_name[:48] or f"镜头 {len(result) + 1}"

        try:
            start_f = int(item["start_frame"])
            end_f = int(item["end_frame"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"切片「{name}」缺少合法的起止帧号。") from exc

        if start_f < 0 or end_f >= total_frames or start_f > end_f:
            raise ValueError(
                f"切片「{name}」帧范围 [{start_f}, {end_f}] 超出源视频范围 [0, {total_frames - 1}]。"
            )
        length = end_f - start_f + 1
        if length < min_frames:
            raise ValueError(
                f"切片「{name}」仅包含 {length} 帧（要求至少 {min_frames} 帧），请合并相邻片段或拉长范围后再生成。"
            )

        raw_cam = item.get("camera_mode")
        cam_override = (
            normalize_camera_mode(raw_cam)
            if (raw_cam is not None and str(raw_cam).strip() not in ("", "inherit"))
            else None
        )

        raw_grav = item.get("auto_gravity_align")
        if raw_grav is None or str(raw_grav).strip().lower() in ("", "inherit"):
            grav_override: bool | None = None
        elif isinstance(raw_grav, bool):
            grav_override = raw_grav
        elif str(raw_grav).strip().lower() in ("1", "true", "yes", "on"):
            grav_override = True
        elif str(raw_grav).strip().lower() in ("0", "false", "no", "off"):
            grav_override = False
        else:
            raise ValueError(f"切片「{name}」的重力对齐覆写参数无效。")

        prompts_override = _parse_optional_prompts(item.get("person_prompts"))

        raw_id = str(item.get("shot_id") or f"shot_{len(result) + 1:02d}").strip()
        clean_id = re.sub(r"[^A-Za-z0-9_\-]", "_", raw_id)[:32] or f"shot_{len(result) + 1:02d}"
        if clean_id in used_ids:
            clean_id = f"{clean_id}_{len(result) + 1:02d}"
        used_ids.add(clean_id)

        result.append(
            ShotSpec(
                shot_id=clean_id,
                name=name,
                start_frame=start_f,
                end_frame=end_f,
                enabled=True,
                camera_mode=cam_override,
                pose_engine=normalize_pose_engine(item.get("pose_engine"), allow_inherit=True),
                auto_gravity_align=grav_override,
                person_prompts=prompts_override,
                selected_actors=normalize_selected_actors(item.get("selected_actors")),
            )
        )

    if not result:
        raise ValueError("所有镜头切片均已被删除/禁用，请至少保留 1 个有效镜头。")
    return result


def build_default_shots_from_cuts(
    total_frames: int,
    shot_cuts: list[dict[str, Any]] | None = None,
    *,
    min_frames: int = MIN_SHOT_FRAMES,
) -> list[dict[str, Any]]:
    """Build initial contiguous shot segments from auto-detected cut frame indices."""
    if total_frames <= 0:
        return []
    cut_frames = sorted(
        {
            int(c["frame"])
            for c in (shot_cuts or [])
            if isinstance(c, dict) and "frame" in c and min_frames <= int(c["frame"]) <= total_frames - min_frames
        }
    )
    # Filter cuts that would create segments shorter than min_frames
    accepted_cuts: list[int] = []
    last = 0
    for cf in cut_frames:
        if cf - last >= min_frames and total_frames - cf >= min_frames:
            accepted_cuts.append(cf)
            last = cf

    boundaries = [0, *accepted_cuts, total_frames]
    shots: list[dict[str, Any]] = []
    for idx in range(len(boundaries) - 1):
        sf = boundaries[idx]
        ef = boundaries[idx + 1] - 1
        shots.append({
            "shot_id": f"shot_{idx + 1:02d}",
            "name": f"镜头 {idx + 1}",
            "start_frame": sf,
            "end_frame": ef,
            "frame_count": ef - sf + 1,
            "enabled": True,
            "camera_mode": None,
            "pose_engine": None,
            "auto_gravity_align": None,
            "person_prompts": None,
        })
    return shots


def _count_decoded_frames(video_path: Path) -> int:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0
    count = 0
    try:
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            count += 1
    finally:
        cap.release()
    return count


def slice_video_clip(
    source_video: Path,
    start_frame: int,
    end_frame: int,
    dest_path: Path,
    *,
    prefer_ffmpeg: bool = True,
) -> dict[str, Any]:
    """Extract frame-accurate sub-clip `[start_frame, end_frame]` (inclusive) into `dest_path`."""
    import cv2

    if not source_video.is_file():
        raise FileNotFoundError(f"源视频文件不存在: {source_video}")
    if start_frame < 0 or end_frame < start_frame:
        raise ValueError(f"无效的切片帧范围: [{start_frame}, {end_frame}]")

    cap = cv2.VideoCapture(str(source_video))
    try:
        if not cap.isOpened():
            raise ValueError(f"无法打开源视频: {source_video}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        if not math.isfinite(fps) or fps <= 0:
            fps = 24.0
    finally:
        cap.release()

    expected_count = end_frame - start_frame + 1
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Try FFmpeg frame-exact H.264 slice first (fast, universally playable in Blender & browsers)
    ffmpeg_exe = shutil.which("ffmpeg") if prefer_ffmpeg else None
    if ffmpeg_exe:
        vf = f"select='between(n,{start_frame},{end_frame})',setpts=PTS-STARTPTS"
        cmd = [
            ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(source_video),
            "-vf", vf,
            "-fps_mode", "passthrough",
            "-r", f"{fps:.6f}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
            str(dest_path),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
            if proc.returncode == 0 and dest_path.is_file() and dest_path.stat().st_size > 0:
                actual = _count_decoded_frames(dest_path)
                if actual == expected_count:
                    return {
                        "path": str(dest_path),
                        "frame_count": actual,
                        "width": width,
                        "height": height,
                        "fps": fps,
                        "encoder": "ffmpeg_h264",
                    }
        except (OSError, subprocess.TimeoutExpired):
            pass

    # 2. Exact sequential OpenCV fallback (100% frame-accurate, zero external binary dependency)
    cap = cv2.VideoCapture(str(source_video))
    writer = None
    written = 0
    try:
        if not cap.isOpened():
            raise ValueError(f"无法打开源视频进行切片: {source_video}")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(dest_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"无法创建切片输出视频: {dest_path}")

        idx = 0
        while idx <= end_frame:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx >= start_frame:
                writer.write(frame)
                written += 1
            idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if written != expected_count:
        raise ValueError(
            f"切片帧数不完整：期望 {expected_count} 帧 ([{start_frame}, {end_frame}])，实际仅读取到 {written} 帧。"
        )
    return {
        "path": str(dest_path),
        "frame_count": written,
        "width": width,
        "height": height,
        "fps": fps,
        "encoder": "opencv_mp4v",
    }


def _frame_hist_and_gray(frame_bgr: Any) -> tuple[Any, Any]:
    import cv2
    import numpy as np

    small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return hist, gray


def _is_boundary_cut_spike(h_val: float, l_val: float, med_h: float, med_l: float) -> bool:
    """Detect a hard shot-cut discontinuity near a clip edge relative to the clip's interior motion."""
    strong_color_luma = (
        h_val >= 0.25
        and l_val >= 0.11
        and h_val >= med_h * 3.0 + 0.12
        and l_val >= med_l * 3.5 + 0.08
    )
    strong_structural = (
        l_val >= 0.22
        and h_val >= 0.16
        and l_val >= med_l * 4.0 + 0.12
    )
    return strong_color_luma or strong_structural


def detect_clip_boundary_bleed(
    clip_path: Path,
    *,
    max_edge_trim: int = 3,
    min_frames: int = MIN_SHOT_FRAMES,
) -> dict[str, Any]:
    """Detect 1..max_edge_trim leaked frames from an adjacent shot at the head or tail of a sliced clip."""
    import cv2
    import numpy as np

    if not clip_path.is_file() or max_edge_trim <= 0:
        return {"head_trim": 0, "tail_trim": 0, "frame_count": 0, "head_spike": None, "tail_spike": None}

    interior_win = 10
    edge_win = max_edge_trim + interior_win + 1
    head_feats: list[tuple[Any, Any]] = []
    tail_feats: deque[tuple[Any, Any]] = deque(maxlen=edge_win)

    cap = cv2.VideoCapture(str(clip_path))
    total = 0
    try:
        if not cap.isOpened():
            return {"head_trim": 0, "tail_trim": 0, "frame_count": 0, "head_spike": None, "tail_spike": None}
        reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        skip_end = max(edge_win, reported - edge_win - 8) if reported > edge_win * 2 + 12 else -1

        while True:
            if skip_end > 0 and edge_win <= total < skip_end:
                if not cap.grab():
                    break
                total += 1
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            feat = _frame_hist_and_gray(frame)
            if total < edge_win:
                head_feats.append(feat)
            tail_feats.append(feat)
            total += 1
    finally:
        cap.release()

    if total < min_frames + 1 or len(head_feats) < max_edge_trim + 4:
        return {"head_trim": 0, "tail_trim": 0, "frame_count": total, "head_spike": None, "tail_spike": None}

    def _pair_diffs(feats: list[tuple[Any, Any]]) -> tuple[list[float], list[float]]:
        hs: list[float] = []
        ls: list[float] = []
        for idx in range(len(feats) - 1):
            h0, g0 = feats[idx]
            h1, g1 = feats[idx + 1]
            hs.append(float(cv2.compareHist(h0, h1, cv2.HISTCMP_BHATTACHARYYA)))
            ls.append(float(np.mean(np.abs(g1 - g0))))
        return hs, ls

    # 1. Head bleed: check transitions 0->1 .. (max_edge_trim-1)->max_edge_trim vs interior transitions
    head_h, head_l = _pair_diffs(head_feats)
    head_int_h = sorted(head_h[max_edge_trim:])
    head_int_l = sorted(head_l[max_edge_trim:])
    med_hh = head_int_h[len(head_int_h) // 2] if head_int_h else 0.0
    med_hl = head_int_l[len(head_int_l) // 2] if head_int_l else 0.0

    head_trim = 0
    head_spike: dict[str, Any] | None = None
    for k in range(1, min(max_edge_trim, len(head_h)) + 1):
        hv = head_h[k - 1]
        lv = head_l[k - 1]
        if _is_boundary_cut_spike(hv, lv, med_hh, med_hl):
            head_trim = k
            head_spike = {
                "local_cut_frame": k,
                "hist_diff": round(hv, 3),
                "luma_diff": round(lv, 3),
                "interior_med_hist": round(med_hh, 3),
                "interior_med_luma": round(med_hl, 3),
            }

    # 2. Tail bleed: check last max_edge_trim transitions vs interior tail transitions
    tail_list = list(tail_feats)
    tail_trim = 0
    tail_spike: dict[str, Any] | None = None
    if len(tail_list) >= max_edge_trim + 4:
        tail_h, tail_l = _pair_diffs(tail_list)
        t_len = len(tail_h)
        tail_int_h = sorted(tail_h[: max(1, t_len - max_edge_trim)])
        tail_int_l = sorted(tail_l[: max(1, t_len - max_edge_trim)])
        med_th = tail_int_h[len(tail_int_h) // 2] if tail_int_h else 0.0
        med_tl = tail_int_l[len(tail_int_l) // 2] if tail_int_l else 0.0

        for j in range(1, min(max_edge_trim, t_len) + 1):
            t_idx = t_len - j
            hv = tail_h[t_idx]
            lv = tail_l[t_idx]
            if _is_boundary_cut_spike(hv, lv, med_th, med_tl):
                tail_trim = j
                tail_spike = {
                    "frames_from_end": j,
                    "hist_diff": round(hv, 3),
                    "luma_diff": round(lv, 3),
                    "interior_med_hist": round(med_th, 3),
                    "interior_med_luma": round(med_tl, 3),
                }

    # Never shrink below min_frames
    if total - head_trim - tail_trim < min_frames:
        max_allow = max(0, total - min_frames)
        if head_trim > max_allow:
            head_trim = 0
            head_spike = None
        if head_trim + tail_trim > max_allow:
            tail_trim = 0
            tail_spike = None

    return {
        "head_trim": head_trim,
        "tail_trim": tail_trim,
        "frame_count": total,
        "head_spike": head_spike,
        "tail_spike": tail_spike,
    }


def slice_video_clip_clean(
    source_video: Path,
    start_frame: int,
    end_frame: int,
    dest_path: Path,
    *,
    prefer_ffmpeg: bool = True,
    auto_trim_bleed: bool = True,
    max_edge_trim: int = 3,
    min_frames: int = MIN_SHOT_FRAMES,
) -> dict[str, Any]:
    """Slice `[start_frame, end_frame]` and automatically trim 1..3 leaked cut frames from head/tail if detected."""
    info = slice_video_clip(
        source_video,
        start_frame,
        end_frame,
        dest_path,
        prefer_ffmpeg=prefer_ffmpeg,
    )
    refined_start = int(start_frame)
    refined_end = int(end_frame)
    trim_report: dict[str, Any] | None = None

    if auto_trim_bleed and (refined_end - refined_start + 1) > min_frames:
        bleed = detect_clip_boundary_bleed(
            dest_path,
            max_edge_trim=max_edge_trim,
            min_frames=min_frames,
        )
        head_trim = int(bleed.get("head_trim") or 0)
        tail_trim = int(bleed.get("tail_trim") or 0)
        if head_trim > 0 or tail_trim > 0:
            refined_start = start_frame + head_trim
            refined_end = end_frame - tail_trim
            info = slice_video_clip(
                source_video,
                refined_start,
                refined_end,
                dest_path,
                prefer_ffmpeg=prefer_ffmpeg,
            )
            trim_report = {
                "head_trimmed": head_trim,
                "tail_trimmed": tail_trim,
                "original_range": [int(start_frame), int(end_frame)],
                "refined_range": [refined_start, refined_end],
                "head_spike": bleed.get("head_spike"),
                "tail_spike": bleed.get("tail_spike"),
            }

    return {
        **info,
        "start_frame": refined_start,
        "end_frame": refined_end,
        "boundary_trim": trim_report,
    }


def extract_filmstrip_thumbnails(
    video_path: Path,
    *,
    max_thumbs: int = 24,
    thumb_height: int = 72,
    jpeg_quality: int = 72,
) -> list[dict[str, Any]]:
    """Extract evenly spaced base64 JPEG thumbnails for Pr-style timeline filmstrip rendering."""
    import cv2
    import numpy as np

    if not video_path.is_file():
        return []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    thumbs: list[dict[str, Any]] = []
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        reported_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if width <= 0 or height <= 0:
            return []
        if not math.isfinite(fps) or fps <= 0:
            fps = 24.0

        tw = max(48, min(160, round(width * thumb_height / max(1, height))))
        th = max(32, int(thumb_height))

        if reported_count > 0:
            count = min(reported_count, max(1, int(max_thumbs)))
            target_indices = sorted(set(np.linspace(0, reported_count - 1, count).round().astype(int).tolist()))
        else:
            target_indices = list(range(0, max_thumbs * 10, 10))
        target_set = set(target_indices)
        max_target = max(target_indices) if target_indices else 0

        idx = 0
        while idx <= max_target:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx in target_set:
                resized = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
                ok_enc, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
                if ok_enc:
                    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                    thumbs.append({
                        "frame": idx,
                        "time_sec": round(idx / fps, 3),
                        "data_url": f"data:image/jpeg;base64,{b64}",
                    })
            idx += 1
    finally:
        cap.release()
    return thumbs
