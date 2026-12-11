"""Recover a continuous shot's camera poses from masked background features."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
from typing import Callable

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from ..core.base_stage import JobCancelledError


OPTICAL_TO_Z_UP = np.array(((1, 0, 0), (0, 0, 1), (0, -1, 0)))
OPTICAL_TO_BLENDER_CAMERA = np.diag((1, -1, -1))
VALID_CAMERA_MODES = ("auto", "static", "tripod_pan", "moving")
BODY_EDGES = (
    (1, 8, .16), (2, 5, .11), (5, 6, .12), (6, 7, .09),
    (2, 3, .12), (3, 4, .09), (12, 13, .17), (13, 14, .13),
    (9, 10, .15), (10, 11, .12), (14, 19, .08), (11, 22, .08),
)


def normalize_camera_mode(raw: object, default: str = "auto") -> str:
    """Normalize camera motion mode into one of: auto | static | tripod_pan | moving."""
    if raw is None or str(raw).strip() == "":
        return default
    val = str(raw).strip().lower()
    aliases = {
        "fixed": "static",
        "tripod": "static",
        "locked": "static",
        "pan": "tripod_pan",
        "tripod_rotation": "tripod_pan",
        "pure_rotation": "tripod_pan",
        "sfm": "moving",
        "colmap": "moving",
    }
    val = aliases.get(val, val)
    if val not in VALID_CAMERA_MODES:
        raise ValueError(
            "机位模式无效，仅支持 auto（自动检测）、static（固定机位）、tripod_pan（三脚架摇镜）或 moving（运动机位）。"
        )
    return val


@dataclass
class CameraSolution:
    optical_to_world: np.ndarray
    centers: np.ndarray
    quality: dict


@dataclass
class Reconstruction:
    frames: np.ndarray
    rotations: Rotation
    centers: np.ndarray
    observations: int
    mean_error_px: float


def background_mask(shape, boxes, joints, calibration, pixel_scale):
    mask = np.full(shape, 255, np.uint8)
    for box, body in zip(boxes, joints):
        height = (box[3] - box[1]) * pixel_scale[1]
        if np.any(body[:, 2] <= 0):
            x1, y1, x2, y2 = (box * np.tile(pixel_scale, 2)).round().astype(int)
            cv2.rectangle(mask, (x1, y1), (x2, y2), 0, -1)
            continue
        xy = body[:, :2] / body[:, 2:]
        xy = xy @ calibration[:2, :2].T + calibration[:2, 2]
        xy = (xy * pixel_scale).round().astype(np.int32)
        cv2.fillConvexPoly(mask, cv2.convexHull(xy[[1, 2, 5, 8, 9, 12]]), 0)
        for start, end, width in BODY_EDGES:
            cv2.line(mask, xy[start], xy[end], 0, max(3, round(height * width)))
        head = xy[[0, 15, 16, 17, 18]].mean(axis=0).astype(int)
        cv2.circle(mask, head, max(8, round(height * .089)), 0, -1)
    return cv2.erode(mask, np.ones((11, 11), np.uint8))


def choose_colmap_params(frame_count: int) -> dict[str, int]:
    """Choose adaptive PyCOLMAP sampling and threading settings based on clip length."""
    cpus = os.cpu_count() or 8
    threads = min(12, max(6, cpus - 2))
    if frame_count <= 160:
        stride, max_width, max_features, overlap = 2, 720, 2400, 8
    elif frame_count <= 300:
        stride, max_width, max_features, overlap = 3, 640, 2000, 7
    else:
        stride, max_width, max_features, overlap = 4, 640, 1800, 7
    return {
        "stride": stride,
        "max_width": max_width,
        "max_features": max_features,
        "overlap": overlap,
        "threads": threads,
        "max_allowed_gap": max(8, stride * 2 + 2),
    }


def extract_reconstructions(
    video,
    boxes,
    joints,
    calibrations,
    workdir,
    *,
    progress_callback: Callable[[int, str], None] | None = None,
):
    try:
        import pycolmap as colmap
    except ImportError as exc:
        raise RuntimeError("Camera recovery requires pycolmap 4.2.1. Run: python -m pip install pycolmap==4.2.1") from exc

    def emit(pct: int, msg: str) -> None:
        if progress_callback:
            progress_callback(pct, msg)

    images = workdir / "frames"
    masks = workdir / "masks"
    maps = workdir / "maps"
    for directory in (images, masks, maps):
        directory.mkdir(exist_ok=True)

    params = choose_colmap_params(len(boxes))
    stride = params["stride"]
    max_width = params["max_width"]
    max_features = params["max_features"]
    overlap = params["overlap"]
    threads = params["threads"]

    capture = cv2.VideoCapture(str(video))
    indices = set(range(0, len(boxes), stride)) | {len(boxes) - 1}
    emit(5, f"正在抽取背景帧与人体遮罩（采样 {len(indices)}/{len(boxes)} 帧，步长 {stride}）…")
    names = []
    pixel_scale = np.array([1.0, 1.0])
    try:
        for index in range(len(boxes)):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Video ended before camera recovery frame {index}: {video}")
            if index not in indices:
                continue
            height, width = frame.shape[:2]
            target_w = min(width, max_width)
            size = (target_w, round(height * target_w / width))
            pixel_scale = np.array(size) / (width, height)
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
            mask = background_mask(gray.shape, boxes[index], joints[index], calibrations[index], pixel_scale)
            name = f"{index:08}.png"
            if not cv2.imwrite(str(images / name), gray) or not cv2.imwrite(str(masks / f"{name}.png"), mask):
                raise OSError(f"Could not write camera recovery inputs for frame {index}")
            names.append(name)
    finally:
        capture.release()

    colmap.logging.minloglevel = 2
    database_path = workdir / "features.db"
    calibration = np.asarray(calibrations)
    # A separate database camera preserves an explicitly supplied varying K.
    varying = np.ptp(calibration, axis=0).max() > 0.05

    def camera_params(k):
        return np.array((k[0, 0], k[1, 1], k[0, 2], k[1, 2])) * np.tile(pixel_scale, 2)

    reader = colmap.ImageReaderOptions(
        camera_model="PINHOLE", mask_path=masks,
        camera_params=",".join(map(str, camera_params(calibration[0]))),
    )
    extractor = colmap.FeatureExtractionOptions(num_threads=threads)
    extractor.sift.max_num_features = max_features
    emit(22, f"PyCOLMAP 提取背景 SIFT 特征（{len(names)} 帧，{threads} 线程）…")
    colmap.extract_features(
        database_path, images, names,
        colmap.CameraMode.PER_IMAGE if varying else colmap.CameraMode.SINGLE,
        reader, extractor, colmap.Device.cpu,
    )
    if varying:
        with colmap.Database.open(database_path) as database:
            for image in database.read_all_images():
                camera = database.read_camera(image.camera_id)
                camera.params = camera_params(calibration[int(Path(image.name).stem)])
                database.update_camera(camera)

    emit(46, f"PyCOLMAP 序列特征匹配（{len(names)} 帧，overlap={overlap}）…")
    matching = colmap.FeatureMatchingOptions(num_threads=threads, use_gpu=False, guided_matching=True)
    colmap.match_sequential(
        database_path, matching, colmap.SequentialPairingOptions(overlap=overlap), device=colmap.Device.cpu,
    )
    emit(68, f"PyCOLMAP 增量式 SfM 与光束法平差求解运镜（{len(names)} 帧）…")
    options = colmap.IncrementalPipelineOptions(
        num_threads=threads, random_seed=44, extract_colors=False, min_model_size=8,
        max_num_models=4, ba_refine_focal_length=False, ba_refine_extra_params=False,
        ba_global_frames_ratio=1.8, ba_global_points_ratio=1.8,
        ba_global_max_num_iterations=30, ba_global_max_refinements=2,
        ba_local_max_num_iterations=18, ba_local_max_refinements=1,
    )
    options.mapper.ba_global_ignore_redundant_points3D = True
    options.mapper.init_min_tri_angle = 2.0
    options.mapper.init_min_num_inliers = 65
    options.mapper.abs_pose_refine_focal_length = False
    options.mapper.abs_pose_min_num_inliers = 20
    options.mapper.abs_pose_min_inlier_ratio = 0.12
    options.mapper.abs_pose_max_error = 5.0
    options.mapper.filter_min_tri_angle = 0.3
    options.triangulation.min_angle = 0.3

    models = colmap.incremental_mapping(database_path, images, maps, options)
    reconstructions = []
    for model in models.values():
        registered = sorted((int(Path(im.name).stem), im.image_id) for im in model.images.values() if im.has_pose)
        if not registered:
            continue
        indices_reg, image_ids = zip(*registered)
        transforms = np.stack([model.images[i].cam_from_world().inverse().matrix() for i in image_ids])
        reconstructions.append(Reconstruction(
            np.asarray(indices_reg), Rotation.from_matrix(transforms[:, :, :3]), transforms[:, :, 3],
            model.compute_num_observations(), model.compute_mean_reprojection_error() / min(pixel_scale),
        ))
    emit(96, "PyCOLMAP 运镜重建完成，正在对齐真实尺度与世界水平…")
    return reconstructions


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


def _extract_reconstructions_subprocess(
    video: Path,
    boxes,
    joints,
    calibrations,
    workdir: Path,
    *,
    progress_callback: Callable[[int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> list[Reconstruction]:
    """Run PyCOLMAP in a cancellable isolated child process so the web server stays responsive."""
    input_npz = workdir / "colmap_input.npz"
    output_npz = workdir / "colmap_output.npz"
    np.savez(
        input_npz,
        video=np.asarray(str(Path(video).resolve())),
        boxes=np.asarray(boxes, dtype=np.float32),
        joints=np.asarray(joints, dtype=np.float32),
        calibrations=np.asarray(calibrations, dtype=np.float32),
    )

    src_root = str(Path(__file__).resolve().parents[2])
    env = {
        **os.environ,
        "PYTHONPATH": src_root + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUNBUFFERED": "1",
    }
    cmd = [sys.executable, "-u", "-m", "v2b.modules.background_camera", str(input_npz), str(output_npz), str(workdir)]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=env,
    )

    output_lines: list[str] = []

    def _reader() -> None:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("[COLMAP_PROGRESS] "):
                payload = line[len("[COLMAP_PROGRESS] "):]
                pct_str, _, msg = payload.partition("|")
                if progress_callback:
                    try:
                        progress_callback(int(pct_str), msg)
                    except ValueError:
                        pass
            else:
                output_lines.append(line)
                if len(output_lines) > 80:
                    output_lines.pop(0)

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()

    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                _terminate_process_tree(proc)
                reader_thread.join(timeout=2)
                raise JobCancelledError("任务已被用户取消（PyCOLMAP 背景运镜求解已中止）。")
            time.sleep(0.15)
        reader_thread.join(timeout=5)
    finally:
        if proc.poll() is None:
            _terminate_process_tree(proc)

    if proc.returncode != 0 or not output_npz.is_file():
        err_file = workdir / "colmap_error.json"
        if err_file.is_file():
            err_info = json.loads(err_file.read_text(encoding="utf-8"))
            err_type = err_info.get("type", "RuntimeError")
            err_msg = err_info.get("message", "PyCOLMAP subprocess failed")
            if err_type == "ValueError":
                raise ValueError(err_msg)
            raise RuntimeError(err_msg)
        tail = "\n".join(output_lines[-6:])
        raise RuntimeError(f"PyCOLMAP background camera solver failed (exit {proc.returncode}): {tail}")

    reconstructions: list[Reconstruction] = []
    with np.load(output_npz, allow_pickle=False) as data:
        count = int(data["count"])
        for i in range(count):
            reconstructions.append(Reconstruction(
                frames=data[f"frames_{i}"],
                rotations=Rotation.from_quat(data[f"quats_{i}"]),
                centers=data[f"centers_{i}"],
                observations=int(data[f"observations_{i}"]),
                mean_error_px=float(data[f"mean_error_px_{i}"]),
            ))
    return reconstructions


def merge_reconstructions(models, frame_count, *, max_allowed_gap: int = 8):
    if not models:
        raise ValueError("Could not recover camera motion from the visible background")
    models = sorted(models, key=lambda m: (m.frames[0], -len(m.frames)))
    base = models[0]
    frames, centers, rotations = base.frames, base.centers, base.rotations
    reports = [{
        "registered_frames": len(base.frames), "mean_reprojection_error_px": base.mean_error_px,
        "background_observations": base.observations,
    }]

    for model in models[1:]:
        if np.all(np.isin(model.frames, frames)):
            continue
        shared, a, b = np.intersect1d(frames, model.frames, return_indices=True)
        if len(shared) < 5:
            continue
        orientation_offsets = rotations[a] * model.rotations[b].inv()
        basis = orientation_offsets.mean()
        angular_error = (basis.inv() * orientation_offsets).magnitude()
        agreeing = angular_error <= max(np.deg2rad(2.0), 2 * np.median(angular_error))
        basis = orientation_offsets[agreeing].mean()
        angular_error = (basis.inv() * orientation_offsets).magnitude()
        reference = centers[a]
        moving = basis.apply(model.centers[b])
        ref_delta = reference - reference.mean(axis=0)
        moving_delta = moving - moving.mean(axis=0)
        span = np.linalg.norm(np.ptp(reference, axis=0))
        if span < 1e-6 or np.sum(moving_delta ** 2) < 1e-12:
            continue
        scale = np.sum(ref_delta * moving_delta) / np.sum(moving_delta ** 2)
        if scale <= 0:
            continue
        offset = reference.mean(axis=0) - scale * moving.mean(axis=0)
        fit = least_squares(
            lambda p: (p[0] * moving + p[1:] - reference).ravel(), [scale, *offset],
            bounds=([0.0, -np.inf, -np.inf, -np.inf], np.inf), loss="soft_l1", f_scale=span * 0.025,
        )
        scale, offset = fit.x[0], fit.x[1:]
        center_error = np.linalg.norm(scale * moving + offset - reference, axis=1)
        angular_median = float(np.rad2deg(np.median(angular_error)))
        position_ratio = float(np.median(center_error) / span)
        if angular_median > 3.0 or position_ratio > 0.15:
            continue

        combined_frames = np.union1d(frames, model.frames)
        center_map = dict(zip(frames, centers))
        rotation_map = dict(zip(frames, rotations.as_quat()))
        aligned_centers = scale * basis.apply(model.centers) + offset
        aligned_rotations = basis * model.rotations
        for frame, center, rotation in zip(model.frames, aligned_centers, aligned_rotations):
            if frame in center_map:
                fraction = (frame - shared[0]) / (shared[-1] - shared[0])
                weight = fraction ** 2 * (3 - 2 * fraction)
                center = (1 - weight) * center_map[frame] + weight * center
                existing = Rotation.from_quat(rotation_map[frame])
                rotation = existing * Rotation.from_rotvec((existing.inv() * rotation).as_rotvec() * weight)
            center_map[frame] = center
            rotation_map[frame] = rotation.as_quat()
        frames = combined_frames
        centers = np.stack([center_map[i] for i in frames])
        rotations = Rotation.from_quat(np.stack([rotation_map[i] for i in frames]))
        reports.append({
            "registered_frames": len(model.frames), "mean_reprojection_error_px": model.mean_error_px,
            "background_observations": model.observations,
            "overlap_frames": len(shared), "overlap_median_rotation_error_deg": angular_median,
            "overlap_median_translation_error_ratio": position_ratio,
        })

    max_step = int(np.max(np.diff(frames)))
    if frames[0] != 0 or frames[-1] != frame_count - 1 or max_step > max_allowed_gap:
        raise ValueError(
            f"Background reconstruction could not connect the full shot: recovered frames {frames[0]}–{frames[-1]} "
            f"of 0–{frame_count - 1}, largest gap {max_step} frames. Split cuts into separate clips."
        )
    timeline = np.arange(frame_count)
    orientation = OPTICAL_TO_Z_UP @ rotations[0].as_matrix().T
    centers = PchipInterpolator(frames, (centers - centers[0]) @ orientation.T, axis=0)(timeline)
    optical_to_world = orientation @ Slerp(frames, rotations)(timeline).as_matrix()
    return optical_to_world, centers, frames, max_step, reports


def estimate_motion_scale(centers, feet, fps, *, residual_limit: float = 0.10, min_candidates: int = 8):
    span = max(2, round(fps / 6))
    if len(centers) <= span:
        raise ValueError("The shot is too short to estimate camera translation scale")
    foot_delta = feet[span:] - feet[:-span]
    camera_delta = centers[span:] - centers[:-span]
    motion_sq = np.sum(camera_delta ** 2, axis=1)
    motion_floor = max(float(np.percentile(motion_sq, 25)), 1e-10)
    moving = motion_sq > motion_floor
    camera_delta = camera_delta[moving]
    foot_delta = foot_delta[moving]
    candidates = -np.einsum("fki,fi->fk", foot_delta, camera_delta) / motion_sq[moving, None]
    residual = np.linalg.norm(foot_delta + candidates[..., None] * camera_delta[:, None, :], axis=-1)
    plausible = candidates[(candidates > 0) & (residual < residual_limit)]
    if len(plausible) < min_candidates:
        raise ValueError("Could not estimate camera translation scale from the available foot motion")
    return float(np.median(plausible)), len(plausible)


def _estimate_visible_foot_ratio(joints: np.ndarray, calibrations: np.ndarray | None) -> float:
    """Return fraction of BODY_25 foot landmarks that actually project inside the visible video frame."""
    if calibrations is None:
        return 1.0
    k = np.asarray(calibrations, dtype=np.float64)
    if k.ndim != 3 or k.shape[1:] != (3, 3) or len(k) != len(joints):
        return 1.0
    w_est = np.maximum(k[:, 0, 2] * 2.0, 1.0)
    h_est = np.maximum(k[:, 1, 2] * 2.0, 1.0)
    feet_cam = joints[..., [19, 21, 22, 24], :]
    z = feet_cam[..., 2]
    safe_z = np.maximum(z, 1e-4)
    u = k[:, None, None, 0, 0] * (feet_cam[..., 0] / safe_z) + k[:, None, None, 0, 2]
    v = k[:, None, None, 1, 1] * (feet_cam[..., 1] / safe_z) + k[:, None, None, 1, 2]
    inside = (
        (z > 0.2)
        & (u >= -0.05 * w_est[:, None, None])
        & (u <= 1.05 * w_est[:, None, None])
        & (v >= 0.0)
        & (v <= 1.04 * h_est[:, None, None])
    )
    return float(np.mean(inside))


def estimate_motion_scale_with_fallback(
    centers: np.ndarray,
    rotations: np.ndarray,
    joints: np.ndarray,
    feet: np.ndarray,
    fps: float,
    *,
    calibrations: np.ndarray | None = None,
) -> tuple[float, int, str]:
    """Estimate metric scale from visible foot contact, falling back cleanly for half-body off-screen-foot clips."""
    vis_foot_ratio = _estimate_visible_foot_ratio(joints, calibrations)
    feet_visible = vis_foot_ratio >= 0.15

    if feet_visible:
        # Tier 1: Strict stationary-foot contact (gold standard for full-body shots)
        try:
            scale, support = estimate_motion_scale(centers, feet, fps, residual_limit=0.10, min_candidates=8)
            return scale, support, "estimated_foot_contact"
        except ValueError as strict_exc:
            if "too short" in str(strict_exc):
                raise

        # Tier 2: Relaxed foot contact (handles running/brisk motion or mildly off-screen feet)
        try:
            scale, support = estimate_motion_scale(centers, feet, fps, residual_limit=0.28, min_candidates=6)
            return scale, support, "fallback_relaxed_foot_contact"
        except ValueError:
            pass

    path_len = float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum())
    duration = max(len(centers) / max(float(fps), 1.0), 0.1)

    # Tier 3: Upper-body / torso parallax (handles half-body shots where feet are out of frame)
    torso = np.einsum("fij,fapj->fapi", rotations, joints[..., [0, 1, 2, 5, 8], :])
    torso = gaussian_filter1d(torso.reshape(len(joints), -1, 3), sigma=1, axis=0, mode="nearest")
    try:
        scale, support = estimate_motion_scale(centers, torso, fps, residual_limit=0.35, min_candidates=6)
        implied_speed = (path_len * scale) / duration
        # When an actor walks alongside a tracking camera on a half-body shot, torso delta ~ 0 can severely
        # underestimate scale; only accept torso parallax when implied camera speed is physically plausible.
        if feet_visible or (0.55 <= implied_speed <= 4.5):
            return scale, support, "fallback_torso_parallax"
    except ValueError:
        pass

    # Tier 4: Nominal walking/tracking camera speed fallback (only if COLMAP path has real translation)
    if path_len > 1e-6:
        nominal_speed_mps = 1.25
        scale = float((nominal_speed_mps * duration) / path_len)
        return scale, 0, "fallback_half_body_nominal_speed" if not feet_visible else "fallback_nominal_camera_speed"

    raise ValueError("Could not estimate camera translation scale from the available foot motion")


def rotation_aligning_up(up_vector: np.ndarray) -> np.ndarray:
    """Return the minimal 3D rotation matrix aligning unit up_vector to world +Z."""
    u = np.asarray(up_vector, dtype=float)
    norm = float(np.linalg.norm(u))
    if norm < 1e-12:
        return np.eye(3)
    u = u / norm
    z_axis = np.array([0.0, 0.0, 1.0])
    cos_angle = float(np.clip(np.dot(u, z_axis), -1.0, 1.0))
    if cos_angle > 1.0 - 1e-12:
        return np.eye(3)
    axis = np.cross(u, z_axis)
    sin_angle = float(np.linalg.norm(axis))
    if sin_angle < 1e-12:
        return np.eye(3)
    return Rotation.from_rotvec((axis / sin_angle) * float(np.arctan2(sin_angle, cos_angle))).as_matrix()


def estimate_world_up(
    rotations: np.ndarray,
    centers: np.ndarray,
    joints: np.ndarray,
    fps: float,
    *,
    max_tilt_deg: float = 45.0,
) -> tuple[np.ndarray, dict]:
    """Estimate true gravity (+Z) in the current world frame from upright body axes and stationary feet."""
    world = np.einsum("fij,fapj->fapi", rotations, joints) + centers[:, None, None, :]
    num_frames, num_actors = world.shape[:2]

    body_ups = []
    stationary_feet = []
    for actor in range(num_actors):
        neck = world[:, actor, 1, :]
        pelvis = world[:, actor, 8, :]
        mid_ankle = 0.5 * (world[:, actor, 11, :] + world[:, actor, 14, :])
        v_body = neck - mid_ankle
        v_spine = neck - pelvis
        body_len = np.linalg.norm(v_body, axis=-1)
        spine_len = np.linalg.norm(v_spine, axis=-1)
        valid = (body_len > 0.65) & (spine_len > 0.25)
        if np.any(valid):
            ub = v_body[valid] / body_len[valid, None]
            us = v_spine[valid] / spine_len[valid, None]
            upright = (np.sum(ub * us, axis=-1) > 0.65) & (ub[:, 2] > 0.5)
            if np.any(upright):
                body_ups.append(ub[upright])
        if num_frames > 1:
            for joint_idx in (19, 21, 22, 24):
                track = world[:, actor, joint_idx, :]
                speed = np.linalg.norm(np.diff(track, axis=0), axis=-1) * fps
                speed = np.concatenate(([speed[0]], speed))
                threshold = max(0.35, float(np.percentile(speed, 25)))
                stationary_feet.append(track[speed <= threshold])

    if not body_ups:
        return np.array([0.0, 0.0, 1.0]), {
            "method": "skipped_insufficient_evidence",
            "applied": False,
            "correction_deg": 0.0,
            "source_up_vector": [0.0, 0.0, 1.0],
            "upright_sample_count": 0,
            "stationary_foot_sample_count": 0,
        }

    body_arr = np.vstack(body_ups)
    if len(body_arr) < 8:
        return np.array([0.0, 0.0, 1.0]), {
            "method": "skipped_insufficient_evidence",
            "applied": False,
            "correction_deg": 0.0,
            "source_up_vector": [0.0, 0.0, 1.0],
            "upright_sample_count": int(len(body_arr)),
            "stationary_foot_sample_count": 0,
        }

    u_init = np.median(body_arr, axis=0)
    u_init = u_init / max(float(np.linalg.norm(u_init)), 1e-12)

    foot_arr = np.vstack(stationary_feet) if stationary_feet else np.empty((0, 3))
    use_foot = False
    p_rel = np.empty((0, 3))
    foot_weight = 0.0
    if len(foot_arr) >= 20:
        p_rel = foot_arr - np.median(foot_arr, axis=0)
        horiz_span = float(np.linalg.norm(
            np.percentile(p_rel[:, :2], 90, axis=0) - np.percentile(p_rel[:, :2], 10, axis=0)
        ))
        if horiz_span > 0.8:
            use_foot = True
            foot_weight = 0.35 * float(np.sqrt(len(body_arr) / len(p_rel)))

    def residuals(xy: np.ndarray) -> np.ndarray:
        u = np.array([xy[0], xy[1], 1.0], dtype=float)
        u /= float(np.linalg.norm(u))
        r_body = ((body_arr - u[None, :]) / 0.12).ravel()
        if use_foot:
            r_foot = ((p_rel @ u) / 0.12) * foot_weight
            return np.concatenate((r_body, r_foot))
        return r_body

    init_xy = np.array([u_init[0] / max(u_init[2], 0.5), u_init[1] / max(u_init[2], 0.5)], dtype=float)
    fit = least_squares(residuals, init_xy, loss="soft_l1", f_scale=1.5)
    u_est = np.array([fit.x[0], fit.x[1], 1.0], dtype=float)
    u_est /= float(np.linalg.norm(u_est))
    tilt_deg = float(np.rad2deg(np.arccos(np.clip(u_est[2], -1.0, 1.0))))
    if tilt_deg > max_tilt_deg:
        return np.array([0.0, 0.0, 1.0]), {
            "method": "skipped_excessive_tilt",
            "applied": False,
            "correction_deg": 0.0,
            "rejected_tilt_deg": tilt_deg,
            "source_up_vector": u_est.tolist(),
            "upright_sample_count": int(len(body_arr)),
            "stationary_foot_sample_count": int(len(foot_arr)),
        }
    return u_est, {
        "method": "body_upright_and_foot_plane" if use_foot else "body_upright_only",
        "applied": True,
        "correction_deg": tilt_deg,
        "source_up_vector": u_est.tolist(),
        "upright_sample_count": int(len(body_arr)),
        "stationary_foot_sample_count": int(len(foot_arr)),
    }


def align_world_up(
    rotations: np.ndarray,
    centers: np.ndarray,
    joints: np.ndarray,
    fps: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Rigidly rotate camera orientations and centers so estimated gravity aligns with world +Z."""
    world_up, report = estimate_world_up(rotations, centers, joints, fps)
    align = rotation_aligning_up(world_up) if report["applied"] else np.eye(3)
    aligned_rotations = align @ rotations
    aligned_centers = centers @ align.T
    cam0_blender = aligned_rotations[0] @ OPTICAL_TO_BLENDER_CAMERA
    fwd0 = cam0_blender @ np.array([0.0, 0.0, -1.0])
    right0 = cam0_blender @ np.array([1.0, 0.0, 0.0])
    up0 = cam0_blender @ np.array([0.0, 1.0, 0.0])
    report["frame0_camera_pitch_deg"] = float(np.rad2deg(np.arcsin(np.clip(fwd0[2], -1.0, 1.0))))
    report["frame0_camera_roll_deg"] = float(np.rad2deg(np.arctan2(-right0[2], up0[2])))
    return aligned_rotations, aligned_centers, report


def _scale_intrinsics(k: np.ndarray, pixel_scale: np.ndarray) -> np.ndarray:
    ks = np.asarray(k, dtype=np.float64).copy()
    ks[0, 0] *= float(pixel_scale[0])
    ks[0, 2] *= float(pixel_scale[0])
    ks[1, 1] *= float(pixel_scale[1])
    ks[1, 2] *= float(pixel_scale[1])
    return ks


def _pixels_to_unit_rays(pts: np.ndarray, k: np.ndarray) -> np.ndarray:
    fx, fy = float(k[0, 0]), float(k[1, 1])
    cx, cy = float(k[0, 2]), float(k[1, 2])
    rays = np.empty((len(pts), 3), dtype=np.float64)
    rays[:, 0] = (pts[:, 0] - cx) / max(fx, 1e-6)
    rays[:, 1] = (pts[:, 1] - cy) / max(fy, 1e-6)
    rays[:, 2] = 1.0
    norms = np.linalg.norm(rays, axis=1, keepdims=True)
    return rays / np.maximum(norms, 1e-12)


def _kabsch_rotation_from_rays(
    u: np.ndarray,
    v: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Return R in SO(3) minimizing sum_i w_i ||u_i - R v_i||^2."""
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)[:, None]
        h = (u * w).T @ v
    else:
        h = u.T @ v
    u_mat, _, vt_mat = np.linalg.svd(h)
    det = float(np.linalg.det(u_mat @ vt_mat))
    return u_mat @ np.diag((1.0, 1.0, 1.0 if det >= 0.0 else -1.0)) @ vt_mat


def _pure_rotation_reproj_errors(
    rot: np.ndarray,
    pts_prev: np.ndarray,
    v_rays: np.ndarray,
    k_prev: np.ndarray,
) -> np.ndarray:
    warped = v_rays @ rot.T
    z = warped[:, 2]
    valid = z > 1e-4
    err = np.full(len(pts_prev), 1e6, dtype=np.float64)
    if np.any(valid):
        px = k_prev[0, 0] * (warped[valid, 0] / z[valid]) + k_prev[0, 2]
        py = k_prev[1, 1] * (warped[valid, 1] / z[valid]) + k_prev[1, 2]
        err[valid] = np.hypot(px - pts_prev[valid, 0], py - pts_prev[valid, 1])
    return err


def estimate_pure_rotation_ransac(
    pts_prev: np.ndarray,
    pts_curr: np.ndarray,
    k_prev: np.ndarray,
    k_curr: np.ndarray,
    *,
    inlier_thresh_px: float = 2.0,
    iterations: int = 120,
) -> tuple[np.ndarray, float, float, float, int]:
    """Estimate calibrated 3-DoF rotation delta_R (R_curr = R_prev @ delta_R) via 2-point RANSAC + IRLS Kabsch."""
    n = len(pts_prev)
    if n < 6:
        return np.eye(3), 0.0, 999.0, 999.0, 0

    pts_p = np.asarray(pts_prev, dtype=np.float64)
    pts_c = np.asarray(pts_curr, dtype=np.float64)
    u = _pixels_to_unit_rays(pts_p, k_prev)
    v = _pixels_to_unit_rays(pts_c, k_curr)

    best_rot = np.eye(3)
    best_err = _pure_rotation_reproj_errors(best_rot, pts_p, v, k_prev)
    best_inliers = best_err < inlier_thresh_px
    best_count = int(np.sum(best_inliers))
    best_score = float(np.sum(np.minimum(best_err, inlier_thresh_px) ** 2))

    rng = np.random.default_rng(42)
    pair_idx = rng.integers(0, n, size=(iterations, 2))
    for a, b in pair_idx:
        if a == b:
            continue
        cu = np.cross(u[a], u[b])
        cv = np.cross(v[a], v[b])
        nu = float(np.linalg.norm(cu))
        nv = float(np.linalg.norm(cv))
        if nu < 0.03 or nv < 0.03:
            continue
        e1u = u[a]
        e2u = cu / nu
        e3u = np.cross(e1u, e2u)
        e1v = v[a]
        e2v = cv / nv
        e3v = np.cross(e1v, e2v)
        rot = np.column_stack((e1u, e2u, e3u)) @ np.column_stack((e1v, e2v, e3v)).T
        err = _pure_rotation_reproj_errors(rot, pts_p, v, k_prev)
        inliers = err < inlier_thresh_px
        count = int(np.sum(inliers))
        score = float(np.sum(np.minimum(err, inlier_thresh_px) ** 2))
        if count > best_count or (count == best_count and score < best_score):
            best_count = count
            best_score = score
            best_rot = rot
            best_inliers = inliers

    if best_count >= 4:
        rot = _kabsch_rotation_from_rays(u[best_inliers], v[best_inliers])
        for _ in range(2):
            err = _pure_rotation_reproj_errors(rot, pts_p, v, k_prev)
            inliers = err < inlier_thresh_px
            if int(np.sum(inliers)) < 4:
                break
            weights = 1.0 / np.maximum(0.5, err[inliers])
            rot = _kabsch_rotation_from_rays(u[inliers], v[inliers], weights=weights)
        best_rot = rot
        best_err = _pure_rotation_reproj_errors(best_rot, pts_p, v, k_prev)
        best_inliers = best_err < inlier_thresh_px
        best_count = int(np.sum(best_inliers))

    inlier_ratio = float(best_count / n)
    if best_count >= 4:
        med_err = float(np.median(best_err[best_inliers]))
        p90_err = float(np.percentile(best_err, 90))
    else:
        med_err = float(np.median(best_err))
        p90_err = float(np.percentile(best_err, 90))
    return best_rot, inlier_ratio, med_err, p90_err, best_count


def _match_masked_background_pair(
    gray_prev: np.ndarray,
    mask_prev: np.ndarray,
    gray_curr: np.ndarray,
    mask_curr: np.ndarray,
    *,
    allow_orb_fallback: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Match masked static-background features via FB-checked LK optical flow with ORB fallback."""
    h, w = gray_prev.shape[:2]
    lk_prev = np.empty((0, 2), dtype=np.float64)
    lk_curr = np.empty((0, 2), dtype=np.float64)

    corners = cv2.goodFeaturesToTrack(
        gray_prev, maxCorners=450, qualityLevel=0.01, minDistance=12, mask=mask_prev,
    )
    if corners is not None and len(corners) >= 8:
        lk_params = {
            "winSize": (21, 21),
            "maxLevel": 3,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        }
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(gray_prev, gray_curr, corners, None, **lk_params)
        if p1 is not None and st1 is not None:
            p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(gray_curr, gray_prev, p1, None, **lk_params)
            if p0_back is not None and st2 is not None:
                c0 = corners.reshape(-1, 2)
                c1 = p1.reshape(-1, 2)
                cb = p0_back.reshape(-1, 2)
                fb_err = np.linalg.norm(c0 - cb, axis=1)
                in_bounds = (
                    (st1.reshape(-1) == 1)
                    & (st2.reshape(-1) == 1)
                    & (fb_err < 1.2)
                    & (c1[:, 0] >= 0) & (c1[:, 0] < w - 1)
                    & (c1[:, 1] >= 0) & (c1[:, 1] < h - 1)
                )
                if np.any(in_bounds):
                    ix = np.round(c1[in_bounds, 0]).astype(int)
                    iy = np.round(c1[in_bounds, 1]).astype(int)
                    in_mask = mask_curr[iy, ix] > 0
                    if np.any(in_mask):
                        lk_prev = c0[in_bounds][in_mask].astype(np.float64)
                        lk_curr = c1[in_bounds][in_mask].astype(np.float64)

    if len(lk_prev) >= 35 or not allow_orb_fallback:
        return lk_prev, lk_curr

    orb = cv2.ORB_create(nfeatures=900)
    kp1, des1 = orb.detectAndCompute(gray_prev, mask_prev)
    kp2, des2 = orb.detectAndCompute(gray_curr, mask_curr)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return lk_prev, lk_curr
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw_matches = matcher.knnMatch(des1, des2, k=2)
    good = [m[0] for m in raw_matches if len(m) == 2 and m[0].distance < 0.78 * m[1].distance]
    if len(good) <= len(lk_prev):
        return lk_prev, lk_curr
    orb_prev = np.array([kp1[m.queryIdx].pt for m in good], dtype=np.float64)
    orb_curr = np.array([kp2[m.trainIdx].pt for m in good], dtype=np.float64)
    return orb_prev, orb_curr


def analyze_background_camera_motion(
    video: Path,
    boxes,
    joints,
    calibrations,
    *,
    max_samples: int = 14,
    max_width: int = 640,
) -> dict:
    """Fast (<0.5s) masked-background pre-analysis classifying static / tripod_pan / moving camera motion."""
    if boxes is None or calibrations is None or not Path(video).is_file():
        return {
            "detected_mode": "moving",
            "sampled_frames": 0,
            "valid_pairs": 0,
            "max_step_median_px": 0.0,
            "total_flow_px": 0.0,
            "from_first_median_px": None,
            "total_rot_deg": 0.0,
            "median_rot_inlier_ratio": 0.0,
            "median_rot_err_px": 999.0,
            "p90_rot_err_px": 999.0,
        }
    frame_count = len(boxes)
    if frame_count <= 1:
        return {
            "detected_mode": "static",
            "sampled_frames": frame_count,
            "valid_pairs": 0,
            "max_step_median_px": 0.0,
            "total_flow_px": 0.0,
            "from_first_median_px": 0.0,
            "total_rot_deg": 0.0,
            "median_rot_inlier_ratio": 1.0,
            "median_rot_err_px": 0.0,
            "p90_rot_err_px": 0.0,
        }

    num_samples = min(frame_count, max(4, int(max_samples)))
    sample_indices = sorted(set(np.linspace(0, frame_count - 1, num_samples).round().astype(int).tolist()))
    sample_set = set(sample_indices)

    sampled_grays: list[np.ndarray] = []
    sampled_masks: list[np.ndarray] = []
    sampled_ks: list[np.ndarray] = []

    capture = cv2.VideoCapture(str(video))
    try:
        for idx in range(frame_count):
            ok, frame = capture.read()
            if not ok:
                break
            if idx not in sample_set:
                continue
            h, w = frame.shape[:2]
            tw = min(w, max_width)
            size = (tw, max(2, round(h * tw / w)))
            pixel_scale = np.array(size, dtype=np.float64) / np.array((w, h), dtype=np.float64)
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
            mask = background_mask(gray.shape, boxes[idx], joints[idx], calibrations[idx], pixel_scale)
            sampled_grays.append(gray)
            sampled_masks.append(mask)
            sampled_ks.append(_scale_intrinsics(calibrations[idx], pixel_scale))
    finally:
        capture.release()

    if len(sampled_grays) < 2:
        return {
            "detected_mode": "moving",
            "sampled_frames": len(sampled_grays),
            "valid_pairs": 0,
            "max_step_median_px": 0.0,
            "total_flow_px": 0.0,
            "from_first_median_px": None,
            "total_rot_deg": 0.0,
            "median_rot_inlier_ratio": 0.0,
            "median_rot_err_px": 999.0,
            "p90_rot_err_px": 999.0,
        }

    step_medians: list[float] = []
    step_rots_deg: list[float] = []
    rot_inliers: list[float] = []
    rot_med_errs: list[float] = []
    rot_p90_errs: list[float] = []
    tracked_counts: list[int] = []

    for i in range(len(sampled_grays) - 1):
        p0, p1 = _match_masked_background_pair(
            sampled_grays[i], sampled_masks[i], sampled_grays[i + 1], sampled_masks[i + 1],
        )
        if len(p0) < 12:
            continue
        tracked_counts.append(len(p0))
        disp = np.linalg.norm(p1 - p0, axis=1)
        step_medians.append(float(np.median(disp)))
        rot, inlier_ratio, med_err, p90_err, inlier_cnt = estimate_pure_rotation_ransac(
            p0, p1, sampled_ks[i], sampled_ks[i + 1], inlier_thresh_px=2.0, iterations=90,
        )
        if inlier_cnt >= 8:
            step_rots_deg.append(float(np.rad2deg(Rotation.from_matrix(rot).magnitude())))
            rot_inliers.append(inlier_ratio)
            rot_med_errs.append(med_err)
            rot_p90_errs.append(p90_err)

    # Check long-range drift directly from frame 0 to mid & end frames
    long_range_disps: list[float] = []
    for target_i in sorted({len(sampled_grays) // 2, len(sampled_grays) - 1}):
        if target_i <= 0:
            continue
        p0, pk = _match_masked_background_pair(
            sampled_grays[0], sampled_masks[0], sampled_grays[target_i], sampled_masks[target_i],
        )
        if len(p0) >= 15:
            long_range_disps.append(float(np.median(np.linalg.norm(pk - p0, axis=1))))

    valid_pairs = len(step_medians)
    max_step_med = float(max(step_medians)) if step_medians else 999.0
    total_flow_px = float(sum(step_medians)) if step_medians else 999.0
    from_first_med = float(max(long_range_disps)) if long_range_disps else None
    total_rot_deg = float(sum(step_rots_deg)) if step_rots_deg else 0.0
    med_inlier = float(np.median(rot_inliers)) if rot_inliers else 0.0
    med_rot_err = float(np.median(rot_med_errs)) if rot_med_errs else 999.0
    p90_rot_err = float(np.median(rot_p90_errs)) if rot_p90_errs else 999.0
    med_tracks = float(np.median(tracked_counts)) if tracked_counts else 0.0

    detected_mode = "moving"
    classification_reason = "moving_parallax"
    enough_pairs = valid_pairs >= max(2, (len(sampled_grays) - 1) // 2)
    if (
        enough_pairs
        and med_tracks >= 15
        and max_step_med < 1.0
        and total_flow_px < 4.5
        and (from_first_med is None or from_first_med < 2.2)
        and total_rot_deg < 0.6
    ):
        detected_mode = "static"
        classification_reason = "locked_static_background"
    elif (
        enough_pairs
        and med_tracks >= 20
        and total_rot_deg >= 1.5
        and total_flow_px >= 12.0
        and med_inlier >= 0.88
        and med_rot_err <= 1.0
        and p90_rot_err <= 2.2
    ):
        detected_mode = "tripod_pan"
        classification_reason = "pure_rotation_pan_tilt"
    elif (
        enough_pairs
        and med_tracks >= 15
        and max_step_med < 2.5
        and total_flow_px < 15.0
        and (from_first_med is None or from_first_med < 9.0)
        and total_rot_deg < 1.2
        and med_inlier >= 0.55
        and med_rot_err <= 0.6
    ):
        # Near-static / micro-handheld / shallow-DOF dialogue shot with negligible 3D parallax:
        # route directly to 3-DoF tripod rotation so fragile COLMAP cannot disconnect or invent
        # fake nominal-speed camera translation on half-body static shots.
        detected_mode = "tripod_pan"
        classification_reason = "near_static_low_parallax"

    return {
        "detected_mode": detected_mode,
        "classification_reason": classification_reason,
        "sampled_frames": len(sampled_grays),
        "valid_pairs": valid_pairs,
        "median_tracked_features": round(med_tracks, 1),
        "max_step_median_px": round(max_step_med, 3),
        "total_flow_px": round(total_flow_px, 2),
        "from_first_median_px": round(from_first_med, 3) if from_first_med is not None else None,
        "total_rot_deg": round(total_rot_deg, 3),
        "median_rot_inlier_ratio": round(med_inlier, 4),
        "median_rot_err_px": round(med_rot_err, 3),
        "p90_rot_err_px": round(p90_rot_err, 3),
    }


def _level_and_ground_camera(
    rotations: np.ndarray,
    centers: np.ndarray,
    joints: np.ndarray,
    fps: float,
    *,
    auto_gravity_align: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    if auto_gravity_align:
        rotations, centers, world_up_report = align_world_up(rotations, centers, joints, fps)
        aligned_feet = np.einsum("fij,fapj->fapi", rotations, joints[..., [19, 21, 22, 24], :])
        aligned_feet = gaussian_filter1d(aligned_feet.reshape(len(joints), -1, 3), sigma=1, axis=0, mode="nearest")
        floor_height = float(np.percentile(aligned_feet[..., 2] + centers[:, None, 2], 10))
    else:
        feet = np.einsum("fij,fapj->fapi", rotations, joints[..., [19, 21, 22, 24], :])
        feet = gaussian_filter1d(feet.reshape(len(joints), -1, 3), sigma=1, axis=0, mode="nearest")
        world_up_report = {
            "method": "disabled_by_user",
            "applied": False,
            "correction_deg": 0.0,
            "source_up_vector": [0.0, 0.0, 1.0],
            "upright_sample_count": 0,
            "stationary_foot_sample_count": 0,
            "frame0_camera_pitch_deg": 0.0,
            "frame0_camera_roll_deg": 0.0,
        }
        floor_height = float(np.percentile(feet[..., 2] + centers[:, None, 2], 10))
    centers = centers.copy()
    centers[:, 2] -= floor_height
    return rotations, centers, world_up_report


def solve_static_camera(
    joints,
    fps: float,
    *,
    auto_gravity_align: bool = True,
    requested_mode: str = "static",
    pre_analysis: dict | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
) -> CameraSolution:
    """Zero-COLMAP metric solver for locked static/tripod cameras."""
    t0 = time.perf_counter()
    if progress_callback:
        progress_callback(45, "固定机位模式：跳过 PyCOLMAP，正在执行重力水平与地面高度校准…")
    frame_count = len(joints)
    rotations = np.broadcast_to(OPTICAL_TO_Z_UP, (frame_count, 3, 3)).copy()
    centers = np.zeros((frame_count, 3), dtype=np.float64)
    rotations, centers, world_up_report = _level_and_ground_camera(
        rotations, centers, joints, fps, auto_gravity_align=auto_gravity_align,
    )
    elapsed_sec = round(time.perf_counter() - t0, 3)
    if progress_callback:
        progress_callback(100, "固定机位校准完成（零相机抖动，跳过 COLMAP）")
    quality = {
        "method": "static_tripod",
        "camera_mode_requested": requested_mode,
        "camera_mode_resolved": "static",
        "is_static_camera": True,
        "is_pure_rotation": False,
        "scale_source": "metric_prompthmr_static_camera",
        "scale": 1.0,
        "scale_candidate_count": 0,
        "world_up_alignment": world_up_report,
        "colmap_elapsed_sec": elapsed_sec,
        "registered_frame_indices": list(range(frame_count)),
        "interpolated_frames": 0,
        "max_registered_frame_step": 1,
        "models": [],
        "camera_path_length": 0.0,
        "camera_displacement": 0.0,
        "max_rotation_from_first_deg": 0.0,
    }
    if pre_analysis is not None:
        quality["motion_analysis"] = pre_analysis
    return CameraSolution(rotations, centers, quality)


def solve_tripod_rotation_camera(
    video: Path,
    boxes,
    joints,
    calibrations,
    fps: float,
    *,
    auto_gravity_align: bool = True,
    requested_mode: str = "tripod_pan",
    pre_analysis: dict | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    max_width: int = 640,
) -> CameraSolution:
    """Calibrated 3-DoF pure-rotation solver for tripod Pan/Tilt shots (zero translation drift)."""
    t0 = time.perf_counter()
    frame_count = len(joints)
    if progress_callback:
        progress_callback(10, f"三脚架摇镜模式：正在反求 {frame_count} 帧背景纯旋转轨迹…")

    rel_rotations = np.empty((frame_count, 3, 3), dtype=np.float64)
    rel_rotations[0] = np.eye(3)

    inlier_ratios: list[float] = []
    reproj_errors_px: list[float] = []
    anchor_snaps = 0
    anchors: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []  # (idx, gray, mask, k, rot)

    prev_gray: np.ndarray | None = None
    prev_mask: np.ndarray | None = None
    prev_k: np.ndarray | None = None
    last_step_rotvec = np.zeros(3, dtype=np.float64)

    capture = cv2.VideoCapture(str(video))
    try:
        for idx in range(frame_count):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已被用户取消（三脚架摇镜求解已中止）。")
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Video ended before tripod rotation frame {idx}: {video}")

            h, w = frame.shape[:2]
            tw = min(w, max_width)
            size = (tw, max(2, round(h * tw / w)))
            pixel_scale = np.array(size, dtype=np.float64) / np.array((w, h), dtype=np.float64)
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
            mask = background_mask(gray.shape, boxes[idx], joints[idx], calibrations[idx], pixel_scale)
            k_scaled = _scale_intrinsics(calibrations[idx], pixel_scale)

            if idx == 0:
                anchors.append((0, gray, mask, k_scaled, rel_rotations[0].copy()))
            else:
                assert prev_gray is not None and prev_mask is not None and prev_k is not None
                p0, p1 = _match_masked_background_pair(prev_gray, prev_mask, gray, mask)
                if len(p0) >= 8:
                    delta_r, ratio, med_err, _, inlier_cnt = estimate_pure_rotation_ransac(
                        p0, p1, prev_k, k_scaled, inlier_thresh_px=2.0, iterations=100,
                    )
                    if inlier_cnt >= 6:
                        rel_rotations[idx] = rel_rotations[idx - 1] @ delta_r
                        last_step_rotvec = Rotation.from_matrix(delta_r).as_rotvec()
                        inlier_ratios.append(ratio)
                        reproj_errors_px.append(med_err / float(min(pixel_scale)))
                    else:
                        rel_rotations[idx] = rel_rotations[idx - 1] @ Rotation.from_rotvec(last_step_rotvec).as_matrix()
                else:
                    rel_rotations[idx] = rel_rotations[idx - 1] @ Rotation.from_rotvec(last_step_rotvec).as_matrix()

                # Periodic drift closure against recent anchor keyframes
                if idx % 6 == 0 and anchors:
                    for anc_idx, anc_gray, anc_mask, anc_k, anc_rot in reversed(anchors[-4:]):
                        if idx - anc_idx < 4:
                            continue
                        pa, pc = _match_masked_background_pair(anc_gray, anc_mask, gray, mask)
                        if len(pa) < 35:
                            continue
                        anc_delta, anc_ratio, anc_err, _, anc_inliers = estimate_pure_rotation_ransac(
                            pa, pc, anc_k, k_scaled, inlier_thresh_px=1.8, iterations=90,
                        )
                        if anc_inliers >= 30 and anc_ratio >= 0.72 and anc_err <= 1.4:
                            anchored_rot = anc_rot @ anc_delta
                            # Blend gently toward drift-free anchor pose if close to sequential estimate
                            diff_deg = float(np.rad2deg(
                                Rotation.from_matrix(rel_rotations[idx].T @ anchored_rot).magnitude()
                            ))
                            if diff_deg < 4.0:
                                delta_fix = Rotation.from_matrix(rel_rotations[idx].T @ anchored_rot).as_rotvec()
                                rel_rotations[idx] = rel_rotations[idx] @ Rotation.from_rotvec(delta_fix * 0.65).as_matrix()
                                anchor_snaps += 1
                            break

                if idx % 18 == 0:
                    anchors.append((idx, gray, mask, k_scaled, rel_rotations[idx].copy()))
                    if len(anchors) > 8:
                        anchors.pop(1)  # Always retain frame 0 as global anchor

            prev_gray, prev_mask, prev_k = gray, mask, k_scaled
            if progress_callback and (idx % max(1, frame_count // 12) == 0 or idx == frame_count - 1):
                pct = 12 + int(76 * (idx + 1) / max(1, frame_count))
                progress_callback(pct, f"三脚架摇镜纯旋转反求中（第 {idx + 1}/{frame_count} 帧）…")
    finally:
        capture.release()

    # Gentle quaternion smoothing (preserves crisp pans while removing sub-pixel jitter)
    if frame_count >= 5:
        quats = Rotation.from_matrix(rel_rotations).as_quat()
        signs = np.where((quats[1:] * quats[:-1]).sum(axis=-1) < 0, -1.0, 1.0)
        quats[1:] *= np.cumprod(signs, axis=0)[:, None]
        quats = gaussian_filter1d(quats, sigma=0.65, axis=0, mode="nearest")
        quats /= np.maximum(np.linalg.norm(quats, axis=-1, keepdims=True), 1e-12)
        rel_rotations = Rotation.from_quat(quats).as_matrix()

    rotations = OPTICAL_TO_Z_UP[None, :, :] @ rel_rotations
    centers = np.zeros((frame_count, 3), dtype=np.float64)
    rotations, centers, world_up_report = _level_and_ground_camera(
        rotations, centers, joints, fps, auto_gravity_align=auto_gravity_align,
    )
    elapsed_sec = round(time.perf_counter() - t0, 3)
    mean_err_px = float(np.mean(reproj_errors_px)) if reproj_errors_px else 0.0
    mean_inlier = float(np.mean(inlier_ratios)) if inlier_ratios else 0.0
    max_rot_deg = float(np.rad2deg(Rotation.from_matrix(rotations[0].T @ rotations).magnitude()).max())
    if progress_callback:
        progress_callback(100, f"三脚架摇镜反求完成（最大转角 {max_rot_deg:.1f}°，重投影误差 {mean_err_px:.2f} px）")

    quality = {
        "method": "tripod_pure_rotation",
        "camera_mode_requested": requested_mode,
        "camera_mode_resolved": "tripod_pan",
        "is_static_camera": False,
        "is_pure_rotation": True,
        "scale_source": "metric_prompthmr_tripod_rotation",
        "scale": 1.0,
        "scale_candidate_count": 0,
        "mean_reprojection_error_px": round(mean_err_px, 3),
        "mean_inlier_ratio": round(mean_inlier, 4),
        "anchor_closure_snaps": anchor_snaps,
        "world_up_alignment": world_up_report,
        "colmap_elapsed_sec": elapsed_sec,
        "registered_frame_indices": list(range(frame_count)),
        "interpolated_frames": 0,
        "max_registered_frame_step": 1,
        "models": [],
        "camera_path_length": 0.0,
        "camera_displacement": 0.0,
        "max_rotation_from_first_deg": max_rot_deg,
    }
    if pre_analysis is not None:
        quality["motion_analysis"] = pre_analysis
    return CameraSolution(rotations, centers, quality)


def stabilize_static_camera_motion(
    world: np.ndarray,
    camera_centers: np.ndarray,
    fps: float,
) -> tuple[np.ndarray, dict]:
    """Static/tripod-camera exclusive depth anti-jitter (along viewing ray) + stance foot-locking.

    Expects `world` of shape `(F, A, 25, 3)` in gravity-leveled Z-up coordinates (BODY_25 joint indices)
    and `camera_centers` of shape `(F, 3)`. Returns `(stabilized_world, telemetry_dict)`.
    """
    out = np.asarray(world, dtype=np.float64).copy()
    num_frames, num_actors = out.shape[:2]
    if num_frames < 5 or num_actors == 0:
        return out, {"applied": False, "depth_jitter_rms_mm": 0.0, "foot_lock_frames": 0}

    cam_c = np.asarray(camera_centers, dtype=np.float64)
    depth_deltas_sq: list[float] = []
    total_locked_frames = 0

    for a in range(num_actors):
        # 1. Viewing-ray radial depth smoothing (preserves exact 2D video projection!)
        pelvis = out[:, a, 8, :]
        vec = pelvis - cam_c
        depth = np.linalg.norm(vec, axis=-1)
        safe_depth = np.maximum(depth, 1e-4)
        ray = vec / safe_depth[:, None]

        med_win = min(5, num_frames if num_frames % 2 == 1 else num_frames - 1)
        depth_med = median_filter(depth, size=max(1, med_win), mode="nearest")
        depth_smooth = gaussian_filter1d(depth_med, sigma=1.6, axis=0, mode="nearest")
        dd = np.clip(depth_smooth - depth, -0.10, 0.10)
        depth_deltas_sq.extend((dd ** 2).tolist())
        out[:, a, :, :] += (dd[:, None] * ray)[:, None, :]

        # 2. Stance-phase foot locking & Z=0 floor clamp (smooth cosine ramp-in/out)
        accum_delta = np.zeros((num_frames, 3), dtype=np.float64)
        accum_weight = np.zeros(num_frames, dtype=np.float64)
        actor_locked = np.zeros(num_frames, dtype=bool)

        for heel_idx, toe_idx in ((21, 19), (24, 22)):
            heel = out[:, a, heel_idx, :]
            toe = out[:, a, toe_idx, :]
            foot_xy = 0.5 * (heel[:, :2] + toe[:, :2])
            foot_z_min = np.minimum(heel[:, 2], toe[:, 2])
            vel_xy = np.linalg.norm(np.gradient(foot_xy, axis=0), axis=-1) * float(fps)
            stance = (foot_z_min < 0.15) & (vel_xy < 0.40)

            idx = 0
            while idx < num_frames:
                if not stance[idx]:
                    idx += 1
                    continue
                end = idx
                while end < num_frames and stance[end]:
                    end += 1
                run_len = end - idx
                if run_len >= 3:
                    anchor_xy = np.median(foot_xy[idx:end], axis=0)
                    w = np.ones(run_len, dtype=np.float64)
                    ramp = min(3, run_len // 2)
                    if ramp > 0:
                        t = (np.arange(ramp, dtype=np.float64) + 0.5) / ramp
                        edge = 0.5 - 0.5 * np.cos(np.pi * t)
                        w[:ramp] = edge
                        w[-ramp:] = edge[::-1]
                    d_xy = np.clip(anchor_xy[None, :] - foot_xy[idx:end], -0.12, 0.12)
                    d_z = np.clip(-foot_z_min[idx:end], -0.08, 0.08)
                    accum_delta[idx:end, :2] += d_xy * w[:, None]
                    accum_delta[idx:end, 2] += d_z * w
                    accum_weight[idx:end] += w
                    actor_locked[idx:end] = True
                idx = end

        total_locked_frames += int(np.sum(actor_locked))
        if np.any(accum_weight > 1e-6):
            denom = np.maximum(accum_weight, 1.0)
            corr = accum_delta / denom[:, None]
            corr[:, :2] = np.clip(corr[:, :2], -0.12, 0.12)
            corr[:, 2] = np.clip(corr[:, 2], -0.08, 0.08)
            corr = gaussian_filter1d(corr, sigma=1.0, axis=0, mode="nearest")
            out[:, a, :, :] += corr[:, None, :]

    depth_rms_mm = float(np.sqrt(np.mean(depth_deltas_sq)) * 1000.0) if depth_deltas_sq else 0.0
    return out, {
        "applied": True,
        "depth_jitter_rms_mm": round(depth_rms_mm, 2),
        "foot_lock_frames": total_locked_frames,
    }


def solve_background_camera(
    video: Path,
    boxes,
    joints,
    calibrations,
    fps: float,
    *,
    auto_gravity_align: bool = True,
    camera_mode: str = "auto",
    progress_callback: Callable[[int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    isolate_subprocess: bool = False,
) -> CameraSolution:
    t0 = time.perf_counter()
    mode = normalize_camera_mode(camera_mode, default="auto")
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("任务已被用户取消。")

    # 1. Explicit static tripod mode -> 0s skip COLMAP
    if mode == "static":
        return solve_static_camera(
            joints, fps, auto_gravity_align=auto_gravity_align,
            requested_mode=mode, progress_callback=progress_callback,
        )

    # 2. Explicit tripod Pan/Tilt pure-rotation mode -> 1-2s 3-DoF rotation solver
    if mode == "tripod_pan":
        return solve_tripod_rotation_camera(
            video, boxes, joints, calibrations, fps,
            auto_gravity_align=auto_gravity_align, requested_mode=mode,
            progress_callback=progress_callback, cancel_event=cancel_event,
        )

    # 3. Auto mode -> fast masked background motion pre-analysis (<0.5s)
    pre_analysis: dict | None = None
    if mode == "auto":
        if progress_callback:
            progress_callback(2, "快速检测机位类型（固定机位 / 原地摇镜 / 运动机位）…")
        pre_analysis = analyze_background_camera_motion(video, boxes, joints, calibrations)
        if pre_analysis["detected_mode"] == "static":
            return solve_static_camera(
                joints, fps, auto_gravity_align=auto_gravity_align,
                requested_mode=mode, pre_analysis=pre_analysis,
                progress_callback=progress_callback,
            )
        if pre_analysis["detected_mode"] == "tripod_pan":
            return solve_tripod_rotation_camera(
                video, boxes, joints, calibrations, fps,
                auto_gravity_align=auto_gravity_align, requested_mode=mode,
                pre_analysis=pre_analysis, progress_callback=progress_callback,
                cancel_event=cancel_event,
            )

    params = choose_colmap_params(len(joints))
    try:
        with TemporaryDirectory(prefix="v2b_camera_") as temporary:
            if isolate_subprocess:
                models = _extract_reconstructions_subprocess(
                    video, boxes, joints, calibrations, Path(temporary),
                    progress_callback=progress_callback, cancel_event=cancel_event,
                )
            elif progress_callback is not None:
                models = extract_reconstructions(
                    video, boxes, joints, calibrations, Path(temporary),
                    progress_callback=progress_callback,
                )
            else:
                models = extract_reconstructions(video, boxes, joints, calibrations, Path(temporary))
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已被用户取消。")
        rotations, centers, tracked, max_step, models_report = merge_reconstructions(
            models, len(joints), max_allowed_gap=params["max_allowed_gap"],
        )
    except ValueError as colmap_exc:
        # In auto mode, if PyCOLMAP fails due to zero/insufficient parallax (e.g., noisy tripod pan/tilt),
        # automatically try calibrated 3-DoF pure-rotation solver before failing!
        if mode == "auto" and ("Could not recover camera motion" in str(colmap_exc) or "could not connect" in str(colmap_exc)):
            if progress_callback:
                progress_callback(12, "视差不足（疑似三脚架摇镜），自动切换纯旋转单应性反求…")
            tripod_sol = solve_tripod_rotation_camera(
                video, boxes, joints, calibrations, fps,
                auto_gravity_align=auto_gravity_align, requested_mode=mode,
                pre_analysis=pre_analysis, progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
            if (
                tripod_sol.quality.get("mean_reprojection_error_px", 999.0) <= 3.0
                and tripod_sol.quality.get("mean_inlier_ratio", 0.0) >= 0.60
            ):
                tripod_sol.quality["colmap_fallback_reason"] = str(colmap_exc)
                return tripod_sol
        raise

    feet = np.einsum("fij,fapj->fapi", rotations, joints[..., [19, 21, 22, 24], :])
    feet = gaussian_filter1d(feet.reshape(len(joints), -1, 3), sigma=1, axis=0, mode="nearest")
    scale, support, scale_source = estimate_motion_scale_with_fallback(
        centers, rotations, joints, feet, fps, calibrations=calibrations,
    )
    centers *= scale
    rotations, centers, world_up_report = _level_and_ground_camera(
        rotations, centers, joints, fps, auto_gravity_align=auto_gravity_align,
    )
    elapsed_sec = round(time.perf_counter() - t0, 2)
    quality = {
        "method": "colmap_masked_background_sfm",
        "camera_mode_requested": mode,
        "camera_mode_resolved": "moving",
        "is_static_camera": False,
        "is_pure_rotation": False,
        "scale_source": scale_source,
        "scale": scale, "scale_candidate_count": support,
        "world_up_alignment": world_up_report,
        "colmap_stride": params["stride"],
        "colmap_max_features": params["max_features"],
        "colmap_threads": params["threads"],
        "colmap_elapsed_sec": elapsed_sec,
        "registered_frame_indices": tracked.tolist(), "interpolated_frames": len(joints) - len(tracked),
        "max_registered_frame_step": max_step, "models": models_report,
        "camera_path_length": float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum()),
        "camera_displacement": float(np.linalg.norm(centers[-1] - centers[0])),
        "max_rotation_from_first_deg": float(np.rad2deg(Rotation.from_matrix(rotations[0].T @ rotations).magnitude()).max()),
    }
    if pre_analysis is not None:
        quality["motion_analysis"] = pre_analysis
    return CameraSolution(rotations, centers, quality)


def _cli_worker_main(argv: list[str]) -> int:
    if len(argv) < 3:
        print("Usage: python -m v2b.modules.background_camera <input.npz> <output.npz> <workdir>", file=sys.stderr)
        return 2
    input_npz = Path(argv[0])
    output_npz = Path(argv[1])
    workdir = Path(argv[2])
    try:
        with np.load(input_npz, allow_pickle=False) as data:
            video = Path(str(data["video"].item()))
            boxes = data["boxes"]
            joints = data["joints"]
            calibrations = data["calibrations"]

        def _emit(pct: int, msg: str) -> None:
            print(f"[COLMAP_PROGRESS] {pct}|{msg}", flush=True)

        models = extract_reconstructions(video, boxes, joints, calibrations, workdir, progress_callback=_emit)
        packed: dict[str, object] = {"count": np.asarray(len(models), dtype=np.int32)}
        for i, m in enumerate(models):
            packed[f"frames_{i}"] = np.asarray(m.frames, dtype=np.int32)
            packed[f"quats_{i}"] = np.asarray(m.rotations.as_quat(), dtype=np.float64)
            packed[f"centers_{i}"] = np.asarray(m.centers, dtype=np.float64)
            packed[f"observations_{i}"] = np.asarray(m.observations, dtype=np.int64)
            packed[f"mean_error_px_{i}"] = np.asarray(m.mean_error_px, dtype=np.float64)
        np.savez(output_npz, **packed)
        return 0
    except Exception as exc:
        err_file = workdir / "colmap_error.json"
        err_file.write_text(
            json.dumps({"type": type(exc).__name__, "message": str(exc)}, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"[COLMAP_ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(_cli_worker_main(sys.argv[1:]))
