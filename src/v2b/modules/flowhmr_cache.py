"""Convert FlowHMR's inclusive 30 Hz SMPL-H tracks to source-rate V2B motion."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..core.base_stage import JobCancelledError
from ..core.contracts import (
    CameraFramePose, CameraTrackContract, CharacterActorTrack, CharacterPoseContract,
    PoseEngineType, SkeletonFramePose, SMPL_24_PARENTS, VideoMetadataContract,
)
from .background_camera import OPTICAL_TO_BLENDER_CAMERA, OPTICAL_TO_Z_UP

# retarget.py removes this rest rotation *after* accumulating local rotations.
# SMPL +X is anatomical left, +Y up, +Z forward (Blender +X, +Z, -Y).
_REST = OPTICAL_TO_Z_UP.T
# save_fbx premultiplies only the root and trans by Ry(pi), its own inverse.
_SAVED_TO_WORLD = _REST @ np.diag([-1, 1, -1])

# Neutral parent-relative T-pose offsets in metres, in SMPL order. The final
# pair are palm centres extending the wrists. V2B anchors the pelvis at the
# midpoint of the hip heads and scales the rig by hip-to-ankle length.
_OFFSETS = np.array([
    (0, 0, 0), (.095, 0, 0), (-.095, 0, 0), (0, .105, 0),
    (0, -.425, .015), (0, -.425, .015), (0, .12, 0),
    (0, -.425, -.015), (0, -.425, -.015), (0, .115, 0),
    (0, -.075, .14), (0, -.075, .14), (0, .155, 0),
    (.075, .09, 0), (-.075, .09, 0), (0, .135, .015),
    (.115, .025, 0), (-.115, .025, 0), (.28, 0, 0), (-.28, 0, 0),
    (.25, 0, 0), (-.25, 0, 0), (.09, 0, 0), (-.09, 0, 0),
])


def _array(data, key, shape):
    arr = np.asarray(data[key], dtype=float)
    if arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError(f"Invalid FlowHMR {key}, expected finite {shape}")
    return arr


def _timeline(meta, start, count):
    if start < 0 or count < 1:
        raise ValueError("Invalid FlowHMR frame range")
    return np.clip(np.arange(meta.total_frames) * (30.0 / meta.fps) - start, 0, count - 1)


def _linear(values, t):
    lo = t.astype(int)
    hi = np.minimum(lo + 1, len(values) - 1)
    weight = (t - lo).reshape((-1,) + (1,) * (values.ndim - 1))
    return values[lo] + weight * (values[hi] - values[lo])


def _slerp(rotations, t):
    if len(rotations) == 1:
        return rotations[np.zeros(len(t), dtype=int)]
    return Slerp(np.arange(len(rotations)), rotations)(t)


def _actor(path, meta, spec):
    with np.load(path, allow_pickle=False) as data:
        n = len(data["trans"])
        start = int(spec["start"])
        if int(spec["end"]) != start + n - 1 or float(data["mocap_framerate"]) != 30:
            raise ValueError("FlowHMR motion must match the inclusive 30 FPS track range")
        t = _timeline(meta, start, n)
        poses = _array(data, "poses", (n, 52, 3))
        root = _linear(_array(data, "trans", (n, 3)), t) @ _SAVED_TO_WORLD.T
        contacts = None
        if "foot_contacts" in data:
            # Nearest label avoids manufacturing double support at half frames.
            contacts = _array(data, "foot_contacts", (n, 4))[np.floor(t + .5).astype(int)] >= .5

    frames = meta.total_frames
    world = np.empty((frames, 24, 3))
    world[:, 0] = root
    quats = np.zeros((frames, 24, 4))
    quats[:, :, 0] = 1
    absolute = []
    for j, parent in enumerate(SMPL_24_PARENTS):
        if j:
            world[:, j] = world[:, parent] + absolute[parent].apply(_OFFSETS[j])
        if j >= 22:
            continue
        rotation = _slerp(Rotation.from_rotvec(poses[:, j]), t)
        if j == 0:
            rotation = Rotation.from_matrix(_SAVED_TO_WORLD) * rotation
        absolute.append(rotation if j == 0 else absolute[parent] * rotation)
        quats[:, j] = rotation.as_quat()[:, [3, 0, 1, 2]]
    signs = np.where((quats[1:] * quats[:-1]).sum(axis=-1) < 0, -1, 1)
    quats[1:] *= np.cumprod(signs, axis=0)[..., None]
    return world, quats, contacts


def _camera(path, meta, start, floor):
    with np.load(path, allow_pickle=False) as data:
        n = len(data["K"])
        t = _timeline(meta, start, n)
        k = _linear(_array(data, "K", (n, 3, 3)), t)
        rt = _array(data, "camera_RT", (n, 4, 4))
    if np.any(k[:, (0, 1), (0, 1)] <= 0) or np.any(np.linalg.det(rt[:, :3, :3]) <= 0):
        raise ValueError("Invalid FlowHMR camera calibration")
    # Raw cache: OpenCV world -> optical. Upstream flips Y/Z to relate that
    # world to the pre-export Y-up motion. REST @ diag(1,-1,-1) = OPTICAL_TO_Z_UP.
    optical = OPTICAL_TO_Z_UP @ rt[:, :3, :3].transpose(0, 2, 1)
    centers = _linear(-np.einsum("fij,fj->fi", optical, rt[:, :3, 3]), t)
    centers[:, 2] -= floor
    rotations = _slerp(Rotation.from_matrix(optical @ OPTICAL_TO_BLENDER_CAMERA), t)
    mats = np.tile(np.eye(4), (len(t), 1, 1))
    mats[:, :3, :3] = rotations.as_matrix()
    mats[:, :3, 3] = centers
    return CameraTrackContract(
        fps=meta.fps, width=meta.width, height=meta.height,
        focal_length_mm=float(np.median(k[:, 0, 0])) * 36.0 / meta.width,
        frames=[CameraFramePose(i, centers[i].tolist(), e.tolist(), mats[i].tolist(), k[i].tolist())
                for i, e in enumerate(rotations.as_euler("xyz"))],
    )


def _place_tracks(tracks, specs, camera):
    """Recover the missing translation origins from sparse detector observations.

    FlowHMR integrates root velocity independently per track. Estimate a single
    offset per actor by back-projecting their box centre at a depth inferred
    from the posed skeleton's vertical extent. Never fit per-frame corrections.
    """
    offsets = []
    for (world, _, _), spec in zip(tracks, specs):
        estimates = []
        for frame, x1, y1, x2, y2 in spec.get("anchors", []):
            if y2 <= y1 or x2 <= x1:
                continue
            i = min(len(world) - 1, round(frame * camera.fps / 30))
            pose = camera.frames[i]
            k = np.array(pose.intrinsics_px)
            optical = np.array(pose.matrix_4x4)[:3, :3] @ OPTICAL_TO_BLENDER_CAMERA
            points = (world[i] - pose.location) @ optical
            lo, hi = points.min(axis=0), points.max(axis=0)
            lo[1] = min(lo[1], points[15, 1] - .15)  # crown above head joint
            depth = k[1, 1] * (hi[1] - lo[1]) / (y2 - y1)
            ray = np.linalg.solve(k, [(x1 + x2) / 2, (y1 + y2) / 2, 1])
            estimates.append(optical @ (depth * ray - (lo + hi) / 2))
        if estimates:
            offset = np.median(estimates, axis=0)
            world[:, :, :2] += offset[:2]
            offsets.append(offset)
    if offsets:
        # A common camera height keeps all actors grounded on the same plane.
        height = float(np.median(offsets, axis=0)[2])
        for frame in camera.frames:
            frame.location[2] -= height
            frame.matrix_4x4[2][3] = frame.location[2]
    return [offset.tolist() for offset in offsets]


def load_cached_motion(video: Path, directory: Path, *, auto_gravity_align=True, cancel_event=None):
    import cv2

    started = time.perf_counter()
    info = json.loads((directory / "inference.json").read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(str(video))
    try:
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if not np.isfinite(fps) or min(w, h, fps, count) <= 0 or not info["actors"]:
        raise ValueError("Invalid FlowHMR source metadata or empty track list")
    meta = VideoMetadataContract(str(video.resolve()), w, h, fps, count, count / fps)
    tracks = []
    for spec in info["actors"]:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已被用户取消。")
        tracks.append(_actor(directory / spec["motion"], meta, spec))
    # One constant correction for the whole shot preserves jumps, relative
    # positions and projection. FlowHMR already estimates a vertical Y axis.
    floor = float(np.percentile(np.stack([a[0][:, [10, 11], 2] for a in tracks]), 5)) if auto_gravity_align else 0.
    camera = _camera(directory / info["camera"], meta, info["camera_start"], floor)
    for world, _, _ in tracks:
        world[:, :, 2] -= floor
    offsets = _place_tracks(tracks, info["actors"], camera)
    actors = []
    for index, (world, quats, contacts) in enumerate(tracks):
        if contacts is None:
            feet = world[:, [7, 10, 8, 11]]
            speed = np.gradient(feet, axis=0) * fps if count > 1 else np.zeros_like(feet)
            contacts = (feet[:, :, 2] < .12) & (np.linalg.norm(speed, axis=-1) < .45)
        frames = [SkeletonFramePose(i, world[i, 0].tolist(), world[i].tolist(), quats[i].tolist(),
                                    contacts[i].tolist()) for i in range(count)]
        actors.append(CharacterActorTrack(f"Actor_{index + 1:02d}", index, frames=frames))
    pose = CharacterPoseContract(
        skeleton_standard="SMPL-X_BODY_22", rotation_space="smplx_local_world_root",
        pose_engine=PoseEngineType.FLOWHMR.value, capture_mode="multi" if len(actors) > 1 else "single",
        actor_count=len(actors), fps=fps, frames=actors[0].frames, actors=actors,
    )
    backend = info["camera_backend"]
    camera.reconstruction = {
        "pose_engine": "flowhmr", "method": f"flowhmr_{backend}", "camera_backend": backend,
        "is_static_camera": backend == "static", "is_pure_rotation": backend == "simplevo",
        "floor_height_m": floor, "inference": info,
        "estimated_origin_offsets_m": offsets,
        "stage_timings": {"flowhmr_duration_ms": info.get("duration_ms", 0),
                          "cache_load_duration_ms": round((time.perf_counter() - started) * 1000, 2)},
    }
    return meta, camera, pose
