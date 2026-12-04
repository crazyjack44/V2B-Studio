"""Read frame-wise PromptHMR predictions saved alongside a source video."""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
from typing import Callable

from ..core.base_stage import JobCancelledError
from ..core.contracts import (
    SMPL_24_JOINTS,
    SMPL_24_PARENTS,
    CameraFramePose,
    CameraTrackContract,
    CharacterActorTrack,
    CharacterPoseContract,
    PoseEngineType,
    SkeletonFramePose,
    VideoMetadataContract,
)
def load_cached_motion(
    video: Path,
    directory: Path,
    *,
    auto_gravity_align: bool = True,
    camera_mode: str = "auto",
    progress_callback: Callable[[str, int], None] | None = None,
    cancel_event: threading.Event | None = None,
    isolate_colmap_subprocess: bool = False,
    colmap_progress_range: tuple[int, int] = (25, 84),
) -> tuple[VideoMetadataContract, CameraTrackContract, CharacterPoseContract]:
    t_load_start = time.perf_counter()
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("任务已被用户取消。")
    try:
        import cv2
        import numpy as np
        from scipy.ndimage import gaussian_filter1d, median_filter
        from scipy.optimize import linear_sum_assignment
        from scipy.spatial.transform import Rotation
    except ImportError as exc:
        raise RuntimeError("PromptHMR cache import requires opencv-python, numpy and scipy") from exc
    from .background_camera import (
        OPTICAL_TO_BLENDER_CAMERA,
        solve_background_camera,
        stabilize_static_camera_motion,
    )

    if not video.is_file():
        raise FileNotFoundError(f"Source video does not exist: {video}")
    capture = cv2.VideoCapture(str(video))
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if min(width, height, frames) <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Could not read video dimensions, frame count and FPS: {video}")

    paths = [directory / f"prediction_{i:04d}.npz" for i in range(frames)]
    if set(directory.glob("prediction_*.npz")) != set(paths):
        raise ValueError(f"Expected one PromptHMR prediction per video frame ({frames}) in {directory}")

    rotations, joints, intrinsics, actor_boxes = [], [], [], []
    previous_centers = None
    track_ids = None
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            boxes = data["boxes"][:, :4]
            rotation = data["rotmat"]
            points = data["body_joints"]
            calibration = data["intrinsic"]
            ids = data["track_ids"] if "track_ids" in data.files else None
        people = len(boxes)
        if (
            not people or boxes.shape != (people, 4)
            or rotation.shape != (people, 22, 3, 3) or points.shape != (people, 25, 3)
            or calibration.shape != (3, 3)
            or not all(np.isfinite(array).all() for array in (boxes, rotation, points, calibration))
            or min(calibration[0, 0], calibration[1, 1]) <= 0
        ):
            raise ValueError(f"Invalid PromptHMR prediction arrays in {path}")
        centers = (boxes[:, :2] + boxes[:, 2:]) * 0.5
        if ids is not None:
            if ids.shape != (people,) or len(set(ids.tolist())) != people:
                raise ValueError(f"Invalid tracked identities in {path}")
            order = np.argsort(ids)
            if previous_centers is not None and (track_ids is None or not np.array_equal(track_ids, ids[order])):
                raise ValueError(f"Tracked identities changed in {path}")
            track_ids = ids[order]
        elif track_ids is not None:
            raise ValueError(f"Missing tracked identities in {path}")
        elif previous_centers is None:
            order = np.argsort(centers[:, 0])
        else:
            if len(previous_centers) != people:
                raise ValueError(f"Actor count changed in {path}; this cache format needs a prediction for each tracked actor on every frame")
            displacement = previous_centers[:, None, :] - centers[None, :, :]
            _, order = linear_sum_assignment(np.linalg.norm(displacement, axis=2))
        previous_centers = centers[order]
        rotations.append(rotation[order])
        joints.append(points[order])
        intrinsics.append(calibration)
        actor_boxes.append(boxes[order])

    optical = np.stack(joints)
    load_duration_ms = round((time.perf_counter() - t_load_start) * 1000.0, 2)

    p_lo, p_hi = colmap_progress_range
    def _colmap_progress(sub_pct: int, msg: str) -> None:
        if progress_callback:
            mapped = p_lo + int((p_hi - p_lo) * max(0, min(100, sub_pct)) / 100.0)
            progress_callback(f"阶段 2/3 · {msg}", mapped)

    t_colmap_start = time.perf_counter()
    camera_solution = solve_background_camera(
        video, actor_boxes, optical, intrinsics, fps,
        auto_gravity_align=auto_gravity_align,
        camera_mode=camera_mode,
        progress_callback=_colmap_progress if progress_callback else None,
        cancel_event=cancel_event,
        isolate_subprocess=isolate_colmap_subprocess,
    )
    colmap_duration_ms = round((time.perf_counter() - t_colmap_start) * 1000.0, 2)
    camera_solution.quality["stage_timings"] = {
        "cache_load_duration_ms": load_duration_ms,
        "colmap_duration_ms": colmap_duration_ms,
    }
    camera_orientations = camera_solution.optical_to_world
    camera_centers = camera_solution.centers
    rotations = np.stack(rotations)
    rotations[:, :, 0] = camera_orientations[:, None] @ rotations[:, :, 0]
    people = rotations.shape[1]
    quats = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_quat().reshape(frames, people, 22, 4)
    signs = np.where((quats[1:] * quats[:-1]).sum(axis=-1) < 0, -1, 1)
    quats[1:] *= np.cumprod(signs, axis=0)[..., None]
    quats = gaussian_filter1d(quats, sigma=1.15, axis=0, mode="nearest")
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
    quats = quats[..., [3, 0, 1, 2]]

    # Transform before smoothing so camera motion is removed from the pose estimates.
    world = np.einsum("fij,fapj->fapi", camera_orientations, optical) + camera_centers[:, None, None, :]
    world = gaussian_filter1d(
        median_filter(world, size=(3, 1, 1, 1), mode="nearest"),
        sigma=1.0, axis=0, mode="nearest",
    )
    if camera_solution.quality.get("method") in {"static_tripod", "tripod_pure_rotation"}:
        world, stab_info = stabilize_static_camera_motion(world, camera_centers, fps)
        camera_solution.quality["static_stabilization"] = stab_info

    # Use observed joints for preview. Interpolate the spine landmarks that BODY_25 omits.
    world_24 = world[..., [8, 12, 9, 8, 13, 10, 8, 14, 11, 8, 19, 22, 1, 5, 2, 0, 5, 2, 6, 3, 7, 4, 7, 4], :]
    pelvis, neck = world[..., 8, :], world[..., 1, :]
    for index, fraction in ((3, 0.25), (6, 0.5), (9, 0.75)):
        world_24[..., index, :] = pelvis + fraction * (neck - pelvis)

    # Estimate [L_Heel, L_Toe, R_Heel, R_Toe] ground contact from gravity-aligned BODY_25 landmarks.
    foot_landmarks = world[..., [21, 19, 24, 22], :]
    if frames > 1:
        foot_speed = np.linalg.norm(np.gradient(foot_landmarks, axis=0), axis=-1) * fps
    else:
        foot_speed = np.zeros(foot_landmarks.shape[:3], dtype=float)
    foot_contacts = (foot_landmarks[..., 2] < 0.12) & (foot_speed < 0.45)

    actors = []
    for person in range(people):
        actor_frames = [
            SkeletonFramePose(
                frame_index=i,
                root_translation=pelvis[i, person].tolist(),
                joint_positions_world=world_24[i, person].tolist(),
                joint_rotations_quat=quats[i, person].tolist() + [[1.0, 0.0, 0.0, 0.0]] * 2,
                foot_contact=[bool(v) for v in foot_contacts[i, person]],
            )
            for i in range(frames)
        ]
        actors.append(CharacterActorTrack(actor_id=f"Actor_{person + 1:02d}", track_index=person, frames=actor_frames))

    blender_rotations = camera_orientations @ OPTICAL_TO_BLENDER_CAMERA
    blender_eulers = Rotation.from_matrix(blender_rotations).as_euler("xyz")
    camera_matrices = np.tile(np.eye(4), (frames, 1, 1))
    camera_matrices[:, :3, :3] = blender_rotations
    camera_matrices[:, :3, 3] = camera_centers
    camera = CameraTrackContract(
        fps=fps, width=width, height=height, focal_length_mm=float(intrinsics[0][0, 0]) * 36 / width,
        frames=[
            CameraFramePose(i, camera_centers[i].tolist(), blender_eulers[i].tolist(), camera_matrices[i].tolist(), k.tolist())
            for i, k in enumerate(intrinsics)
        ],
        reconstruction=camera_solution.quality,
    )
    pose = CharacterPoseContract(
        skeleton_standard="SMPL-X_BODY_22",
        capture_mode="single" if people == 1 else "multi",
        pose_engine=PoseEngineType.PROMPTHMR.value,
        actor_count=people,
        joint_names=list(SMPL_24_JOINTS),
        parent_indices=list(SMPL_24_PARENTS),
        fps=fps,
        frames=actors[0].frames,
        actors=actors,
        rotation_space="smplx_local_world_root",
    )
    return VideoMetadataContract(str(video.resolve()), width, height, fps, frames, frames / fps), camera, pose
