"""CPU-only temporal filtering and contact IK for gravity-aligned PromptHMR tracks.

Time is axis zero. Positions are BODY_25 in metres, rotations are local
SMPL-X xyzw quaternions with a world-space root.
"""

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation


FOOT_POINTS = [21, 19, 24, 22]  # contract order: left heel/toe, right heel/toe
# BODY_25 hip, knee, ankle, big toe, small toe, heel
LEGS = ((12, 13, 14, 19, 20, 21), (9, 10, 11, 22, 23, 24))


def _alpha(cutoff, fps):
    rate = 2 * np.pi * cutoff
    return rate / (rate + fps)


def one_euro_filter_nd(values, fps, min_cutoff, beta, d_cutoff, bidirectional=True):
    """Apply a speed-adaptive low-pass along time, optionally averaging both passes."""
    values = np.asarray(values, dtype=float)
    if len(values) < 3 or fps <= 0:
        return values.copy()
    derivative_alpha = _alpha(d_cutoff, fps)

    def run(samples):
        result = samples.copy()
        derivative = np.zeros_like(samples[0])
        for i in range(1, len(samples)):
            speed = (samples[i] - samples[i - 1]) * fps
            derivative += derivative_alpha * (speed - derivative)
            alpha = _alpha(min_cutoff + beta * np.abs(derivative), fps)
            result[i] = result[i - 1] + alpha * (samples[i] - result[i - 1])
        return result

    forward = run(values)
    return (forward + run(values[::-1])[::-1]) / 2 if bidirectional else forward


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _continuous(q):
    q = _unit(q)
    dots = np.sum(q[:-1] * q[1:], axis=-1, keepdims=True)
    q[1:] *= np.cumprod(np.where(dots < 0, -1, 1), axis=0)
    return q


def _slerp(a, b, t):
    dot = (a * b).sum(axis=-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    theta = np.arccos(np.clip(abs(dot), 0, 1))
    # sinc form of sin(t*theta)/sin(theta) includes the identical-pose limit.
    def weight(fraction):
        return fraction * np.sinc(fraction * theta / np.pi) / np.sinc(theta / np.pi)
    return _unit(weight(1 - t) * a + weight(t) * b)


def one_euro_filter_quaternions(quats_xyzw, fps, min_cutoff, beta, d_cutoff):
    """Filter independent rotation tracks using shortest-arc spherical interpolation."""
    q = _continuous(np.asarray(quats_xyzw, dtype=float))
    if len(q) < 3 or fps <= 0:
        return q
    derivative_alpha = _alpha(d_cutoff, fps)

    def run(samples):
        result = samples.copy()
        speed = np.zeros_like(samples[0, ..., :1])
        for i in range(1, len(samples)):
            dot = (result[i - 1] * samples[i]).sum(axis=-1, keepdims=True)
            angular_speed = 2 * fps * np.arccos(np.clip(abs(dot), 0, 1))
            speed += derivative_alpha * (angular_speed - speed)
            result[i] = _slerp(result[i - 1], samples[i], _alpha(min_cutoff + beta * speed, fps))
        return result

    return _continuous(_slerp(run(q), run(q[::-1])[::-1], 0.5))


def _despike(values):
    result = values.copy()
    midpoint = (values[:-2] + values[2:]) / 2
    dev = np.linalg.norm(values[1:-1] - midpoint, axis=-1)
    if len(dev):
        typical = median_filter(dev, size=(7,) + (1,) * (dev.ndim - 1), mode="reflect")
        # A single spike also perturbs both adjacent midpoint estimates.
        peak = np.ones_like(dev, dtype=bool)
        peak[1:] &= dev[1:] > dev[:-1]
        peak[:-1] &= dev[:-1] > dev[1:]
        replace = peak & (dev > np.maximum(0.08, 3.5 * typical))
        result[1:-1] = np.where(replace[..., None], midpoint, values[1:-1])
    return result


def _runs(mask):
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return list(zip(edges[::2], edges[1::2]))


def detect_foot_contacts(world, fps, visible_foot_mask=None, *, z_enter=0.10, z_exit=0.16,
                         v_enter=0.28, v_exit=0.48, vz_enter=0.38, vz_exit=0.55,
                         max_gap=None, min_run=None):
    """Return four contact bits, [actor][side] half-open runs, and cosine weights."""
    feet = np.asarray(world)[..., FOOT_POINTS, :]
    frames, actors = feet.shape[:2]
    velocities = np.gradient(feet, axis=0) * fps if frames > 1 else np.zeros_like(feet)
    speed = np.linalg.norm(velocities[..., :2], axis=-1)
    vz = abs(velocities[..., 2])
    z = feet[..., 2]
    enter = (z <= z_enter) & (speed <= v_enter) & (vz <= vz_enter)
    stay = (z <= z_exit) & (speed <= v_exit) & (vz <= vz_exit)
    max_gap = min(2, max(1, round(fps / 15))) if max_gap is None else max_gap
    min_run = max(3, round(fps / 10)) if min_run is None else min_run
    contacts = np.zeros_like(enter)
    weights = np.zeros((frames, actors, 2))
    intervals = [[[], []] for _ in range(actors)]
    for actor in range(actors):
        if not frames or np.percentile(z[:, actor], 10) > 0.25:
            continue
        if visible_foot_mask is not None and np.mean(visible_foot_mask[:, actor]) < 0.15:
            continue
        for point in range(4):
            mask = contacts[:, actor, point]
            for start, end in _runs(stay[:, actor, point]):
                mask[start:end] = enter[start:end, actor, point].any()
            for start, end in _runs(~mask):
                if start > 0 and end < frames and end - start <= max_gap:
                    mask[start:end] = True
            for start, end in _runs(mask):
                if end - start < min_run:
                    mask[start:end] = False
        for side in range(2):
            runs = _runs(contacts[:, actor, side * 2:side * 2 + 2].any(axis=-1))
            intervals[actor][side] = runs
            for start, end in runs:
                ramp = min(5, max(3, round(fps * 0.10)), (end - start + 1) // 2)
                index = np.arange(end - start)
                phase = np.minimum(index + 1, end - start - index) / ramp
                weights[start:end, actor, side] = 0.5 - 0.5 * np.cos(np.pi * np.minimum(phase, 1))
    return contacts, intervals, weights


def _mean_valid(values):
    values = np.asarray(values)
    valid = values[np.isfinite(values)]
    return float(valid.mean()) if valid.size else 0.0


def compute_motion_quality_metrics(world, foot_contacts, fps):
    """Score adjacent contact pairs and maximum excursion from each touchdown."""
    world = np.asarray(world, dtype=float)
    feet = world[..., FOOT_POINTS, :]
    contact = np.asarray(foot_contacts, dtype=bool)
    step_mm = 1000 * np.linalg.norm(np.diff(feet[..., :2], axis=0), axis=-1)
    sliding = step_mm[contact[1:] & contact[:-1]]
    sliding = sliding[np.isfinite(sliding)]
    drifts = []
    for a in range(world.shape[1]):
        for p in range(4):
            for start, end in _runs(contact[:, a, p]):
                xy = feet[start:end, a, p, :2]
                xy = xy[np.isfinite(xy).all(axis=-1)]
                if len(xy):
                    drifts.append(1000 * np.linalg.norm(xy - xy[0], axis=-1).max())
    penetration = -1000 * feet[..., 2][feet[..., 2] < 0]
    bone_std = []
    for hip, knee, ankle, *_ in LEGS:
        for a, b in ((hip, knee), (knee, ankle)):
            lengths = np.linalg.norm(world[..., a, :] - world[..., b, :], axis=-1)
            for track in lengths.T:
                valid = track[np.isfinite(track)]
                if valid.size:
                    bone_std.append(valid.std())
    return {
        "jitter_10mps3": _mean_valid(np.linalg.norm(np.diff(world, n=3, axis=0), axis=-1)) * fps**3 / 10,
        "mean_accel_mps2": _mean_valid(np.linalg.norm(np.diff(world, n=2, axis=0), axis=-1)) * fps**2,
        "foot_sliding_mean_mm": _mean_valid(sliding),
        "foot_sliding_gt2cm_ratio": _mean_valid(sliding > 20),
        "stance_drift_mean_mm": _mean_valid(drifts),
        "ground_penetration_mean_mm": _mean_valid(penetration),
        "ground_penetration_max_mm": float(penetration.max(initial=0)),
        "leg_bone_length_std_mm": 1000 * _mean_valid(bone_std),
    }


def _perpendicular(direction, reference):
    return reference - (reference * direction).sum(axis=-1, keepdims=True) * direction


def _stable_perpendicular(direction, reference):
    perp = _perpendicular(direction, reference)
    basis = np.eye(3)[np.argmin(abs(direction), axis=-1)]
    return _unit(np.where(np.linalg.norm(perp, axis=-1, keepdims=True) > 1e-8,
                          perp, _perpendicular(direction, basis)))


def _swing(old, new):
    a, b = _unit(old), _unit(new)
    cross = np.cross(a, b)
    dot = np.clip((a * b).sum(axis=-1), -1, 1)
    axis = _stable_perpendicular(a, cross)
    angle = np.arctan2(np.linalg.norm(cross, axis=-1), dot)
    return Rotation.from_rotvec(axis * angle[:, None])


def _solve_stance_leg(points, rotations, side, delta, root_delta, weight):
    """Solve reachable ankles before knees, preserving lengths and world foot rotation."""
    hip, knee, ankle, toe, small_toe, heel = LEGS[side]
    thigh = points[:, knee] - points[:, hip]
    shin = points[:, ankle] - points[:, knee]
    l1 = np.linalg.norm(thigh, axis=-1)
    l2 = np.linalg.norm(shin, axis=-1)
    # Blend the target before solving so boundary frames also preserve segment lengths.
    target = points[:, ankle] + weight[:, None] * (delta - root_delta)
    sole = np.min(points[:, [ankle, toe, small_toe, heel], 2], axis=1)
    floor = points[:, ankle, 2] - sole
    target[:, 2] = np.maximum(target[:, 2], floor)
    chord = target - points[:, hip]
    direction = _unit(chord)
    direction[np.linalg.norm(chord, axis=-1) < 1e-9] = [0, 0, -1]
    near = abs(l1 - l2)
    far = np.maximum(near, 0.992 * (l1 + l2))
    dist = np.clip(np.linalg.norm(chord, axis=-1), np.minimum(near + 0.02, far), far)
    # Intersect the reach sphere with the ground half-space, even for folded legs.
    min_cos = np.clip((floor - points[:, hip, 2]) / np.maximum(dist, 1e-12), -1, 1)
    lift = direction[:, 2] < min_cos
    horizontal = _unit(direction[:, :2])
    horizontal[np.linalg.norm(horizontal, axis=-1) < 0.5] = [0, 1]
    direction[lift, :2] = horizontal[lift] * np.sqrt(1 - min_cos[lift, None]**2)
    direction[lift, 2] = min_cos[lift]
    ankle_new = points[:, hip] + direction * dist[:, None]
    # Transport the old knee plane; pelvis lateral axis supplies a forward pole at extension.
    pole = _perpendicular(_unit(thigh + shin), thigh)
    forward = np.cross(points[:, 12] - points[:, 9], [0, 0, 1])
    pole = np.where(np.linalg.norm(pole, axis=-1, keepdims=True) > 0.005, pole, forward)
    bend = _stable_perpendicular(direction, pole)
    along = (l1*l1 - l2*l2 + dist*dist) / np.maximum(2 * dist, 1e-12)
    thigh_new = along[:, None] * direction + np.sqrt(np.maximum(0, l1*l1 - along*along))[:, None] * bend
    knee_new = points[:, hip] + thigh_new

    # Localize world swings through the updated parent, then undo their net
    # effect at the ankle. This works for nonidentity pelvis and twisted legs.
    root = Rotation.from_quat(rotations[:, 0])
    hi, kn, an = 1 + side, 4 + side, 7 + side
    hip_world = root * Rotation.from_quat(rotations[:, hi])
    knee_world = hip_world * Rotation.from_quat(rotations[:, kn])
    foot_world = knee_world * Rotation.from_quat(rotations[:, an])
    thigh_swing = _swing(thigh, thigh_new)
    hip_new = thigh_swing * hip_world
    shin_swing = _swing(thigh_swing.apply(shin), ankle_new - knee_new)
    knee_rot = shin_swing * thigh_swing * knee_world
    rotations[:, hi] = (root.inv() * hip_new).as_quat()
    rotations[:, kn] = (hip_new.inv() * knee_rot).as_quat()
    rotations[:, an] = (knee_rot.inv() * foot_world).as_quat()
    shift = ankle_new - points[:, ankle]
    points[:, [ankle, toe, small_toe, heel]] += shift[:, None]
    points[:, knee] = knee_new


def cleanup_foot_sliding_and_leg_ik(world, quats_xyzw, intervals, stance_weights, fps, sole_z_ref=0.015,
                                   visible_foot_mask=None):
    out = world.copy()
    quats = quats_xyzw.copy()
    deltas = np.zeros((*stance_weights.shape, 3))
    for a, legs in enumerate(intervals):
        for side, runs in enumerate(legs):
            _, _, _, toe, _, heel = LEGS[side]
            for start, end in runs:
                feet = world[start:end, a][:, [heel, toe]]
                xy = feet[..., :2].mean(axis=1)
                delta = deltas[start:end, a, side]
                delta[:, :2] = np.clip(np.median(xy, axis=0) - xy, -0.14, 0.14)
                delta[:, 2] = np.clip(sole_z_ref - feet[..., 2].min(axis=1), -0.08, 0.08)
    root_delta = (deltas * stance_weights[..., None]).sum(axis=2)
    root_delta /= np.maximum(stance_weights.sum(axis=2, keepdims=True), 1)
    root_delta = one_euro_filter_nd(root_delta, fps, 4.0, 0.15, 1.0)
    # Fast swing/impact samples can already be below the floor before a stance
    # begins. Lift the skeleton together, preserving the swing and its lengths.
    # The stance solve below consumes the lift as part of its ankle residual.
    sole_z = world[..., [14, 19, 20, 21, 11, 22, 23, 24], 2].min(axis=-1)
    eligible = np.percentile(sole_z, 10, axis=0) <= 0.25
    if visible_foot_mask is not None:
        eligible &= np.mean(visible_foot_mask, axis=(0, 2)) >= 0.15
    # One nanometre of clearance survives floating-point translation roundoff.
    root_delta[..., 2] += eligible * np.maximum(0, 1e-9 - sole_z - root_delta[..., 2])
    out += root_delta[:, :, None]
    for a, legs in enumerate(intervals):
        for side, runs in enumerate(legs):
            for start, end in runs:
                t = slice(start, end)
                _solve_stance_leg(out[t, a], quats[t, a], side, deltas[t, a, side],
                                  root_delta[t, a], stance_weights[t, a, side])
    return out, _continuous(quats)


def _foot_visibility(optical, intrinsics, image_size):
    k = np.broadcast_to(intrinsics, (len(optical), 3, 3))
    feet = optical[..., FOOT_POINTS, :]
    projected = np.einsum("fij,fapj->fapi", k, feet)
    xy = projected[..., :2] / np.maximum(projected[..., 2:], 1e-9)
    size = image_size if image_size is not None else 2 * k[:, None, None, :2, 2]
    return (feet[..., 2] > 0) & np.all((xy >= 0) & (xy < size), axis=-1)


def stabilize_prompthmr_motion(world, quats_xyzw, camera_centers, fps, *, camera_method,
                              intrinsics=None, optical_joints=None, optical_to_world=None, image_size=None):
    """Return world joints, local xyzw rotations, four contacts, and paired metrics."""
    world = np.asarray(world, dtype=float)
    centers = np.asarray(camera_centers, dtype=float)
    visible = None
    if intrinsics is not None:
        if optical_joints is None and optical_to_world is not None:
            optical_joints = np.einsum("fji,fapj->fapi", optical_to_world, world - centers[:, None, None])
        if optical_joints is not None:
            visible = _foot_visibility(np.asarray(optical_joints), intrinsics, image_size)
    applied = len(world) >= 3 and fps > 0 and world.shape[1] > 0
    out = world.copy()
    quats = one_euro_filter_quaternions(quats_xyzw, fps, 1.5, 0.45, 1.0)
    depth_rms = 0.0
    if applied:
        clean = _despike(world)
        pelvis = clean[..., 8:9, :]
        out = one_euro_filter_nd(clean - pelvis, fps, 1.5, 1.2, 1.0)
        out += one_euro_filter_nd(pelvis, fps, 1.6, 0.8, 1.0)
        # Independent position filtering can shorten moving segments. Project
        # their directions back onto each actor's robust observed bone lengths.
        for hip, knee, ankle, *foot in LEGS:
            thigh = out[..., knee, :] - out[..., hip, :]
            shin = out[..., ankle, :] - out[..., knee, :]
            for vector, parent, child in ((thigh, hip, knee), (shin, knee, ankle)):
                lengths = np.linalg.norm(clean[..., child, :] - clean[..., parent, :], axis=-1)
                target = out[..., parent, :] + _unit(vector) * np.median(lengths, axis=0)[:, None]
                if child == ankle:
                    out[..., foot, :] += (target - out[..., ankle, :])[:, :, None]
                out[..., child, :] = target
        ray = out[..., 8, :] - centers[:, None]
        depth = np.linalg.norm(ray, axis=-1, keepdims=True)
        static = camera_method in {"static_tripod", "tripod_pure_rotation"}
        cutoff, beta, limit = (1.0, 0.03, 0.10) if static else (1.6, 0.08, 0.06)
        correction = one_euro_filter_nd(_despike(depth), fps, cutoff, beta, 1.0) - depth
        correction = np.clip(correction, -limit, limit)
        out += (_unit(ray) * correction)[:, :, None]
        depth_rms = float(np.sqrt(np.mean(correction**2)) * 1000)
    contacts, intervals, weights = detect_foot_contacts(out, fps, visible)
    if applied:
        out, quats = cleanup_foot_sliding_and_leg_ik(out, quats, intervals, weights, fps,
                                                    visible_foot_mask=visible)
    # Evaluate the same support samples on both trajectories. Redetecting on
    # the noisy baseline would discard precisely the fast slips being measured.
    telemetry = {
        "applied": applied, "camera_method": camera_method,
        "raw_metrics": compute_motion_quality_metrics(world, contacts, fps),
        "stabilized_metrics": compute_motion_quality_metrics(out, contacts, fps),
        "foot_lock_frames": int(contacts.any(axis=-1).sum()),
        "leg_ik_frames": int((weights > 0).sum()) if applied else 0,
        "depth_jitter_rms_mm": depth_rms,
    }
    return out, quats, contacts, telemetry
