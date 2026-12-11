"""Track deduplication, local-window ID-switch stitching, and short-gap repair for person tracking."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def smooth_track_boxes(repaired_detections, track_ids, fps, frame_width=None, frame_height=None, *,
                       image_size=None, enabled=True, center_cutoff=1.8, center_beta=0.05, size_cutoff=1.2,
                       size_beta=0.02, d_cutoff=1.0):
    """Filter center and extent per continuous track without filling missing detections."""
    from scipy.ndimage import median_filter
    from .motion_stabilizer import one_euro_filter_nd

    result = [{tid: np.array(box, copy=True) for tid, box in frame.items()} for frame in repaired_detections]
    report = {"applied": False, "center_rms_change_px": 0.0, "size_rms_change_px": 0.0}
    if not enabled or len(result) < 5 or fps <= 0:
        return result, report
    if image_size is not None:
        frame_width, frame_height = image_size
    bounds = np.array([np.inf if x is None else x for x in (frame_width, frame_height)])
    if np.any(bounds < 4):
        raise ValueError("Image dimensions must accommodate a four-pixel box")

    def filtered(values, cutoff, beta):
        clean = median_filter(values, size=(3, 1), mode="nearest")
        return one_euro_filter_nd(clean, fps, cutoff, beta, d_cutoff)

    diffs = []
    for tid in track_ids:
        indices = np.array([i for i, frame in enumerate(result) if tid in frame], dtype=int)
        for run in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            if len(run) < 5:
                continue
            boxes = np.stack([result[i][tid] for i in run]).astype(float)
            for column in boxes.T:
                ok = np.isfinite(column)
                if not ok.all():
                    column[:] = np.interp(run, run[ok], column[ok]) if ok.any() else 0
            center = (boxes[:, :2] + boxes[:, 2:]) / 2
            extent = boxes[:, 2:] - boxes[:, :2]
            size = np.clip(filtered(extent, size_cutoff, size_beta), 4, bounds)
            lower = np.clip(filtered(center, center_cutoff, center_beta) - size / 2,
                            np.where(np.isfinite(bounds), 0.0, -np.inf), bounds - size)
            output = np.column_stack((lower, lower + size)).astype(np.float32)
            for i, box in zip(run, output):
                result[i][tid] = box
            diffs.append(np.column_stack((lower + size / 2 - center, size - extent)))
    if diffs:
        changes = np.concatenate(diffs)
        report.update(applied=True, center_rms_change_px=float(np.sqrt(np.mean(changes[:, :2]**2))),
                      size_rms_change_px=float(np.sqrt(np.mean(changes[:, 2:]**2))))
    return result, report


def stabilize_sequence_betas(predictions):
    """Lock each actor's shape from finite inferred samples before densification."""
    items = predictions.items() if isinstance(predictions, dict) else enumerate(predictions)
    result = predictions.copy()
    valid = [(key, pred) for key, pred in items if pred is not None and "betas" in pred]
    report = {"applied": False, "mean_l2_offset": 0.0, "max_l2_offset": 0.0}
    if not valid:
        return result, report
    samples = np.stack([pred["betas"] for _, pred in valid])
    finite = np.isfinite(samples)
    median = np.ma.median(np.ma.array(samples, mask=~finite), axis=0).filled(0)
    offsets = np.linalg.norm(np.where(finite, samples - median, 0), axis=-1)[finite.any(axis=-1)]
    for key, pred in valid:
        result[key] = {**pred, "betas": median.astype(np.result_type(samples.dtype, np.float32), copy=True)}
    report.update(applied=True, mean_l2_offset=float(offsets.mean()) if offsets.size else 0.0,
                  max_l2_offset=float(offsets.max(initial=0)))
    return result, report


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-6 else 0.0


def box_containment(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, float(y2 - y1))
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    min_area = min(area_a, area_b)
    return float(inter / min_area) if min_area > 1e-6 else 0.0


def hist_similarity(h1: np.ndarray | None, h2: np.ndarray | None) -> float:
    """Return Bhattacharyya coefficient in [0, 1] (1 = identical appearance)."""
    if h1 is None or h2 is None:
        return 0.75
    a = np.asarray(h1, dtype=np.float64).ravel()
    b = np.asarray(h2, dtype=np.float64).ravel()
    if a.size != b.size or a.size == 0:
        return 0.75
    sa, sb = float(a.sum()), float(b.sum())
    if sa <= 1e-9 or sb <= 1e-9:
        return 0.75
    a = a / sa
    b = b / sb
    return float(np.clip(np.sum(np.sqrt(np.maximum(0.0, a * b))), 0.0, 1.0))


def _box_center_size(box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    w = max(1.0, float(box[2] - box[0]))
    h = max(1.0, float(box[3] - box[1]))
    return np.array([cx, cy], dtype=np.float64), np.array([w, h], dtype=np.float64)


def _mean_hist(hists: dict[int, np.ndarray], frames: list[int]) -> np.ndarray | None:
    arrs = [hists[f] for f in frames if f in hists and hists[f] is not None]
    if not arrs:
        return None
    mean = np.mean(np.stack(arrs, axis=0), axis=0)
    total = float(mean.sum())
    return (mean / total) if total > 1e-9 else None


def _extrapolate_box(
    boxes: dict[int, np.ndarray],
    anchor_frames: list[int],
    target_frame: int,
    direction: int,
) -> np.ndarray:
    """Predict box at target_frame using up to 4 neighboring anchor frames."""
    if len(anchor_frames) == 1:
        return boxes[anchor_frames[0]].copy()
    # direction = +1 uses tail frames (ascending), direction = -1 uses head frames (ascending)
    f0 = anchor_frames[0]
    f1 = anchor_frames[-1]
    dt_span = max(1, f1 - f0)
    vel = (boxes[f1] - boxes[f0]) / float(dt_span)
    # Damp velocity slightly to avoid overshoot across rapid turns
    ref_frame = f1 if direction > 0 else f0
    dt = target_frame - ref_frame
    damped_dt = math.copysign(min(abs(dt), 4.0) + 0.35 * max(0.0, abs(dt) - 4.0), dt)
    pred = boxes[ref_frame] + vel * damped_dt
    # Keep box width/height positive
    if pred[2] <= pred[0] + 4.0 or pred[3] <= pred[1] + 4.0:
        return boxes[ref_frame].copy()
    return pred


def _fragment_pair_score(
    frag_a: dict[str, Any],
    frag_b: dict[str, Any],
    *,
    local_window: int = 4,
    max_overlap_frames: int = 24,
    max_gap_frames: int = 12,
) -> tuple[float, str] | None:
    """Evaluate whether frag_b is a continuation of frag_a after an ID switch.

    Returns `(score, reason)` where higher is better, or `None` if incompatible.
    """
    frames_a: list[int] = sorted(frag_a["boxes"].keys())
    frames_b: list[int] = sorted(frag_b["boxes"].keys())
    if not frames_a or not frames_b:
        return None

    start_a, end_a = frames_a[0], frames_a[-1]
    start_b, end_b = frames_b[0], frames_b[-1]

    # frag_b must extend strictly past frag_a, and frag_a must start before frag_b
    if not (start_a < start_b and end_a < end_b):
        return None

    gap = start_b - end_a - 1

    # Case 1: Overlapping handoff (e.g., duplicate box spawns new ID while old ID fades out)
    if gap < 0:
        shared = sorted(set(frames_a).intersection(frames_b))
        overlap_span = end_a - start_b + 1
        if overlap_span > max_overlap_frames:
            return None
        ious = [box_iou(frag_a["boxes"][f], frag_b["boxes"][f]) for f in shared]
        conts = [box_containment(frag_a["boxes"][f], frag_b["boxes"][f]) for f in shared]

        # Also inspect the 3-4 frames right before B starts and right after A ends
        tail_a = [f for f in frames_a if f <= end_a][-local_window:]
        head_b = [f for f in frames_b if f >= start_b][:local_window]
        # Prefer clean non-overlapping anchors if available
        pre_a = [f for f in frames_a if f < start_b][-local_window:] or tail_a
        post_b = [f for f in frames_b if f > end_a][:local_window] or head_b

        pred_at_post = _extrapolate_box(frag_a["boxes"], pre_a, post_b[0], direction=+1)
        actual_post = frag_b["boxes"][post_b[0]]
        boundary_iou = box_iou(pred_at_post, actual_post)
        c_pred, s_pred = _box_center_size(pred_at_post)
        c_act, s_act = _box_center_size(actual_post)
        scale_ref = max(float(s_pred[0]), float(s_pred[1]), float(s_act[0]), float(s_act[1]), 1.0)
        norm_dist = float(np.linalg.norm(c_pred - c_act) / scale_ref)
        size_ratio = min(s_pred[0] * s_pred[1], s_act[0] * s_act[1]) / max(s_pred[0] * s_pred[1], s_act[0] * s_act[1], 1.0)

        med_iou = float(np.median(ious)) if ious else boundary_iou
        med_cont = float(np.median(conts)) if conts else boundary_iou
        h_sim = hist_similarity(_mean_hist(frag_a["hists"], pre_a), _mean_hist(frag_b["hists"], post_b))

        spatial_ok = (med_iou >= 0.32) or (med_cont >= 0.62) or (boundary_iou >= 0.30 and norm_dist <= 0.45)
        if not spatial_ok or size_ratio < 0.45 or h_sim < 0.50:
            return None

        score = 1.6 * max(med_iou, boundary_iou) + 0.6 * med_cont + 0.8 * h_sim + 0.4 * size_ratio - 0.5 * norm_dist
        return (score, f"overlap_handoff(frames={start_b}..{end_a}, iou={med_iou:.2f}, hist={h_sim:.2f})")

    # Case 2: Disjoint short-gap switch (0 <= gap <= max_gap_frames)
    if gap > max_gap_frames:
        return None

    tail_a = frames_a[-local_window:]
    head_b = frames_b[:local_window]
    mid_frame = int(round(0.5 * (end_a + start_b)))
    pred_a = _extrapolate_box(frag_a["boxes"], tail_a, start_b, direction=+1)
    pred_b = _extrapolate_box(frag_b["boxes"], head_b, end_a, direction=-1)
    actual_b = frag_b["boxes"][start_b]
    actual_a = frag_a["boxes"][end_a]

    iou_fwd = box_iou(pred_a, actual_b)
    iou_bwd = box_iou(pred_b, actual_a)
    best_iou = max(iou_fwd, iou_bwd)

    c_pa, s_pa = _box_center_size(pred_a)
    c_ab, s_ab = _box_center_size(actual_b)
    scale_ref = max(float(s_pa[0]), float(s_pa[1]), float(s_ab[0]), float(s_ab[1]), 1.0)
    norm_dist = float(np.linalg.norm(c_pa - c_ab) / scale_ref)
    size_ratio = min(s_pa[0] * s_pa[1], s_ab[0] * s_ab[1]) / max(s_pa[0] * s_pa[1], s_ab[0] * s_ab[1], 1.0)

    h_sim = hist_similarity(_mean_hist(frag_a["hists"], tail_a), _mean_hist(frag_b["hists"], head_b))
    _ = mid_frame

    # Allow slightly larger spatial tolerance if appearance matches very strongly over a multi-frame gap
    max_dist = 0.42 + 0.04 * gap
    if size_ratio < 0.50 or h_sim < 0.55:
        return None
    if best_iou < 0.22 and norm_dist > max_dist:
        return None

    score = 1.4 * best_iou + 0.9 * h_sim + 0.4 * size_ratio - 0.8 * norm_dist - 0.03 * gap
    return (score, f"gap_bridge(frames={end_a}->{start_b}, gap={gap}, iou={best_iou:.2f}, hist={h_sim:.2f})")


def _fill_track_gaps(
    boxes: dict[int, np.ndarray],
    total_frames: int,
    *,
    max_internal_gap: int = 12,
    max_edge_pad: int = 6,
) -> tuple[dict[int, np.ndarray] | None, int]:
    """Interpolate short internal gaps and minor boundary gaps; return None if track isn't continuous."""
    present = sorted(boxes.keys())
    if not present:
        return None, 0

    first_f, last_f = present[0], present[-1]
    if first_f > max_edge_pad or (total_frames - 1 - last_f) > max_edge_pad:
        return None, 0

    filled: dict[int, np.ndarray] = {f: boxes[f].copy() for f in present}
    repaired_frames = 0

    # Internal gaps
    for idx in range(len(present) - 1):
        a = present[idx]
        b = present[idx + 1]
        gap = b - a - 1
        if gap <= 0:
            continue
        if gap > max_internal_gap:
            return None, 0
        box_a = boxes[a]
        box_b = boxes[b]
        for f in range(a + 1, b):
            alpha = (f - a) / float(b - a)
            filled[f] = (1.0 - alpha) * box_a + alpha * box_b
            repaired_frames += 1

    # Edge padding (only for tiny <= max_edge_pad start/end fade-ins)
    for f in range(0, first_f):
        filled[f] = boxes[first_f].copy()
        repaired_frames += 1
    for f in range(last_f + 1, total_frames):
        filled[f] = boxes[last_f].copy()
        repaired_frames += 1

    if len(filled) != total_frames:
        return None, 0
    return filled, repaired_frames


def stitch_person_tracks(
    detections: list[dict[int, np.ndarray]],
    *,
    confidences: list[dict[int, float]] | None = None,
    histograms: list[dict[int, np.ndarray]] | None = None,
    local_window: int = 4,
    max_gap_frames: int = 12,
    max_overlap_frames: int = 24,
    max_edge_pad: int = 6,
    max_people: int = 8,
) -> tuple[list[dict[int, np.ndarray]], list[int], dict[str, Any]]:
    """Stitch fragmented ByteTrack IDs using local neighbor frames and repair short gaps.

    Returns:
      - `repaired_detections`: per-frame dict mapping surviving `track_id -> xyxy box`
      - `persistent_ids`: sorted/ranked list of full-clip track IDs (largest screen area first)
      - `report`: diagnostic metadata describing any merges & interpolated frames
    """
    total_frames = len(detections)
    if total_frames == 0:
        return [], [], {"merges": [], "repaired_frames": {}, "raw_track_count": 0}

    # Build per-track fragments
    fragments: dict[int, dict[str, Any]] = {}
    for f_idx, frame_det in enumerate(detections):
        frame_conf = confidences[f_idx] if confidences and f_idx < len(confidences) else {}
        frame_hist = histograms[f_idx] if histograms and f_idx < len(histograms) else {}
        for tid, box in frame_det.items():
            frag = fragments.setdefault(
                int(tid),
                {"id": int(tid), "boxes": {}, "confs": {}, "hists": {}, "merged_from": [int(tid)]},
            )
            frag["boxes"][f_idx] = np.asarray(box, dtype=np.float64)
            frag["confs"][f_idx] = float(frame_conf.get(tid, 0.8))
            if tid in frame_hist and frame_hist[tid] is not None:
                frag["hists"][f_idx] = frame_hist[tid]

    raw_track_count = len(fragments)
    merges: list[dict[str, Any]] = []

    # Iteratively merge the highest-scoring compatible pair (greedy best-first)
    while len(fragments) > 1:
        best_pair: tuple[int, int] | None = None
        best_score = -1e9
        best_reason = ""

        ids_list = sorted(fragments.keys())
        for id_a in ids_list:
            frag_a = fragments[id_a]
            for id_b in ids_list:
                if id_a == id_b:
                    continue
                res = _fragment_pair_score(
                    frag_a,
                    fragments[id_b],
                    local_window=local_window,
                    max_overlap_frames=max_overlap_frames,
                    max_gap_frames=max_gap_frames,
                )
                if res is not None and res[0] > best_score:
                    best_score = res[0]
                    best_pair = (id_a, id_b)
                    best_reason = res[1]

        if best_pair is None:
            break

        id_a, id_b = best_pair
        frag_a = fragments[id_a]
        frag_b = fragments.pop(id_b)

        # Merge frag_b into frag_a; on overlap frames prefer higher confidence box
        for f_idx, box_b in frag_b["boxes"].items():
            conf_b = frag_b["confs"].get(f_idx, 0.8)
            if f_idx not in frag_a["boxes"] or conf_b > frag_a["confs"].get(f_idx, 0.0):
                frag_a["boxes"][f_idx] = box_b
                frag_a["confs"][f_idx] = conf_b
                if f_idx in frag_b["hists"]:
                    frag_a["hists"][f_idx] = frag_b["hists"][f_idx]
        frag_a["merged_from"].extend(frag_b["merged_from"])
        merges.append({
            "into_id": id_a,
            "from_id": id_b,
            "score": round(best_score, 3),
            "reason": best_reason,
        })

    # Repair short internal & edge gaps and filter to persistent full-clip tracks
    repaired_tracks: dict[int, dict[int, np.ndarray]] = {}
    repaired_counts: dict[int, int] = {}
    for tid, frag in fragments.items():
        filled, rep_cnt = _fill_track_gaps(
            frag["boxes"],
            total_frames,
            max_internal_gap=max_gap_frames,
            max_edge_pad=max_edge_pad,
        )
        if filled is not None:
            repaired_tracks[tid] = filled
            if rep_cnt > 0:
                repaired_counts[tid] = rep_cnt

    # Deduplicate any two surviving full tracks that actually shadow the same person (median IoU >= 0.6)
    surviving = sorted(
        repaired_tracks.keys(),
        key=lambda tid: -sum(
            float((repaired_tracks[tid][f][2] - repaired_tracks[tid][f][0]) * (repaired_tracks[tid][f][3] - repaired_tracks[tid][f][1]))
            for f in range(total_frames)
        ),
    )
    kept_ids: list[int] = []
    for tid in surviving:
        is_dup = False
        for k_id in kept_ids:
            sample_frames = range(0, total_frames, max(1, total_frames // 20))
            med_iou = float(np.median([box_iou(repaired_tracks[tid][f], repaired_tracks[k_id][f]) for f in sample_frames]))
            if med_iou >= 0.60:
                is_dup = True
                break
        if not is_dup:
            kept_ids.append(tid)
        if len(kept_ids) >= max_people:
            break

    repaired_detections: list[dict[int, np.ndarray]] = [
        {tid: repaired_tracks[tid][f].astype(np.float32) for tid in kept_ids}
        for f in range(total_frames)
    ]
    report = {
        "raw_track_count": raw_track_count,
        "surviving_track_ids": kept_ids,
        "merges": merges,
        "repaired_frames": {str(k): v for k, v in repaired_counts.items() if k in kept_ids},
    }
    return repaired_detections, kept_ids, report


def select_sparse_inference_frames(total_frames: int, keyframe_step: int, fps: float = 30.0) -> list[int]:
    """Select PromptHMR frames aligned with keyframe_step plus local velocity anchors for scale estimation."""
    if total_frames <= 0:
        return []
    step = max(1, int(keyframe_step))
    if step <= 1 or total_frames <= 24:
        return list(range(total_frames))

    selected: set[int] = {0, total_frames - 1}
    # Primary keyframes matching Blender keyframe_step
    for idx in range(0, total_frames, step):
        selected.add(idx)

    # For wide steps (>= 8), add a +span neighbor frame near each keyframe so local foot/torso
    # velocity over `span = max(2, round(fps / 6))` is directly measured by PromptHMR.
    if step >= 8:
        span = max(2, round(float(fps) / 6.0))
        if span < step:
            for idx in range(0, total_frames, step):
                neighbor = idx + span
                if neighbor < total_frames:
                    selected.add(neighbor)

    return sorted(selected)


def _rotmat_to_quat_xyzw(mats: np.ndarray) -> np.ndarray:
    """Vectorized 3x3 rotation matrix -> unit quaternion [x, y, z, w] using scipy if available."""
    from scipy.spatial.transform import Rotation

    shape = mats.shape[:-2]
    quats = Rotation.from_matrix(mats.reshape(-1, 3, 3)).as_quat()
    return quats.reshape(*shape, 4)


def _quat_xyzw_to_rotmat(quats: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    shape = quats.shape[:-1]
    mats = Rotation.from_quat(quats.reshape(-1, 4)).as_matrix()
    return mats.reshape(*shape, 3, 3)


def interpolate_sparse_predictions(
    sparse_preds: dict[int, dict[str, np.ndarray]],
    total_frames: int,
) -> list[dict[str, np.ndarray]]:
    """Fill non-inferred frames between sparse PromptHMR frames via SLERP (rotmat) and lerp (joints/betas/transl)."""
    inferred_indices = sorted(sparse_preds.keys())
    if not inferred_indices:
        raise ValueError("No PromptHMR frames were inferred")

    # Pre-convert inferred rotation matrices to unit quaternions once
    inferred_quats = {idx: _rotmat_to_quat_xyzw(sparse_preds[idx]["rotmat"]) for idx in inferred_indices}
    dense: list[dict[str, np.ndarray]] = [None] * total_frames  # type: ignore[list-item]

    for idx in inferred_indices:
        dense[idx] = sparse_preds[idx]

    # Clamp boundary frames if any (should already include 0 and total_frames - 1)
    first_i, last_i = inferred_indices[0], inferred_indices[-1]
    for f in range(0, first_i):
        dense[f] = {k: v.copy() for k, v in sparse_preds[first_i].items()}
    for f in range(last_i + 1, total_frames):
        dense[f] = {k: v.copy() for k, v in sparse_preds[last_i].items()}

    for seg in range(len(inferred_indices) - 1):
        a = inferred_indices[seg]
        b = inferred_indices[seg + 1]
        if b - a <= 1:
            continue
        pa = sparse_preds[a]
        pb = sparse_preds[b]
        qa = inferred_quats[a]
        qb = inferred_quats[b].copy()
        # Ensure shortest-arc hemisphere alignment per person & joint
        dots = np.sum(qa * qb, axis=-1, keepdims=True)
        qb = np.where(dots < 0.0, -qb, qb)
        cos_theta = np.clip(np.sum(qa * qb, axis=-1, keepdims=True), -1.0, 1.0)
        theta = np.arccos(cos_theta)
        sin_theta = np.sin(theta)
        nearly_linear = sin_theta < 1e-4

        for f in range(a + 1, b):
            alpha = (f - a) / float(b - a)
            w0 = np.where(nearly_linear, 1.0 - alpha, np.sin((1.0 - alpha) * theta) / np.where(nearly_linear, 1.0, sin_theta))
            w1 = np.where(nearly_linear, alpha, np.sin(alpha * theta) / np.where(nearly_linear, 1.0, sin_theta))
            qf = w0 * qa + w1 * qb
            qf = qf / np.maximum(np.linalg.norm(qf, axis=-1, keepdims=True), 1e-12)
            rotmat_f = _quat_xyzw_to_rotmat(qf).astype(np.float32)

            entry: dict[str, np.ndarray] = {
                "rotmat": rotmat_f,
                "betas": ((1.0 - alpha) * pa["betas"] + alpha * pb["betas"]).astype(np.float32),
                "transl": ((1.0 - alpha) * pa["transl"] + alpha * pb["transl"]).astype(np.float32),
                "body_joints": ((1.0 - alpha) * pa["body_joints"] + alpha * pb["body_joints"]).astype(np.float32),
                "intrinsic": pa["intrinsic"].copy(),
            }
            dense[f] = entry

    return dense
