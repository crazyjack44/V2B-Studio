"""Single-frame actor detection and reference-box to persistent-track assignment."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any
import unicodedata


class ActorDetectorUnavailable(RuntimeError):
    error_code = "ACTOR_DETECTOR_UNAVAILABLE"


class SelectedActorMatchError(ValueError):
    error_code = "SELECTED_ACTOR_NOT_TRACKED"


def normalize_selected_actors(raw: Any, *, max_actors: int = 8) -> list[dict] | None:
    if raw is None or raw == []:
        return None
    if not isinstance(raw, list) or not 1 <= len(raw) <= max_actors:
        raise ValueError(f"请点选 1 至 {max_actors} 位主角。")
    result = []
    ids = set()
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("点选主角参数无效。")
        cid, label = item.get("candidate_id"), item.get("label")
        ref, box, prompt = item.get("reference_frame"), item.get("bbox_xyxy"), item.get("prompt", "")
        if not all(isinstance(s, str) and s.strip() for s in (cid, label)) or cid in ids:
            raise ValueError("主角编号或标签无效，编号须唯一。")
        if type(ref) is not int or ref < 0:
            raise ValueError("主角参考帧须为非负整数。")
        if (not isinstance(box, (list, tuple)) or len(box) != 4 or
                not all(type(v) in (int, float) and math.isfinite(v) for v in box) or
                box[0] >= box[2] or box[1] >= box[3]):
            raise ValueError("主角检测框无效。")
        if (not isinstance(prompt, str) or len(prompt) > 160 or
                any(unicodedata.category(c) == "Cc" for c in prompt)):
            raise ValueError("单人提示词最多 160 个字符且不能含控制字符。")
        ids.add(cid)
        result.append(dict(candidate_id=cid, label=label, reference_frame=ref,
                           bbox_xyxy=list(map(float, box)), prompt=prompt.strip()))
    return result


def _match_score(a, b):
    aw, ah = a[2] - a[0], a[3] - a[1]
    bw, bh = b[2] - b[0], b[3] - b[1]
    if min(bw, bh) <= 0:
        return 0
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    iou = overlap / (aw * ah + bw * bh - overlap)
    dist = math.hypot(a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3]) / (2 * math.hypot(aw, ah))
    ratio = min(aw * ah, bw * bh) / max(aw * ah, bw * bh)
    return 0.65 * iou + 0.20 * ratio + 0.15 * max(0, 1 - dist) if iou >= .15 or dist <= .45 else 0


def match_selected_actors_to_tracks(stitched_detections, persistent_ids, selected_actors, *, search_radius=5):
    ids = list(persistent_ids)
    actors = normalize_selected_actors(selected_actors) or []
    scores = []
    for actor in actors:
        ref = actor["reference_frame"]
        nearby = sorted(range(max(0, ref - search_radius), min(len(stitched_detections), ref + search_radius + 1)),
                        key=lambda i: abs(i - ref))
        row = []
        for tid in ids:
            box = next((stitched_detections[i][tid] for i in nearby if tid in stitched_detections[i]), None)
            row.append(_match_score(actor["bbox_xyxy"], box) if box is not None else 0)
        scores.append(row)

    # At most eight picks. Maximize cardinality first, then total score.
    assignments = {0: (0., [-1] * len(actors))}
    for j in range(len(ids)):
        for mask, (total, previous) in list(assignments.items()):
            for i, row in enumerate(scores):
                bit = 1 << i
                if mask & bit or not row[j]:
                    continue
                next_mask = mask | bit
                if next_mask not in assignments or total + row[j] > assignments[next_mask][0]:
                    updated = previous.copy()
                    updated[i] = j
                    assignments[next_mask] = total + row[j], updated
    best = max(assignments, key=lambda mask: (mask.bit_count(), assignments[mask][0]))
    indices = assignments[best][1]
    missing = [actor["label"] for actor, idx in zip(actors, indices) if idx < 0]
    if missing:
        raise SelectedActorMatchError("SELECTED_ACTOR_NOT_TRACKED：未能持续追踪 " + "、".join(missing) + "。请在人物清晰可见的帧重新点选。")
    matched = [ids[j] for j in indices] if actors else ids
    return dict(matched_track_ids=matched, prompt_by_track={tid: a["prompt"] for tid, a in zip(matched, actors) if a["prompt"]},
                filtered_out_track_ids=[tid for tid in ids if tid not in matched], unmatched_labels=[])


def _detect_image(work, image, conf):
    from .prompthmr_video import ROOT, _prompthmr_runtime

    try:
        python, cwd = _prompthmr_runtime("data/pretrain/yolov8x.pt")
        output = work / "boxes.json"
        result = subprocess.run([python, "-u", str(ROOT / "scripts/detect_frame_people.py"),
                                 str(image), str(output), "--conf", str(conf)], cwd=cwd,
                                capture_output=True, timeout=120, encoding="utf-8", errors="replace",
                                env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "YOLO_CONFIG_DIR": str(work)})
        if result.returncode:
            raise RuntimeError(result.stderr.strip()[-600:])
        return json.loads(output.read_text(encoding="utf-8"))
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        raise ActorDetectorUnavailable(f"人物检测器不可用，请检查本地 YOLO 权重与 Ultralytics 环境。{exc}") from exc


def detect_people_in_video_frame(video_path: Path, frame_index: int, *, cache_dir: Path | None = None, conf: float = .25):
    import cv2

    if type(frame_index) is not int or frame_index < 0 or not 0 <= conf <= 1:
        raise ValueError("检测帧号或置信度无效。")
    stat = video_path.stat()
    signature = [str(video_path.resolve()), stat.st_mtime_ns, stat.st_size, conf]
    cache = cache_dir / f"detected_people_f{frame_index:06d}.json" if cache_dir else None
    if cache and not cache.is_symlink() and cache.is_file():
        try:
            saved = json.loads(cache.read_text(encoding="utf-8"))
            if saved["signature"] == signature:
                return {**saved["result"], "cached": True}
        except (ValueError, KeyError, TypeError, OSError):
            pass
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        cap = cv2.VideoCapture(str(video_path))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
        finally:
            cap.release()
        if not ok:
            raise ValueError("无法解码指定的视频帧。")
        h, w = frame.shape[:2]
        image = work / "frame.png"
        if not cv2.imwrite(str(image), frame):
            raise OSError("无法写入检测用临时帧。")
        boxes = _detect_image(work, image, conf)
    candidates = []
    for i, item in enumerate(sorted(boxes, key=lambda b: b["bbox_xyxy"][0] + b["bbox_xyxy"][2]), 1):
        x1, y1, x2, y2 = item["bbox_xyxy"]
        candidates.append(dict(**item, candidate_id=f"p_{i}", label=f"{i}号",
                               bbox_norm=[x1/w, y1/h, x2/w, y2/h], area_ratio=(x2-x1)*(y2-y1)/(w*h)))
    result = dict(ok=True, frame_index=frame_index, width=w, height=h, cached=False, candidates=candidates)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache.parent, delete=False) as f:
            json.dump(dict(signature=signature, result=result), f, ensure_ascii=False)
        Path(f.name).replace(cache)
    return result
