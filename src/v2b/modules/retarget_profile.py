"""SMPL-X retargeting profile schema, auto-mapping, and calibration test poses.

This module is pure Python (no bpy dependency) so it can be used by the Web API,
CLI orchestrator, unit tests, and passed as JSON into Blender headless scripts.
"""

from __future__ import annotations

import copy
import datetime as _dt
import json
import math
import re
import uuid
from pathlib import Path
from typing import Any

PROFILE_SCHEMA_VERSION = 1

# SMPL-X 22 body joints (indices 0..21) + 2 hand tips (22, 23) matching SMPL_24_JOINTS.
SMPLX_PARENTS: tuple[int, ...] = (
    -1,  # 0: Pelvis
    0,   # 1: L_Hip
    0,   # 2: R_Hip
    0,   # 3: Spine1
    1,   # 4: L_Knee
    2,   # 5: R_Knee
    3,   # 6: Spine2
    4,   # 7: L_Ankle
    5,   # 8: R_Ankle
    6,   # 9: Spine3
    7,   # 10: L_Foot
    8,   # 11: R_Foot
    9,   # 12: Neck
    9,   # 13: L_Collar
    9,   # 14: R_Collar
    12,  # 15: Head
    13,  # 16: L_Shoulder
    14,  # 17: R_Shoulder
    16,  # 18: L_Elbow
    17,  # 19: R_Elbow
    18,  # 20: L_Wrist
    19,  # 21: R_Wrist
    20,  # 22: L_Hand
    21,  # 23: R_Hand
)

SMPLX_JOINT_META: tuple[dict[str, Any], ...] = (
    {"index": 0, "name": "Pelvis", "label": "骨盆 (Pelvis)", "group": "root", "default_tip": None},
    {"index": 1, "name": "L_Hip", "label": "左大腿 (L_Hip)", "group": "leg_l", "default_tip": 4},
    {"index": 2, "name": "R_Hip", "label": "右大腿 (R_Hip)", "group": "leg_r", "default_tip": 5},
    {"index": 3, "name": "Spine1", "label": "下脊柱 (Spine1)", "group": "spine", "default_tip": None},
    {"index": 4, "name": "L_Knee", "label": "左小腿 (L_Knee)", "group": "leg_l", "default_tip": 7},
    {"index": 5, "name": "R_Knee", "label": "右小腿 (R_Knee)", "group": "leg_r", "default_tip": 8},
    {"index": 6, "name": "Spine2", "label": "中脊柱 (Spine2)", "group": "spine", "default_tip": None},
    {"index": 7, "name": "L_Ankle", "label": "左脚踝 (L_Ankle)", "group": "leg_l", "default_tip": None},
    {"index": 8, "name": "R_Ankle", "label": "右脚踝 (R_Ankle)", "group": "leg_r", "default_tip": None},
    {"index": 9, "name": "Spine3", "label": "胸腔 (Spine3)", "group": "spine", "default_tip": None},
    {"index": 10, "name": "L_Foot", "label": "左脚掌 (L_Foot)", "group": "toe_l", "default_tip": None},
    {"index": 11, "name": "R_Foot", "label": "右脚掌 (R_Foot)", "group": "toe_r", "default_tip": None},
    {"index": 12, "name": "Neck", "label": "颈部 (Neck)", "group": "head", "default_tip": None},
    {"index": 13, "name": "L_Collar", "label": "左锁骨 (L_Collar)", "group": "arm_l", "default_tip": None},
    {"index": 14, "name": "R_Collar", "label": "右锁骨 (R_Collar)", "group": "arm_r", "default_tip": None},
    {"index": 15, "name": "Head", "label": "头部 (Head)", "group": "head", "default_tip": None},
    {"index": 16, "name": "L_Shoulder", "label": "左上臂 (L_Shoulder)", "group": "arm_l", "default_tip": 18},
    {"index": 17, "name": "R_Shoulder", "label": "右上臂 (R_Shoulder)", "group": "arm_r", "default_tip": 19},
    {"index": 18, "name": "L_Elbow", "label": "左前臂 (L_Elbow)", "group": "arm_l", "default_tip": 20},
    {"index": 19, "name": "R_Elbow", "label": "右前臂 (R_Elbow)", "group": "arm_r", "default_tip": 21},
    {"index": 20, "name": "L_Wrist", "label": "左手腕 (L_Wrist)", "group": "arm_l", "default_tip": None},
    {"index": 21, "name": "R_Wrist", "label": "右手腕 (R_Wrist)", "group": "arm_r", "default_tip": None},
)

# Canonical SMPL-X neutral T-pose parent-to-child offsets in SMPL local frame
# (+X: character Left, +Y: Up, +Z: Forward), in meters. Total height ~1.72m.
SMPLX_CANONICAL_OFFSETS: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.93, 0.0),       # 0: Pelvis (from floor origin)
    (0.095, -0.06, -0.01),  # 1: L_Hip
    (-0.095, -0.06, -0.01), # 2: R_Hip
    (0.0, 0.11, -0.02),     # 3: Spine1
    (0.01, -0.40, 0.01),    # 4: L_Knee
    (-0.01, -0.40, 0.01),   # 5: R_Knee
    (0.0, 0.14, 0.0),       # 6: Spine2
    (-0.01, -0.41, -0.03),  # 7: L_Ankle
    (0.01, -0.41, -0.03),   # 8: R_Ankle
    (0.0, 0.14, 0.01),      # 9: Spine3
    (0.02, -0.06, 0.14),    # 10: L_Foot (Toe/Ball)
    (-0.02, -0.06, 0.14),   # 11: R_Foot (Toe/Ball)
    (0.0, 0.15, 0.01),      # 12: Neck
    (0.06, 0.10, -0.01),    # 13: L_Collar
    (-0.06, 0.10, -0.01),   # 14: R_Collar
    (0.0, 0.12, 0.02),      # 15: Head
    (0.12, -0.02, -0.01),   # 16: L_Shoulder
    (-0.12, -0.02, -0.01),  # 17: R_Shoulder
    (0.26, 0.0, -0.01),     # 18: L_Elbow
    (-0.26, 0.0, -0.01),    # 19: R_Elbow
    (0.25, 0.0, 0.01),      # 20: L_Wrist
    (-0.25, 0.0, 0.01),     # 21: R_Wrist
    (0.09, 0.0, 0.0),       # 22: L_Hand
    (-0.09, 0.0, 0.0),      # 23: R_Hand
)

# Maps SMPL local (+X Left, +Y Up, +Z Forward) -> Blender World (+X Left, -Y Forward, +Z Up)
SMPL_REST_TO_WORLD_MAT: tuple[tuple[float, float, float], ...] = (
    (1.0, 0.0, 0.0),
    (0.0, 0.0, -1.0),
    (0.0, 1.0, 0.0),
)


def _mat_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def _mat_vec(m: list[list[float]], v: tuple[float, float, float] | list[float]) -> list[float]:
    return [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]


def _euler_xyz_to_mat(rx_deg: float, ry_deg: float, rz_deg: float) -> list[list[float]]:
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]]
    my = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]
    mz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]
    return _mat_mul(_mat_mul(mz, my), mx)


def _mat_to_quat_wxyz(m: list[list[float]]) -> list[float]:
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2][1] - m[1][2]) / s
        y = (m[0][2] - m[2][0]) / s
        z = (m[1][0] - m[0][1]) / s
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        w = (m[2][1] - m[1][2]) / s
        x = 0.25 * s
        y = (m[0][1] + m[1][0]) / s
        z = (m[0][2] + m[2][0]) / s
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        w = (m[0][2] - m[2][0]) / s
        x = (m[0][1] + m[1][0]) / s
        y = 0.25 * s
        z = (m[1][2] + m[2][1]) / s
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
        w = (m[1][0] - m[0][1]) / s
        x = (m[0][2] + m[2][0]) / s
        y = (m[1][2] + m[2][1]) / s
        z = 0.25 * s
    norm = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    return [w / norm, x / norm, y / norm, z / norm]


def _quat_wxyz_to_mat(q: list[float] | tuple[float, ...]) -> list[list[float]]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    norm = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]


_CAMERA_TO_WORLD_MAT = (
    (1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.0, -1.0, 0.0),
)
_WORLD_TO_CAMERA_MAT = (
    (1.0, 0.0, 0.0),
    (0.0, 0.0, -1.0),
    (0.0, 1.0, 0.0),
)


def rotate_pose_frame_yaw(frame: dict[str, Any], yaw_deg: float) -> dict[str, Any]:
    """Rotate a single SMPL-X pose frame in-place around World Z (pivoted at pelvis) by `yaw_deg`."""
    out = copy.deepcopy(frame)
    angle = float(yaw_deg or 0.0)
    if abs(angle) <= 1e-6:
        out["test_yaw_deg"] = 0.0
        return out

    rz = _euler_xyz_to_mat(0.0, 0.0, angle)
    pelvis = [float(v) for v in (out.get("root_translation") or [0.0, 0.0, 0.0])]
    pts = out.get("joint_positions_world") or []
    rotated_pts: list[list[float]] = []
    for pt in pts:
        rel = [float(pt[0]) - pelvis[0], float(pt[1]) - pelvis[1], float(pt[2]) - pelvis[2]]
        rot_rel = _mat_vec(rz, rel)
        rotated_pts.append([
            round(pelvis[0] + rot_rel[0], 6),
            round(pelvis[1] + rot_rel[1], 6),
            round(pelvis[2] + rot_rel[2], 6),
        ])
    out["joint_positions_world"] = rotated_pts
    out["root_translation"] = [round(v, 6) for v in pelvis]

    quats = list(out.get("joint_rotations_quat") or [])
    if quats:
        r0 = _quat_wxyz_to_mat(quats[0])
        rot_space = str(out.get("rotation_space", "smplx_local_world_root"))
        if rot_space == "smplx_local_camera_root":
            rz_cam = _mat_mul(_mat_mul(_WORLD_TO_CAMERA_MAT, rz), _CAMERA_TO_WORLD_MAT)
            r0_new = _mat_mul(rz_cam, r0)
        else:
            r0_new = _mat_mul(rz, r0)
        quats[0] = [round(v, 6) for v in _mat_to_quat_wxyz(r0_new)]
        out["joint_rotations_quat"] = quats

    out["test_yaw_deg"] = round(angle, 2)
    return out


def build_smplx_calibration_frame(
    pose_id: str,
    local_eulers_deg: dict[int, tuple[float, float, float]],
    *,
    root_euler_world_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    foot_contact: list[float] | None = None,
    ground_to_zero: bool = True,
    pelvis_xy: tuple[float, float] = (0.0, 0.0),
) -> dict[str, Any]:
    """Generate an exact SMPL-X pose frame in `smplx_local_world_root` format."""
    smpl_to_world = [list(row) for row in SMPL_REST_TO_WORLD_MAT]
    root_world_delta = _euler_xyz_to_mat(*root_euler_world_deg)
    r0 = _mat_mul(root_world_delta, smpl_to_world)

    local_mats: list[list[list[float]]] = [r0]
    for j in range(1, 22):
        rx, ry, rz = local_eulers_deg.get(j, (0.0, 0.0, 0.0))
        local_mats.append(_euler_xyz_to_mat(rx, ry, rz))

    global_mats: list[list[list[float]]] = [local_mats[0]]
    for j in range(1, 22):
        p = SMPLX_PARENTS[j]
        global_mats.append(_mat_mul(global_mats[p], local_mats[j]))

    # Forward kinematics in Blender World coordinates
    positions: list[list[float]] = [[pelvis_xy[0], pelvis_xy[1], SMPLX_CANONICAL_OFFSETS[0][1]]]
    for j in range(1, 24):
        p = SMPLX_PARENTS[j]
        parent_mat = global_mats[min(p, 21)]
        delta = _mat_vec(parent_mat, SMPLX_CANONICAL_OFFSETS[j])
        positions.append([
            positions[p][0] + delta[0],
            positions[p][1] + delta[1],
            positions[p][2] + delta[2],
        ])

    if ground_to_zero:
        # Place lowest foot/ankle contact cleanly on Z=0
        lowest_z = min(positions[7][2] - 0.06, positions[8][2] - 0.06, positions[10][2], positions[11][2])
        for pt in positions:
            pt[2] -= lowest_z

    quats = [_mat_to_quat_wxyz(mat) for mat in local_mats]
    return {
        "pose_id": pose_id,
        "frame_index": 0,
        "rotation_space": "smplx_local_world_root",
        "root_translation": [round(v, 6) for v in positions[0]],
        "joint_positions_world": [[round(v, 6) for v in pt] for pt in positions],
        "joint_rotations_quat": [[round(v, 6) for v in q] for q in quats],
        "foot_contact": list(foot_contact) if foot_contact is not None else [1.0, 1.0, 1.0, 1.0],
    }


CALIBRATION_POSE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "pose_id": "standing",
        "name": "自然站姿 (Standing)",
        "description": "双脚平稳站立、双臂自然下垂微屈，最适合首轮校准身高、地面与肩臂角度。",
        "local_eulers_deg": {
            1: (0.0, 0.0, 2.0),       # L_Hip slight outward stance
            2: (0.0, 0.0, -2.0),      # R_Hip
            3: (2.0, 0.0, 0.0),       # Spine1 slight posture
            4: (3.0, 0.0, 0.0),       # L_Knee micro bend
            5: (3.0, 0.0, 0.0),       # R_Knee
            7: (-3.0, 0.0, 0.0),      # L_Ankle flat
            8: (-3.0, 0.0, 0.0),      # R_Ankle flat
            13: (0.0, 0.0, -4.0),     # L_Collar relax down
            14: (0.0, 0.0, 4.0),      # R_Collar relax down
            16: (0.0, 4.0, -68.0),    # L_Shoulder natural hang
            17: (0.0, -4.0, 68.0),    # R_Shoulder natural hang
            18: (0.0, -14.0, -6.0),   # L_Elbow natural soft bend
            19: (0.0, 14.0, 6.0),     # R_Elbow natural soft bend
        },
        "foot_contact": [1.0, 1.0, 1.0, 1.0],
    },
    {
        "pose_id": "a_pose",
        "name": "标准 A-Pose",
        "description": "双臂向下 45° 展开、躯干笔直，便于对比绑定静止姿态与肩肘对齐。",
        "local_eulers_deg": {
            16: (0.0, 0.0, -45.0),
            17: (0.0, 0.0, 45.0),
        },
        "foot_contact": [1.0, 1.0, 1.0, 1.0],
    },
    {
        "pose_id": "t_pose",
        "name": "标准 T-Pose",
        "description": "SMPL-X 零旋转标准 T-Pose，用于检查各骨骼局部轴向与滚转角是否一致。",
        "local_eulers_deg": {},
        "foot_contact": [1.0, 1.0, 1.0, 1.0],
    },
    {
        "pose_id": "walk",
        "name": "行走步态 (Walk Stride)",
        "description": "左腿迈步向前、右腿后蹬抬跟、双臂交叉摆动，检查膝肘弯曲方向与脚尖贴地。",
        "local_eulers_deg": {
            1: (-26.0, 0.0, 0.0),     # L_Hip forward
            2: (18.0, 0.0, 0.0),      # R_Hip backward
            3: (4.0, -4.0, 0.0),      # Spine1 slight lean & counter-twist
            4: (18.0, 0.0, 0.0),      # L_Knee
            5: (28.0, 0.0, 0.0),      # R_Knee push-off bend
            6: (3.0, -5.0, 0.0),      # Spine2
            7: (6.0, 0.0, 0.0),       # L_Ankle
            8: (24.0, 0.0, 0.0),      # R_Ankle heel lift
            9: (2.0, -4.0, 0.0),      # Spine3
            12: (-4.0, 8.0, 0.0),     # Neck counter-rotate to look ahead
            16: (0.0, 18.0, -64.0),   # L_Shoulder swing back
            17: (0.0, 26.0, 62.0),    # R_Shoulder swing forward
            18: (0.0, -28.0, 0.0),    # L_Elbow bend
            19: (0.0, 42.0, 0.0),     # R_Elbow bend
        },
        "foot_contact": [1.0, 1.0, 0.0, 1.0],
    },
    {
        "pose_id": "squat",
        "name": "下蹲检验 (Squat)",
        "description": "屈髋屈膝前倾并前伸双臂，用于验证骨盆下沉、大腿小腿轴向符号与脊柱俯仰。",
        "local_eulers_deg": {
            1: (-62.0, 0.0, 6.0),
            2: (-62.0, 0.0, -6.0),
            3: (14.0, 0.0, 0.0),
            4: (78.0, 0.0, 0.0),
            5: (78.0, 0.0, 0.0),
            6: (10.0, 0.0, 0.0),
            7: (-16.0, 0.0, 0.0),
            8: (-16.0, 0.0, 0.0),
            12: (-14.0, 0.0, 0.0),
            16: (0.0, -65.0, -35.0),
            17: (0.0, 65.0, 35.0),
            18: (0.0, -25.0, 0.0),
            19: (0.0, 25.0, 0.0),
        },
        "foot_contact": [1.0, 1.0, 1.0, 1.0],
    },
    {
        "pose_id": "arms_raised",
        "name": "抬手挥手 (Arms Raised)",
        "description": "双臂高举屈肘、头部微转，用于验证锁骨/肩部抬升与前臂翻转是否正确。",
        "local_eulers_deg": {
            12: (0.0, 10.0, 0.0),
            13: (0.0, 0.0, 14.0),
            14: (0.0, 0.0, -14.0),
            16: (0.0, -12.0, 48.0),
            17: (0.0, 12.0, -48.0),
            18: (0.0, -55.0, 15.0),
            19: (0.0, 55.0, -15.0),
        },
        "foot_contact": [1.0, 1.0, 1.0, 1.0],
    },
    {
        "pose_id": "turn_45",
        "name": "转身 45° 检验 (Turn 45°)",
        "description": "模拟真实视频中人物斜向转身 45° 并带手腕/踝部多轴转动，专门暴露 Y-up/Z-up 轴错位与骨盆侧倾。",
        "root_euler_world_deg": (0.0, 0.0, 45.0),
        "local_eulers_deg": {
            1: (-18.0, 0.0, 4.0),
            2: (14.0, 0.0, -4.0),
            3: (4.0, -6.0, 0.0),
            4: (16.0, 0.0, 0.0),
            5: (22.0, 0.0, 0.0),
            6: (3.0, -6.0, 0.0),
            7: (4.0, 0.0, 0.0),
            8: (14.0, 0.0, 0.0),
            12: (-3.0, 12.0, 0.0),
            16: (0.0, 16.0, -56.0),
            17: (0.0, 22.0, 56.0),
            18: (0.0, -34.0, 0.0),
            19: (0.0, 38.0, 0.0),
            20: (12.0, -24.0, 10.0),
            21: (12.0, 24.0, -10.0),
        },
        "foot_contact": [1.0, 1.0, 0.0, 1.0],
    },
    {
        "pose_id": "side_90",
        "name": "侧面 90° 转向 (Side 90°)",
        "description": "模拟真实视频中人物侧身 90° 行走，检查转向后躯干是否保持直立以及四肢/手腕朝向是否一致。",
        "root_euler_world_deg": (0.0, 0.0, 90.0),
        "local_eulers_deg": {
            1: (-22.0, 0.0, 2.0),
            2: (16.0, 0.0, -2.0),
            3: (5.0, -5.0, 0.0),
            4: (20.0, 0.0, 0.0),
            5: (24.0, 0.0, 0.0),
            7: (5.0, 0.0, 0.0),
            8: (16.0, 0.0, 0.0),
            16: (0.0, 20.0, -60.0),
            17: (0.0, 20.0, 60.0),
            18: (0.0, -30.0, 0.0),
            19: (0.0, 35.0, 0.0),
            20: (8.0, -18.0, 8.0),
            21: (8.0, 18.0, -8.0),
        },
        "foot_contact": [1.0, 1.0, 0.0, 1.0],
    },
)


def list_builtin_poses() -> list[dict[str, Any]]:
    return [
        {
            "pose_id": spec["pose_id"],
            "name": spec["name"],
            "description": spec["description"],
        }
        for spec in CALIBRATION_POSE_SPECS
    ]


def get_builtin_pose_frame(pose_id: str) -> dict[str, Any]:
    for spec in CALIBRATION_POSE_SPECS:
        if spec["pose_id"] == pose_id:
            return build_smplx_calibration_frame(
                spec["pose_id"],
                spec["local_eulers_deg"],
                root_euler_world_deg=tuple(spec.get("root_euler_world_deg", (0.0, 0.0, 0.0))),
                foot_contact=spec.get("foot_contact"),
            )
    raise ValueError(f"Unknown built-in calibration pose: {pose_id}")


def discover_scene_motion_clips(outputs_dir: Path) -> list[dict[str, Any]]:
    """Find exported SMPL-X character_pose.json files in outputs/ for live scene calibration."""
    clips: list[dict[str, Any]] = []
    if not outputs_dir.is_dir():
        return clips
    for pose_file in sorted(outputs_dir.glob("*/character_pose.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        job_id = pose_file.parent.name
        if job_id.startswith("_"):
            continue
        try:
            data = json.loads(pose_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        actors = data.get("actors") or (
            [{"actor_id": "Actor_01", "frames": data.get("frames", [])}] if data.get("frames") else []
        )
        if not actors:
            continue
        clips.append({
            "clip_id": job_id,
            "name": f"场景动作: {job_id}",
            "pose_engine": data.get("pose_engine", "SMPL-X"),
            "rotation_space": data.get("rotation_space", "smplx_local_world_root"),
            "actors": [
                {
                    "actor_id": actor.get("actor_id", f"Actor_{idx + 1:02d}"),
                    "frame_count": len(actor.get("frames", [])),
                }
                for idx, actor in enumerate(actors)
                if actor.get("frames")
            ],
        })
    return clips


def load_scene_motion_frame(
    outputs_dir: Path,
    clip_id: str,
    actor_id: str | None = None,
    frame_idx: int = 0,
) -> dict[str, Any]:
    """Load a single frame from an exported outputs/<clip_id>/character_pose.json."""
    target = (outputs_dir / clip_id / "character_pose.json").resolve()
    if outputs_dir.resolve() not in target.parents or not target.is_file():
        raise FileNotFoundError(f"Scene motion clip not found: {clip_id}")
    data = json.loads(target.read_text(encoding="utf-8"))
    actors = data.get("actors") or [{"actor_id": "Actor_01", "frames": data.get("frames", [])}]
    chosen = None
    if actor_id:
        chosen = next((a for a in actors if a.get("actor_id") == actor_id), None)
    if chosen is None:
        chosen = actors[0]
    frames = chosen.get("frames") or []
    if not frames:
        raise ValueError(f"Scene motion clip {clip_id} has no frames")
    clamped = max(0, min(len(frames) - 1, int(frame_idx)))
    frame = copy.deepcopy(frames[clamped])
    frame["rotation_space"] = data.get("rotation_space", "blender_world_joint_positions")
    frame["pose_id"] = f"clip:{clip_id}:{chosen.get('actor_id', 'Actor_01')}:{clamped}"
    # Center pelvis horizontally near origin for comfortable 3-view inspection while keeping height Z intact
    rt = frame.get("root_translation", [0.0, 0.0, 0.9])
    dx, dy = float(rt[0]), float(rt[1])
    frame["root_translation"] = [0.0, 0.0, float(rt[2])]
    frame["joint_positions_world"] = [
        [float(pt[0]) - dx, float(pt[1]) - dy, float(pt[2])]
        for pt in frame.get("joint_positions_world", [])
    ]
    return frame


# ---------------------------------------------------------------------------
# Default Rigify Profile & Smart Auto-Mapping
# ---------------------------------------------------------------------------

RIGIFY_DEFAULT_BONE_MAPPINGS: tuple[dict[str, Any], ...] = (
    {"smpl_index": 3, "smpl_name": "Spine1", "target_bone": "spine_fk", "tip_smpl_index": None},
    {"smpl_index": 6, "smpl_name": "Spine2", "target_bone": "spine_fk.002", "tip_smpl_index": None},
    {"smpl_index": 9, "smpl_name": "Spine3", "target_bone": "spine_fk.003", "tip_smpl_index": None},
    {"smpl_index": 12, "smpl_name": "Neck", "target_bone": "neck", "tip_smpl_index": None},
    {"smpl_index": 15, "smpl_name": "Head", "target_bone": "head", "tip_smpl_index": None},
    {"smpl_index": 13, "smpl_name": "L_Collar", "target_bone": "shoulder.L", "tip_smpl_index": None},
    {"smpl_index": 14, "smpl_name": "R_Collar", "target_bone": "shoulder.R", "tip_smpl_index": None},
    {"smpl_index": 16, "smpl_name": "L_Shoulder", "target_bone": "upper_arm_fk.L", "tip_smpl_index": 18},
    {"smpl_index": 17, "smpl_name": "R_Shoulder", "target_bone": "upper_arm_fk.R", "tip_smpl_index": 19},
    {"smpl_index": 18, "smpl_name": "L_Elbow", "target_bone": "forearm_fk.L", "tip_smpl_index": 20},
    {"smpl_index": 19, "smpl_name": "R_Elbow", "target_bone": "forearm_fk.R", "tip_smpl_index": 21},
    {"smpl_index": 20, "smpl_name": "L_Wrist", "target_bone": "hand_fk.L", "tip_smpl_index": None},
    {"smpl_index": 21, "smpl_name": "R_Wrist", "target_bone": "hand_fk.R", "tip_smpl_index": None},
    {"smpl_index": 1, "smpl_name": "L_Hip", "target_bone": "thigh_fk.L", "tip_smpl_index": 4},
    {"smpl_index": 2, "smpl_name": "R_Hip", "target_bone": "thigh_fk.R", "tip_smpl_index": 5},
    {"smpl_index": 4, "smpl_name": "L_Knee", "target_bone": "shin_fk.L", "tip_smpl_index": 7},
    {"smpl_index": 5, "smpl_name": "R_Knee", "target_bone": "shin_fk.R", "tip_smpl_index": 8},
    {"smpl_index": 7, "smpl_name": "L_Ankle", "target_bone": "foot_fk.L", "tip_smpl_index": None},
    {"smpl_index": 8, "smpl_name": "R_Ankle", "target_bone": "foot_fk.R", "tip_smpl_index": None},
)

RIGIFY_DEFAULT_TOE_MAPPINGS: tuple[dict[str, Any], ...] = (
    {"target_bone": "toe_fk.L", "parent_smpl_index": 7, "contact_slot": 1, "side": "L"},
    {"target_bone": "toe_fk.R", "parent_smpl_index": 8, "contact_slot": 3, "side": "R"},
)

RIGIFY_DEFAULT_IK_FK_SWITCHES: tuple[dict[str, Any], ...] = (
    {"bone": "upper_arm_parent.L", "property": "IK_FK", "value": 1.0, "limb": "arm_l", "mode": "fk"},
    {"bone": "upper_arm_parent.R", "property": "IK_FK", "value": 1.0, "limb": "arm_r", "mode": "fk"},
    {"bone": "thigh_parent.L", "property": "IK_FK", "value": 1.0, "limb": "leg_l", "mode": "fk"},
    {"bone": "thigh_parent.R", "property": "IK_FK", "value": 1.0, "limb": "leg_r", "mode": "fk"},
)

RIGIFY_DEFAULT_IK_CHAINS: tuple[dict[str, Any], ...] = (
    {
        "limb": "leg_l",
        "label": "左腿 (Leg L)",
        "enabled": True,
        "ik_type": "fk_snap",
        "effector_bone": "foot_ik.L",
        "pole_bone": "thigh_ik_target.L",
        "toe_ik_bone": "toe_ik.L",
        "chain_upper_bone": "",
        "chain_lower_bone": "",
        "drive_rotation": True,
        "fk_upper_bone": "thigh_fk.L",
        "fk_lower_bone": "shin_fk.L",
        "fk_end_bone": "foot_fk.L",
        "fk_toe_bone": "toe_fk.L",
        "switch_bone": "thigh_parent.L",
        "switch_property": "IK_FK",
        "ik_value": 0.0,
        "fk_value": 1.0,
        "pole_property": "pole_vector",
    },
    {
        "limb": "leg_r",
        "label": "右腿 (Leg R)",
        "enabled": True,
        "ik_type": "fk_snap",
        "effector_bone": "foot_ik.R",
        "pole_bone": "thigh_ik_target.R",
        "toe_ik_bone": "toe_ik.R",
        "chain_upper_bone": "",
        "chain_lower_bone": "",
        "drive_rotation": True,
        "fk_upper_bone": "thigh_fk.R",
        "fk_lower_bone": "shin_fk.R",
        "fk_end_bone": "foot_fk.R",
        "fk_toe_bone": "toe_fk.R",
        "switch_bone": "thigh_parent.R",
        "switch_property": "IK_FK",
        "ik_value": 0.0,
        "fk_value": 1.0,
        "pole_property": "pole_vector",
    },
    {
        "limb": "arm_l",
        "label": "左臂 (Arm L)",
        "enabled": True,
        "ik_type": "fk_snap",
        "effector_bone": "hand_ik.L",
        "pole_bone": "upper_arm_ik_target.L",
        "toe_ik_bone": "",
        "chain_upper_bone": "",
        "chain_lower_bone": "",
        "drive_rotation": True,
        "fk_upper_bone": "upper_arm_fk.L",
        "fk_lower_bone": "forearm_fk.L",
        "fk_end_bone": "hand_fk.L",
        "fk_toe_bone": "",
        "switch_bone": "upper_arm_parent.L",
        "switch_property": "IK_FK",
        "ik_value": 0.0,
        "fk_value": 1.0,
        "pole_property": "pole_vector",
    },
    {
        "limb": "arm_r",
        "label": "右臂 (Arm R)",
        "enabled": True,
        "ik_type": "fk_snap",
        "effector_bone": "hand_ik.R",
        "pole_bone": "upper_arm_ik_target.R",
        "toe_ik_bone": "",
        "chain_upper_bone": "",
        "chain_lower_bone": "",
        "drive_rotation": True,
        "fk_upper_bone": "upper_arm_fk.R",
        "fk_lower_bone": "forearm_fk.R",
        "fk_end_bone": "hand_fk.R",
        "fk_toe_bone": "",
        "switch_bone": "upper_arm_parent.R",
        "switch_property": "IK_FK",
        "ik_value": 0.0,
        "fk_value": 1.0,
        "pole_property": "pole_vector",
    },
)

VALID_SOLVER_MODES = ("fk", "ik_legs", "ik")


def _infer_ik_chain_type(chain: dict[str, Any]) -> str:
    explicit = str(chain.get("ik_type") or "").strip().lower()
    if explicit in {"fk_snap", "direct_ik"}:
        return explicit
    has_switch = bool(str(chain.get("switch_bone") or "").strip())
    has_fk_triple = all(
        bool(str(chain.get(k) or "").strip())
        for k in ("fk_upper_bone", "fk_lower_bone", "fk_end_bone")
    )
    return "fk_snap" if (has_switch or has_fk_triple) else "direct_ik"


def summarize_ik_capabilities(
    ik_chains: list[dict[str, Any]] | None,
    ik_fk_switches: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Summarize which limbs have valid IK chains configured on a profile."""
    chains = ik_chains or []
    by_limb = {str(c.get("limb", "")): c for c in chains if isinstance(c, dict)}

    def _ready(limb: str) -> bool:
        c = by_limb.get(limb)
        return bool(c and c.get("enabled", True) and str(c.get("effector_bone") or "").strip())

    detected = [limb for limb in ("leg_l", "leg_r", "arm_l", "arm_r") if _ready(limb)]
    pure_ik_chains = [
        limb for limb in detected if _infer_ik_chain_type(by_limb[limb]) == "direct_ik"
    ]
    has_leg_ik = _ready("leg_l") or _ready("leg_r")
    has_arm_ik = _ready("arm_l") or _ready("arm_r")
    supports_ik = bool(detected)
    has_switches = bool(ik_fk_switches) or any(
        bool(str(by_limb[limb].get("switch_bone") or "").strip()) for limb in detected
    )
    is_pure_ik = supports_ik and len(pure_ik_chains) == len(detected) and not has_switches
    if not supports_ik:
        rig_type = "fk_only"
    elif is_pure_ik:
        rig_type = "ik_only"
    else:
        rig_type = "ik_fk"
    return {
        "rig_type": rig_type,
        "supports_ik": supports_ik,
        "is_pure_ik": is_pure_ik,
        "has_leg_ik": has_leg_ik,
        "has_arm_ik": has_arm_ik,
        "detected_chains": detected,
        "pure_ik_chains": pure_ik_chains,
    }


def default_rigify_profile(
    model_path: str = "blender_models/human_model.blend",
    model_sha256: str = "",
) -> dict[str, Any]:
    """Return the canonical Rigify profile matching human_model.blend."""
    now = _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(timespec="seconds")
    return {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "profile_id": "builtin_rigify_default",
        "name": "默认 Rigify 白模 (human_model.blend)",
        "created_at": now,
        "updated_at": now,
        "character_model": {
            "model_id": "builtin_human_model",
            "filename": Path(model_path).name,
            "model_path": model_path,
            "format": Path(model_path).suffix.lstrip(".").lower() or "blend",
            "sha256": model_sha256,
            "armature_name": "rig",
            "collection_name": "Collection",
            "is_builtin_default": True,
        },
        "solver_mode": "fk",
        "ik_fk_switches": [dict(item) for item in RIGIFY_DEFAULT_IK_FK_SWITCHES],
        "ik_chains": [dict(item) for item in RIGIFY_DEFAULT_IK_CHAINS],
        "ik_capabilities": summarize_ik_capabilities([dict(item) for item in RIGIFY_DEFAULT_IK_CHAINS]),
        "root_config": {
            "root_bone": "root",
            "torso_bone": "torso",
            "hips_left_bone": "thigh_fk.L",
            "hips_right_bone": "thigh_fk.R",
            "decouple_ground_root": True,
            "auto_scale_from_legs": True,
            "scale_multiplier": 1.0,
            "height_offset_m": 0.0,
            "forward_yaw_offset_deg": 0.0,
            "hip_residual_correction": True,
        },
        "global_tuning": {
            "tip_direction_blend": 1.0,
            "shoulder_weight": 1.0,
            "spine_weight": 1.0,
            "toe_floor_leveling": True,
            "max_toe_pushoff_deg": 40.0,
            "global_rotation_offset_deg": [0.0, 0.0, 0.0],
        },
        "bone_mappings": [
            {
                "smpl_index": item["smpl_index"],
                "smpl_name": item["smpl_name"],
                "target_bone": item["target_bone"],
                "tip_smpl_index": item["tip_smpl_index"],
                "enabled": True,
                "rotation_offset_deg": [0.0, 0.0, 0.0],
                "axis_sign": [1, 1, 1],
                "tip_blend": None,
            }
            for item in RIGIFY_DEFAULT_BONE_MAPPINGS
        ],
        "toe_mappings": [
            {
                "target_bone": item["target_bone"],
                "parent_smpl_index": item["parent_smpl_index"],
                "contact_slot": item["contact_slot"],
                "side": item["side"],
                "enabled": True,
                "rotation_offset_deg": [0.0, 0.0, 0.0],
            }
            for item in RIGIFY_DEFAULT_TOE_MAPPINGS
        ],
        "ik_extension": {
            "reserved": True,
            "foot_ik_enabled": False,
            "hand_ik_enabled": False,
            "targets": {},
        },
    }


def _normalize_token(name: str) -> str:
    cleaned = name.lower()
    if ":" in cleaned:
        cleaned = cleaned.split(":")[-1]
    return cleaned


def _detect_side(name: str) -> str | None:
    low = _normalize_token(name)
    if re.search(r"(^|[._\-\s])(l|left)([._\-\s]|$|\d)", low) or low.startswith("left") or low.endswith("_l") or low.endswith(".l"):
        return "L"
    if re.search(r"(^|[._\-\s])(r|right)([._\-\s]|$|\d)", low) or low.startswith("right") or low.endswith("_r") or low.endswith(".r"):
        return "R"
    return None


def _bone_priority(name: str, is_deform: bool) -> int:
    low = _normalize_token(name)
    # Prefer FK control bones over generic bones, and penalize internal helper/IK/MCH/ORG/twist/leaf bones
    score = 0
    if any(tok in low for tok in ("mch-", "org-", "mch_", "org_", "ik_", "_ik", ".ik", "pole", "tweak", "vis", "wgt", "gizmo")):
        score -= 100
    if any(tok in low for tok in ("sharebone", "share_bone", "corrective", "helper")):
        score -= 90
    if re.search(r"([._\-](end|nub|leaf|tip|dummy)$|end_?site)", low):
        score -= 80
    if re.search(r"(twist|roll)(?:[._\-]?\d+|$)", low) or any(
        tok in low for tok in ("_twist", ".twist", "-twist", "twist_", "twist.")
    ):
        score -= 65
    if "fk" in low:
        score += 35
    if low.startswith("def-") or low.startswith("def_"):
        score -= 20
    if not is_deform and "fk" in low:
        score += 10
    return score


def _find_best_bone(
    bones: list[dict[str, Any]],
    patterns: tuple[str, ...],
    *,
    side: str | None = None,
    exclude: set[str] | None = None,
) -> str:
    exclude = exclude or set()
    candidates: list[tuple[int, int, str]] = []
    for bone in bones:
        name = bone["name"]
        if name in exclude:
            continue
        bone_side = _detect_side(name)
        if side is not None and bone_side != side:
            continue
        if side is None and bone_side is not None:
            continue
        low = _normalize_token(name)
        for pat_rank, pattern in enumerate(patterns):
            if re.search(pattern, low):
                prio = _bone_priority(name, bool(bone.get("is_deform")))
                # Higher priority first, earlier pattern match first, shorter name tiebreaker
                candidates.append((prio - pat_rank * 8, -len(name), name))
                break
    if not candidates:
        return ""
    candidates.sort(reverse=True)
    return candidates[0][2]


# Ordered regex patterns for automatic bone discovery across Rigify, Mixamo, CC4/iClone8, ARP, VRM, Unreal, Generic
_AUTO_PATTERNS: dict[int, tuple[str | None, tuple[str, ...]]] = {
    3: (None, (r"^spine_fk$", r"^spine$", r"^spine[._\-]?0?1$", r"(^|[._\-])spine$", r"(^|[._\-])waist$", r"(^|[._\-])spine[._\-]?0?1$", r"lower.?spine", r"abdomen", r"waist")),
    6: (None, (r"^spine_fk\.002$", r"^spine1$", r"^spine[._\-]?0?2$", r"(^|[._\-])spine[._\-]?0?1$", r"(^|[._\-])spine[._\-]?0?2$", r"mid.?spine", r"upper.?abdomen", r"chest")),
    9: (None, (r"^spine_fk\.003$", r"^spine2$", r"^spine[._\-]?0?3$", r"(^|[._\-])spine[._\-]?0?2$", r"(^|[._\-])spine[._\-]?0?3$", r"upper.?chest", r"chest", r"thorax")),
    12: (None, (r"^neck$", r"(^|[._\-])neck$", r"neck[._\-]?0?1$", r"necktwist[._\-]?0?1$", r"neck[._\-]?0?1", r"neck")),
    15: (None, (r"^head$", r"(^|[._\-])head$", r"head[._\-]?0?1", r"head")),
    13: ("L", (r"shoulder", r"clavicle", r"collar")),
    14: ("R", (r"shoulder", r"clavicle", r"collar")),
    16: ("L", (r"upper.?arm", r"up.?arm", r"bicep", r"^leftarm$", r"arm_fk", r"(^|[._\-])arm([._\-]|$)")) ,
    17: ("R", (r"upper.?arm", r"up.?arm", r"bicep", r"^rightarm$", r"arm_fk", r"(^|[._\-])arm([._\-]|$)")) ,
    18: ("L", (r"forearm", r"lower.?arm", r"elbow", r"low.?arm")),
    19: ("R", (r"forearm", r"lower.?arm", r"elbow", r"low.?arm")),
    20: ("L", (r"hand", r"wrist")),
    21: ("R", (r"hand", r"wrist")),
    1: ("L", (r"thigh", r"up.?leg", r"upper.?leg", r"hip")),
    2: ("R", (r"thigh", r"up.?leg", r"upper.?leg", r"hip")),
    4: ("L", (r"shin", r"calf", r"lower.?leg", r"knee", r"(^|[._\-])leg([._\-]|$)", r"^leftleg$")),
    5: ("R", (r"shin", r"calf", r"lower.?leg", r"knee", r"(^|[._\-])leg([._\-]|$)", r"^rightleg$")),
    7: ("L", (r"foot", r"ankle")),
    8: ("R", (r"foot", r"ankle")),
}

_REALLUSION_CC_BONE_TARGETS: dict[int, tuple[str, ...]] = {
    3: ("waist", "spine01"),
    6: ("spine01",),
    9: ("spine02",),
    12: ("neck", "necktwist01", "neck01", "neck_01"),
    15: ("head",),
    13: ("l_clavicle",),
    14: ("r_clavicle",),
    16: ("l_upperarm",),
    17: ("r_upperarm",),
    18: ("l_forearm",),
    19: ("r_forearm",),
    20: ("l_hand",),
    21: ("r_hand",),
    1: ("l_thigh",),
    2: ("r_thigh",),
    4: ("l_calf",),
    5: ("r_calf",),
    7: ("l_foot",),
    8: ("r_foot",),
}


def _strip_reallusion_prefix(name: str) -> str:
    low = _normalize_token(name)
    for prefix in ("cc_base_", "cc_game_"):
        if low.startswith(prefix):
            return low[len(prefix):]
    return low


def _build_reallusion_token_map(bones: list[dict[str, Any]]) -> dict[str, str]:
    """Map canonical lowercase Reallusion tokens (without CC_Base_ prefix) to actual bone names."""
    token_map: dict[str, tuple[int, str]] = {}
    for bone in bones:
        name = bone["name"]
        low = _normalize_token(name)
        key = _strip_reallusion_prefix(name)
        # Prefer explicit CC_Base_ bones over non-prefixed duplicates, and deform bones over non-deform helpers
        prio = (20 if low.startswith("cc_base_") else 0) + (5 if bone.get("is_deform") else 0)
        prev = token_map.get(key)
        if prev is None or (prio, -len(name)) > (prev[0], -len(prev[1])):
            token_map[key] = (prio, name)
    return {k: v[1] for k, v in token_map.items()}


def _is_reallusion_cc_rig(bones: list[dict[str, Any]], token_map: dict[str, str]) -> bool:
    """Detect Reallusion iClone 8 / Character Creator (CC3/CC3+/CC4/ActorCore) skeletons."""
    has_cc_prefix = any(_normalize_token(b["name"]).startswith(("cc_base_", "cc_game_")) for b in bones)
    has_rl_root = any(k in token_map for k in ("rl_boneroot", "boneroot", "bone_root"))
    core_hits = sum(
        1 for key in ("hip", "waist", "l_thigh", "r_thigh", "l_upperarm", "r_upperarm") if key in token_map
    )
    if has_cc_prefix and core_hits >= 4:
        return True
    if has_rl_root and "hip" in token_map and "waist" in token_map and ("l_thigh" in token_map or "l_upperarm" in token_map):
        return True
    return False


def _is_bone_ancestor(bone_map: dict[str, dict[str, Any]], ancestor: str, descendant: str) -> bool:
    if not ancestor or not descendant or descendant not in bone_map:
        return False
    cur: str | None = descendant
    seen: set[str] = set()
    while cur and cur not in seen:
        if cur == ancestor:
            return True
        seen.add(cur)
        parent = bone_map.get(cur, {}).get("parent")
        cur = str(parent) if parent else None
    return False


def _estimate_forward_yaw_deg(inspection: dict[str, Any]) -> float:
    rest_fwd = inspection.get("rest_forward") or [0.0, -1.0, 0.0]
    fx, fy = float(rest_fwd[0]), float(rest_fwd[1])
    if fx * fx + fy * fy <= 1e-4:
        return 0.0
    angle = math.degrees(math.atan2(fx, -fy))
    for cardinal in (0.0, 90.0, -90.0, 180.0, -180.0):
        if abs(angle - cardinal) < 15.0:
            angle = 0.0 if abs(cardinal) == 0.0 else (180.0 if abs(cardinal) == 180.0 else cardinal)
            break
    return round(angle, 1)

_DEFAULT_TIP_BY_SMPL: dict[int, int | None] = {
    item["smpl_index"]: item["tip_smpl_index"] for item in RIGIFY_DEFAULT_BONE_MAPPINGS
}
_SMPL_NAME_BY_INDEX: dict[int, str] = {
    item["index"]: item["name"] for item in SMPLX_JOINT_META
}


def build_auto_profile_from_inspection(
    inspection: dict[str, Any],
    *,
    model_id: str,
    model_path: str,
    filename: str,
    sha256: str,
    profile_name: str | None = None,
) -> dict[str, Any]:
    """Generate an auto-matched FK retargeting profile from Blender armature inspection."""
    bones: list[dict[str, Any]] = inspection.get("bones", [])
    bone_names = {b["name"] for b in bones}
    armature_name = inspection.get("armature_name", "Armature")
    collection_name = inspection.get("collection_name")

    # Fast path: exact Rigify rig match
    rigify_expected = {"root", "torso", "spine_fk", "thigh_fk.L", "upper_arm_fk.L", "foot_fk.L"}
    if rigify_expected.issubset(bone_names):
        prof = default_rigify_profile(model_path=model_path, model_sha256=sha256)
        prof["profile_id"] = f"profile_{uuid.uuid4().hex[:10]}"
        prof["name"] = profile_name or f"{Path(filename).stem}_Rigify_FK"
        prof["character_model"] = {
            "model_id": model_id,
            "filename": filename,
            "model_path": model_path,
            "format": Path(filename).suffix.lstrip(".").lower() or "blend",
            "sha256": sha256,
            "armature_name": armature_name,
            "collection_name": collection_name,
            "is_builtin_default": model_id == "builtin_human_model",
        }
        # Keep only switches/bones/IK chains that exist on this specific Rigify rig
        prof["ik_fk_switches"] = [
            sw for sw in prof["ik_fk_switches"] if sw["bone"] in bone_names
        ]
        for chain in prof["ik_chains"]:
            for key in ("effector_bone", "pole_bone", "toe_ik_bone", "fk_upper_bone", "fk_lower_bone", "fk_end_bone", "fk_toe_bone", "switch_bone"):
                if chain.get(key) and chain[key] not in bone_names:
                    chain[key] = ""
            chain["enabled"] = bool(chain.get("effector_bone"))
        prof["ik_capabilities"] = summarize_ik_capabilities(prof["ik_chains"])
        for mapping in prof["bone_mappings"]:
            if mapping["target_bone"] not in bone_names:
                mapping["target_bone"] = ""
                mapping["enabled"] = False
        for toe in prof["toe_mappings"]:
            if toe["target_bone"] not in bone_names:
                toe["target_bone"] = ""
                toe["enabled"] = False
        return prof

    # Fast path 2: Reallusion iClone 8 / Character Creator (CC3/CC3+/CC4/ActorCore) rig match
    cc_tokens = _build_reallusion_token_map(bones)
    is_reallusion_cc = _is_reallusion_cc_rig(bones, cc_tokens)
    bone_map = {b["name"]: b for b in bones}

    # General auto-mapping (CC4/iClone8 / Mixamo / ARP / VRM / custom rigs)
    used: set[str] = set()
    bone_mappings: list[dict[str, Any]] = []
    order = (3, 6, 9, 12, 15, 13, 14, 16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8)
    for smpl_idx in order:
        matched = ""
        if is_reallusion_cc:
            for key in _REALLUSION_CC_BONE_TARGETS.get(smpl_idx, ()):
                cand = cc_tokens.get(key, "")
                if cand and cand not in used:
                    matched = cand
                    break
        if not matched:
            side, patterns = _AUTO_PATTERNS[smpl_idx]
            # Avoid matching Mixamo LeftShoulder as LeftArm by resolving collars carefully
            matched = _find_best_bone(bones, patterns, side=side, exclude=used)
        if matched:
            used.add(matched)
        bone_mappings.append({
            "smpl_index": smpl_idx,
            "smpl_name": _SMPL_NAME_BY_INDEX[smpl_idx],
            "target_bone": matched,
            "tip_smpl_index": _DEFAULT_TIP_BY_SMPL.get(smpl_idx),
            "enabled": bool(matched),
            "rotation_offset_deg": [0.0, 0.0, 0.0],
            "axis_sign": [1, 1, 1],
            "tip_blend": None,
        })

    # If a Mixamo/custom rig mapped LeftShoulder to L_Collar AND LeftArm to L_Shoulder, great.
    # If L_Shoulder ended up empty while L_Collar grabbed the only shoulder/arm bone, reassign to L_Shoulder!
    mapping_by_idx = {m["smpl_index"]: m for m in bone_mappings}
    for collar_idx, arm_idx in ((13, 16), (14, 17)):
        if mapping_by_idx[collar_idx]["target_bone"] and not mapping_by_idx[arm_idx]["target_bone"]:
            mapping_by_idx[arm_idx]["target_bone"] = mapping_by_idx[collar_idx]["target_bone"]
            mapping_by_idx[arm_idx]["enabled"] = True
            mapping_by_idx[collar_idx]["target_bone"] = ""
            mapping_by_idx[collar_idx]["enabled"] = False

    # Toe mappings (prefer weighted ToeBase / ball over unweighted leaf Toe_End / ShareBone)
    toe_mappings: list[dict[str, Any]] = []
    for side, parent_idx, slot in (("L", 7, 1), ("R", 8, 3)):
        toe_bone = ""
        if is_reallusion_cc:
            prefix = "l_" if side == "L" else "r_"
            for key in (f"{prefix}toebase", f"{prefix}toe"):
                cand = cc_tokens.get(key, "")
                if cand and cand not in used:
                    toe_bone = cand
                    break
        if not toe_bone:
            toe_bone = _find_best_bone(bones, (r"toe.?base", r"^toe", r"ball", r"toe"), side=side, exclude=used)
        if toe_bone:
            used.add(toe_bone)
        toe_mappings.append({
            "target_bone": toe_bone,
            "parent_smpl_index": parent_idx,
            "contact_slot": slot,
            "side": side,
            "enabled": bool(toe_bone),
            "rotation_offset_deg": [0.0, 0.0, 0.0],
        })

    # Root & torso detection
    # First, inspect real Blender IK constraints (if provided) so pure-IK rigs are recognized cleanly
    raw_ik_constraints: list[dict[str, Any]] = [
        c for c in (inspection.get("ik_constraints") or []) if isinstance(c, dict)
    ]
    ik_target_bones: set[str] = set()
    for c in raw_ik_constraints:
        for k in ("effector_bone", "pole_bone", "pole_driver_bone"):
            bn = str(c.get(k) or "")
            if bn:
                ik_target_bones.add(bn)

    # Pre-classify active intra-armature IK constraints into limbs using mappings or generic 3D anatomy
    def _classify_ik_constraints() -> dict[str, dict[str, Any]]:
        detected_by_limb: dict[str, tuple[int, dict[str, Any]]] = {}
        rest_min_z = float(inspection.get("rest_min_z_m", 0.0) or 0.0)
        rest_h = max(0.5, float(inspection.get("rest_height_m", 1.7) or 1.7))
        rf = inspection.get("rest_forward") or [0.0, -1.0, 0.0]
        fx, fy = float(rf[0]), float(rf[1])
        fnorm = math.hypot(fx, fy) or 1.0
        fx, fy = fx / fnorm, fy / fnorm
        # In Blender Z-up, character left = up (+Z) x forward = (-fy, fx)
        left_x, left_y = -fy, fx

        mapped_bone_to_limb: dict[str, str] = {}
        for idx, limb in (
            (1, "leg_l"), (4, "leg_l"), (7, "leg_l"),
            (2, "leg_r"), (5, "leg_r"), (8, "leg_r"),
            (16, "arm_l"), (18, "arm_l"), (20, "arm_l"),
            (17, "arm_r"), (19, "arm_r"), (21, "arm_r"),
        ):
            tb = mapping_by_idx[idx]["target_bone"]
            if tb:
                mapped_bone_to_limb[tb] = limb

        for con in raw_ik_constraints:
            if float(con.get("influence", 1.0)) < 0.5:
                continue
            eff = str(con.get("effector_bone") or "")
            chain_bones = [str(b) for b in (con.get("chain_bones") or []) if b]
            if not eff or eff not in bone_map or len(chain_bones) < 2:
                continue
            lower_b = chain_bones[0]
            upper_b = chain_bones[1]
            if lower_b not in bone_map or upper_b not in bone_map:
                continue
            low_owner = _normalize_token(lower_b)
            # Skip internal helper chains (e.g. Rigify MCH/ORG) when named IK/FK controls exist
            is_helper_chain = any(tok in low_owner for tok in ("mch-", "org-", "mch_", "org_"))

            limb = mapped_bone_to_limb.get(lower_b) or mapped_bone_to_limb.get(upper_b) or ""
            if not limb:
                side = _detect_side(lower_b) or _detect_side(upper_b) or _detect_side(eff)
                upper_pos = bone_map[upper_b].get("head_world") or [0.0, 0.0, 0.0]
                end_pos = (
                    bone_map[lower_b].get("tail_world")
                    if con.get("use_tail", True)
                    else bone_map[lower_b].get("head_world")
                ) or bone_map[eff].get("head_world") or [0.0, 0.0, 0.0]
                if side is None:
                    proj = float(upper_pos[0]) * left_x + float(upper_pos[1]) * left_y
                    if abs(proj) > 0.02:
                        side = "L" if proj > 0.0 else "R"
                if side is None:
                    continue
                upper_rel_z = (float(upper_pos[2]) - rest_min_z) / rest_h
                end_rel_z = (float(end_pos[2]) - rest_min_z) / rest_h
                if upper_rel_z > 0.65:
                    kind = "arm"
                elif upper_rel_z <= 0.65 and end_rel_z < 0.30:
                    kind = "leg"
                else:
                    continue
                limb = f"{kind}_{side.lower()}"

            is_deform_chain = bool(bone_map[lower_b].get("is_deform")) and bool(bone_map[upper_b].get("is_deform"))
            has_driver = bool(con.get("has_driver"))
            # Score: prefer undriven deform-bone chains (direct pure IK) over helper chains
            score = (30 if is_deform_chain else 0) + (20 if not has_driver else 0) + (0 if is_helper_chain else 15)
            prev = detected_by_limb.get(limb)
            if prev is None or score > prev[0]:
                detected_by_limb[limb] = (
                    score,
                    {
                        "limb": limb,
                        "effector_bone": eff,
                        "pole_bone": str(con.get("pole_driver_bone") or con.get("pole_bone") or ""),
                        "chain_upper_bone": upper_b,
                        "chain_lower_bone": lower_b,
                        "has_driver": has_driver,
                        "is_deform_chain": is_deform_chain,
                        "is_helper_chain": is_helper_chain,
                    },
                )
        return {limb: item for limb, (_, item) in detected_by_limb.items()}

    constraint_ik_by_limb = _classify_ik_constraints()

    # Helper to pick the true skeleton root by hierarchy topology instead of arbitrary alphabetical order
    def _pick_topological_root() -> str:
        children_count: dict[str, int] = {b["name"]: 0 for b in bones}
        for b in bones:
            par = b.get("parent")
            if par and par in children_count:
                children_count[par] += 1

        def _descendant_count(start: str) -> int:
            # Count total descendants via simple DFS over bone_map
            child_map: dict[str, list[str]] = {}
            for bb in bones:
                p = bb.get("parent")
                if p:
                    child_map.setdefault(p, []).append(bb["name"])
            seen: set[str] = set()
            stack = list(child_map.get(start, []))
            while stack:
                cur = stack.pop()
                if cur not in seen:
                    seen.add(cur)
                    stack.extend(child_map.get(cur, []))
            return len(seen)

        top_bones = [b["name"] for b in bones if not b.get("parent")]
        if not top_bones:
            return bones[0]["name"] if bones else ""
        leg_l_up = (constraint_ik_by_limb.get("leg_l") or {}).get("chain_upper_bone", "")
        leg_r_up = (constraint_ik_by_limb.get("leg_r") or {}).get("chain_upper_bone", "")
        ranked: list[tuple[int, int, int, str]] = []
        for name in top_bones:
            is_ik_ctrl = 1 if name in ik_target_bones else 0
            drives_legs = (
                (1 if (leg_l_up and _is_bone_ancestor(bone_map, name, leg_l_up)) else 0)
                + (1 if (leg_r_up and _is_bone_ancestor(bone_map, name, leg_r_up)) else 0)
            )
            desc = _descendant_count(name)
            ranked.append((drives_legs, -is_ik_ctrl, desc, name))
        ranked.sort(reverse=True)
        return ranked[0][3]

    if is_reallusion_cc:
        # In CC4/iClone 8, CC_Base_Hip is the true parent of BOTH upper body (CC_Base_Waist) and
        # lower body (CC_Base_Pelvis -> Thighs). Never drive CC_Base_Pelvis as root/torso!
        hip_bone = cc_tokens.get("hip", "")
        ground_root = ""
        for key in ("rl_boneroot", "boneroot", "bone_root", "root"):
            cand = cc_tokens.get(key, "")
            if cand and cand != hip_bone:
                ground_root = cand
                break
        decouple = False
        if ground_root and hip_bone and ground_root in bone_map and hip_bone in bone_map:
            root_z = bone_map[ground_root]["head_world"][2]
            hip_z = bone_map[hip_bone]["head_world"][2]
            if abs(root_z) < 0.25 and hip_z > 0.35:
                root_bone = ground_root
                torso_bone = hip_bone
                decouple = True
            else:
                root_bone = hip_bone
                torso_bone = ""
        else:
            root_bone = hip_bone or ground_root
            torso_bone = ""
        if not root_bone:
            root_bone = _pick_topological_root()
    else:
        root_bone = _find_best_bone(
            bones,
            (r"^root$", r"^(rl_)?bone_?root$", r"master", r"global", r"^hips?$", r"(^|[._\-])hips?$", r"pelvis", r"cog"),
            side=None,
        )
        if not root_bone:
            root_bone = _pick_topological_root()
        torso_bone = _find_best_bone(
            bones,
            (r"^torso$", r"^hips?$", r"(^|[._\-])hips?$", r"pelvis", r"^cog$"),
            side=None,
            exclude={root_bone},
        )
        # Topological fallback for ground-root + pelvis hierarchy (e.g. non-English pure-IK rigs)
        if not torso_bone and root_bone and root_bone in bone_map:
            root_z = bone_map[root_bone]["head_world"][2]
            leg_l_up = mapping_by_idx[1]["target_bone"] or (constraint_ik_by_limb.get("leg_l") or {}).get("chain_upper_bone", "")
            leg_r_up = mapping_by_idx[2]["target_bone"] or (constraint_ik_by_limb.get("leg_r") or {}).get("chain_upper_bone", "")
            if abs(root_z) < 0.25 and leg_l_up and leg_r_up:
                pelvis_cands = [
                    b["name"]
                    for b in bones
                    if b["name"] != root_bone
                    and b.get("head_world", [0, 0, 0])[2] > 0.35
                    and _is_bone_ancestor(bone_map, root_bone, b["name"])
                    and _is_bone_ancestor(bone_map, b["name"], leg_l_up)
                    and _is_bone_ancestor(bone_map, b["name"], leg_r_up)
                ]
                if pelvis_cands:
                    # Deepest common ancestor of both legs is the pelvis/hips bone
                    pelvis_cands.sort(key=lambda n: bone_map[n].get("depth", 0), reverse=True)
                    torso_bone = pelvis_cands[0]
        # Only treat torso_bone as a decoupled pelvis if root_bone is near ground (z < 0.25) and torso is above it
        decouple = False
        if root_bone and torso_bone and root_bone in bone_map and torso_bone in bone_map:
            root_z = bone_map[root_bone]["head_world"][2]
            torso_z = bone_map[torso_bone]["head_world"][2]
            if abs(root_z) < 0.25 and torso_z > 0.35:
                decouple = True
            else:
                torso_bone = ""

        # Structural safety guard: if the chosen pelvis bone only drives legs (e.g. CC_Base_Pelvis)
        # while its parent drives both spine and legs (e.g. CC_Base_Hip), promote to the parent bone.
        spine1_b = mapping_by_idx[3]["target_bone"]
        thigh_l_b = mapping_by_idx[1]["target_bone"] or (constraint_ik_by_limb.get("leg_l") or {}).get("chain_upper_bone", "")
        driver_key = "torso" if decouple else "root"
        driver_bone = torso_bone if decouple else root_bone
        if driver_bone and spine1_b and thigh_l_b:
            if _is_bone_ancestor(bone_map, driver_bone, thigh_l_b) and not _is_bone_ancestor(bone_map, driver_bone, spine1_b):
                parent_b = str(bone_map.get(driver_bone, {}).get("parent") or "")
                if parent_b and parent_b != root_bone and _is_bone_ancestor(bone_map, parent_b, spine1_b) and _is_bone_ancestor(bone_map, parent_b, thigh_l_b):
                    if driver_key == "torso":
                        torso_bone = parent_b
                    else:
                        root_bone = parent_b

    # Auto-detect IK/FK custom properties
    ik_fk_switches: list[dict[str, Any]] = []
    for bone in bones:
        props = bone.get("custom_properties") or {}
        for prop_name, prop_meta in props.items():
            low_p = prop_name.lower()
            if any(key in low_p for key in ("ik_fk", "fk_ik", "ikfk", "ik/fk", "fk/ik")):
                # Rigify uses IK_FK=1.0 for FK; FK_IK typically uses 0.0 for FK
                recommended = 0.0 if low_p.startswith("fk") else 1.0
                side = _detect_side(bone["name"]) or ""
                low_b = bone["name"].lower()
                limb = "arm" if "arm" in low_b or "hand" in low_b else ("leg" if "thigh" in low_b or "leg" in low_b else "limb")
                if side:
                    limb = f"{limb}_{side.lower()}"
                ik_fk_switches.append({
                    "bone": bone["name"],
                    "property": prop_name,
                    "value": float(recommended),
                    "current_value": float(prop_meta.get("value", recommended)),
                    "limb": limb,
                    "mode": "fk",
                })

    # Auto-detect IK chains (effector + pole + toe_ik + switch) for custom & pure-IK rigs
    def _find_ik_bone(patterns: tuple[str, ...], side: str) -> str:
        cands: list[tuple[int, int, str]] = []
        for bone in bones:
            name = bone["name"]
            if _detect_side(name) != side:
                continue
            low = _normalize_token(name)
            if any(bad in low for bad in ("mch-", "org-", "mch_", "org_", "vis_", "vis.", "wgt", "def-", "def_", "parent", "spin", "heel", "roll", "swing", "tweak")):
                continue
            for rank, pat in enumerate(patterns):
                if re.search(pat, low):
                    prio = (20 if "ik" in low or "pole" in low else 0) - rank * 8
                    cands.append((prio, -len(name), name))
                    break
        if not cands:
            return ""
        cands.sort(reverse=True)
        return cands[0][2]

    sw_by_limb = {sw["limb"]: sw for sw in ik_fk_switches}
    toe_by_side = {t["side"]: t["target_bone"] for t in toe_mappings}
    ik_chains: list[dict[str, Any]] = []
    limb_specs = (
        ("leg_l", "左腿 (Leg L)", "L", 1, 4, 7, (r"foot.?ik", r"ik.?foot", r"leg.?ik", r"ik.?leg", r"ankle.?ik"), (r"thigh.?ik.?target", r"knee.?pole", r"leg.?pole", r"pole.?leg", r"pole.?knee"), (r"toe.?ik", r"ik.?toe")),
        ("leg_r", "右腿 (Leg R)", "R", 2, 5, 8, (r"foot.?ik", r"ik.?foot", r"leg.?ik", r"ik.?leg", r"ankle.?ik"), (r"thigh.?ik.?target", r"knee.?pole", r"leg.?pole", r"pole.?leg", r"pole.?knee"), (r"toe.?ik", r"ik.?toe")),
        ("arm_l", "左臂 (Arm L)", "L", 16, 18, 20, (r"hand.?ik", r"ik.?hand", r"arm.?ik", r"ik.?arm", r"wrist.?ik"), (r"arm.?ik.?target", r"elbow.?pole", r"arm.?pole", r"pole.?arm", r"pole.?elbow"), ()),
        ("arm_r", "右臂 (Arm R)", "R", 17, 19, 21, (r"hand.?ik", r"ik.?hand", r"arm.?ik", r"ik.?arm", r"wrist.?ik"), (r"arm.?ik.?target", r"elbow.?pole", r"arm.?pole", r"pole.?arm", r"pole.?elbow"), ()),
    )
    for limb_key, limb_label, side, up_i, lo_i, end_i, eff_pats, pole_pats, toe_pats in limb_specs:
        sw = sw_by_limb.get(limb_key)
        con_ik = constraint_ik_by_limb.get(limb_key)
        eff_bone = _find_ik_bone(eff_pats, side)
        pole_bone = _find_ik_bone(pole_pats, side)
        toe_ik_bone = _find_ik_bone(toe_pats, side) if toe_pats else ""
        chain_upper = ""
        chain_lower = ""
        ik_type = "fk_snap"

        fk_up = mapping_by_idx[up_i]["target_bone"]
        fk_lo = mapping_by_idx[lo_i]["target_bone"]
        fk_end = mapping_by_idx[end_i]["target_bone"]

        # If a real undriven Blender IK constraint directly controls the limb without an IK/FK switch,
        # treat it as a direct pure-IK chain!
        if con_ik is not None and not con_ik.get("has_driver") and sw is None and not con_ik.get("is_helper_chain"):
            eff_bone = con_ik["effector_bone"]
            pole_bone = con_ik["pole_bone"] or pole_bone
            chain_upper = con_ik["chain_upper_bone"]
            chain_lower = con_ik["chain_lower_bone"]
            ik_type = "direct_ik"
        elif eff_bone:
            if con_ik is not None:
                chain_upper = con_ik.get("chain_upper_bone", "")
                chain_lower = con_ik.get("chain_lower_bone", "")
                if not pole_bone:
                    pole_bone = con_ik.get("pole_bone", "")
            has_fk_triple = bool(fk_up and fk_lo and fk_end)
            ik_type = "fk_snap" if (sw is not None or has_fk_triple) else "direct_ik"

        fk_val = float(sw["value"]) if sw else 1.0
        ik_val = 0.0 if fk_val >= 0.5 else 1.0
        pole_prop = ""
        if sw and sw["bone"] in bone_map:
            props = bone_map[sw["bone"]].get("custom_properties") or {}
            if "pole_vector" in props:
                pole_prop = "pole_vector"
        ik_chains.append({
            "limb": limb_key,
            "label": limb_label,
            "enabled": bool(eff_bone),
            "ik_type": ik_type,
            "effector_bone": eff_bone,
            "pole_bone": pole_bone,
            "toe_ik_bone": toe_ik_bone,
            "chain_upper_bone": chain_upper,
            "chain_lower_bone": chain_lower,
            "drive_rotation": True,
            "fk_upper_bone": fk_up,
            "fk_lower_bone": fk_lo,
            "fk_end_bone": fk_end,
            "fk_toe_bone": toe_by_side.get(side, "") if toe_pats else "",
            "switch_bone": sw["bone"] if sw else "",
            "switch_property": sw["property"] if sw else "IK_FK",
            "ik_value": ik_val,
            "fk_value": fk_val,
            "pole_property": pole_prop,
        })
    ik_caps = summarize_ik_capabilities(ik_chains, ik_fk_switches)

    # Estimate yaw correction if character rest forward differs from -Y
    forward_yaw_deg = _estimate_forward_yaw_deg(inspection)

    # Pure-IK rigs default to their active IK solver mode instead of FK
    default_solver_mode = "fk"
    if ik_caps.get("is_pure_ik"):
        default_solver_mode = "ik" if ik_caps.get("has_arm_ik") else ("ik_legs" if ik_caps.get("has_leg_ik") else "fk")

    hips_l_bone = mapping_by_idx[1]["target_bone"] or (constraint_ik_by_limb.get("leg_l") or {}).get("chain_upper_bone", "")
    hips_r_bone = mapping_by_idx[2]["target_bone"] or (constraint_ik_by_limb.get("leg_r") or {}).get("chain_upper_bone", "")

    default_profile_suffix = "_CC4_FK" if is_reallusion_cc else ("_IK映射" if ik_caps.get("is_pure_ik") else "_FK映射")
    now = _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(timespec="seconds")
    return {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "profile_id": f"profile_{uuid.uuid4().hex[:10]}",
        "name": profile_name or f"{Path(filename).stem}{default_profile_suffix}",
        "created_at": now,
        "updated_at": now,
        "character_model": {
            "model_id": model_id,
            "filename": filename,
            "model_path": model_path,
            "format": Path(filename).suffix.lstrip(".").lower() or "blend",
            "sha256": sha256,
            "armature_name": armature_name,
            "collection_name": collection_name,
            "is_builtin_default": False,
        },
        "solver_mode": default_solver_mode,
        "ik_fk_switches": ik_fk_switches,
        "ik_chains": ik_chains,
        "ik_capabilities": ik_caps,
        "root_config": {
            "root_bone": root_bone,
            "torso_bone": torso_bone,
            "hips_left_bone": hips_l_bone,
            "hips_right_bone": hips_r_bone,
            "decouple_ground_root": decouple,
            "auto_scale_from_legs": True,
            "scale_multiplier": 1.0,
            "height_offset_m": 0.0,
            "forward_yaw_offset_deg": forward_yaw_deg,
            "hip_residual_correction": True,
        },
        "global_tuning": {
            "tip_direction_blend": 1.0,
            "shoulder_weight": 1.0,
            "spine_weight": 1.0,
            "toe_floor_leveling": True,
            "max_toe_pushoff_deg": 40.0,
            "global_rotation_offset_deg": [0.0, 0.0, 0.0],
        },
        "bone_mappings": bone_mappings,
        "toe_mappings": toe_mappings,
        "ik_extension": {
            "reserved": True,
            "foot_ik_enabled": False,
            "hand_ik_enabled": False,
            "targets": {},
        },
    }


def validate_and_normalize_profile(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and fill defaults on a user-edited or imported retarget profile."""
    if not isinstance(raw, dict):
        raise ValueError("Mapping profile must be a JSON object")
    profile = copy.deepcopy(raw)
    profile["schema_version"] = int(profile.get("schema_version", PROFILE_SCHEMA_VERSION))
    profile["profile_id"] = str(profile.get("profile_id") or f"profile_{uuid.uuid4().hex[:10]}").strip()
    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,64}", profile["profile_id"]):
        profile["profile_id"] = f"profile_{uuid.uuid4().hex[:10]}"
    profile["name"] = str(profile.get("name") or profile["profile_id"]).strip()[:120]
    now = _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(timespec="seconds")
    profile.setdefault("created_at", now)
    profile["updated_at"] = now

    char_model = profile.get("character_model")
    if not isinstance(char_model, dict) or not char_model.get("model_path"):
        raise ValueError("Mapping profile is missing character_model.model_path")
    char_model.setdefault("filename", Path(str(char_model["model_path"])).name)
    char_model.setdefault("format", Path(str(char_model["model_path"])).suffix.lstrip(".").lower() or "blend")
    char_model.setdefault("armature_name", "")
    char_model.setdefault("collection_name", None)
    char_model.setdefault("sha256", "")

    profile["solver_mode"] = str(profile.get("solver_mode", "fk")).lower()
    if profile["solver_mode"] == "ik_fk":
        profile["solver_mode"] = "ik_legs"
    if profile["solver_mode"] not in VALID_SOLVER_MODES:
        profile["solver_mode"] = "fk"

    root_cfg = profile.setdefault("root_config", {})
    root_cfg["root_bone"] = str(root_cfg.get("root_bone") or "")
    root_cfg["torso_bone"] = str(root_cfg.get("torso_bone") or "")
    root_cfg["hips_left_bone"] = str(root_cfg.get("hips_left_bone") or "")
    root_cfg["hips_right_bone"] = str(root_cfg.get("hips_right_bone") or "")
    root_cfg["decouple_ground_root"] = bool(root_cfg.get("decouple_ground_root", bool(root_cfg["torso_bone"])))
    root_cfg["auto_scale_from_legs"] = bool(root_cfg.get("auto_scale_from_legs", True))
    root_cfg["scale_multiplier"] = max(0.1, min(5.0, float(root_cfg.get("scale_multiplier", 1.0))))
    root_cfg["height_offset_m"] = max(-2.0, min(2.0, float(root_cfg.get("height_offset_m", 0.0))))
    root_cfg["forward_yaw_offset_deg"] = max(-180.0, min(180.0, float(root_cfg.get("forward_yaw_offset_deg", 0.0))))
    root_cfg["hip_residual_correction"] = bool(root_cfg.get("hip_residual_correction", True))

    tuning = profile.setdefault("global_tuning", {})
    tuning["tip_direction_blend"] = max(0.0, min(1.0, float(tuning.get("tip_direction_blend", 1.0))))
    tuning["shoulder_weight"] = max(0.0, min(2.0, float(tuning.get("shoulder_weight", 1.0))))
    tuning["spine_weight"] = max(0.0, min(2.0, float(tuning.get("spine_weight", 1.0))))
    tuning["toe_floor_leveling"] = bool(tuning.get("toe_floor_leveling", True))
    tuning["max_toe_pushoff_deg"] = max(0.0, min(85.0, float(tuning.get("max_toe_pushoff_deg", 40.0))))
    grot = tuning.get("global_rotation_offset_deg") or [0.0, 0.0, 0.0]
    tuning["global_rotation_offset_deg"] = [float(grot[i]) if i < len(grot) else 0.0 for i in range(3)]

    clean_switches = []
    for sw in profile.get("ik_fk_switches") or []:
        if not isinstance(sw, dict) or not sw.get("bone") or not sw.get("property"):
            continue
        clean_switches.append({
            "bone": str(sw["bone"]),
            "property": str(sw["property"]),
            "value": float(sw.get("value", 1.0)),
            "limb": str(sw.get("limb", "limb")),
            "mode": str(sw.get("mode", "fk")),
        })
    profile["ik_fk_switches"] = clean_switches

    clean_mappings = []
    for item in profile.get("bone_mappings") or []:
        if not isinstance(item, dict):
            continue
        smpl_idx = int(item.get("smpl_index", -1))
        if not 0 <= smpl_idx <= 21:
            continue
        rot = item.get("rotation_offset_deg") or [0.0, 0.0, 0.0]
        signs = item.get("axis_sign") or [1, 1, 1]
        tip_val = item.get("tip_smpl_index")
        tip_blend = item.get("tip_blend")
        clean_mappings.append({
            "smpl_index": smpl_idx,
            "smpl_name": str(item.get("smpl_name") or _SMPL_NAME_BY_INDEX.get(smpl_idx, f"Joint_{smpl_idx}")),
            "target_bone": str(item.get("target_bone") or ""),
            "tip_smpl_index": int(tip_val) if tip_val is not None and str(tip_val) != "" else None,
            "enabled": bool(item.get("enabled", True)) and bool(item.get("target_bone")),
            "rotation_offset_deg": [float(rot[i]) if i < len(rot) else 0.0 for i in range(3)],
            "axis_sign": [-1 if int(signs[i]) < 0 else 1 for i in range(3)] if len(signs) == 3 else [1, 1, 1],
            "tip_blend": max(0.0, min(1.0, float(tip_blend))) if tip_blend is not None and str(tip_blend) != "" else None,
        })
    profile["bone_mappings"] = clean_mappings

    clean_toes = []
    for toe in profile.get("toe_mappings") or []:
        if not isinstance(toe, dict):
            continue
        rot = toe.get("rotation_offset_deg") or [0.0, 0.0, 0.0]
        clean_toes.append({
            "target_bone": str(toe.get("target_bone") or ""),
            "parent_smpl_index": int(toe.get("parent_smpl_index", 7)),
            "contact_slot": int(toe.get("contact_slot", 1)),
            "side": str(toe.get("side") or ("L" if int(toe.get("parent_smpl_index", 7)) == 7 else "R")),
            "enabled": bool(toe.get("enabled", True)) and bool(toe.get("target_bone")),
            "rotation_offset_deg": [float(rot[i]) if i < len(rot) else 0.0 for i in range(3)],
        })
    profile["toe_mappings"] = clean_toes

    # Normalize IK chains (preserve Rigify defaults for older saved Rigify profiles)
    raw_chains = profile.get("ik_chains")
    if not isinstance(raw_chains, list) or not raw_chains:
        has_rigify_switches = any(
            isinstance(sw, dict) and sw.get("bone") in {"thigh_parent.L", "thigh_parent.R"}
            for sw in (profile.get("ik_fk_switches") or [])
        )
        if char_model.get("is_builtin_default") or has_rigify_switches:
            raw_chains = [dict(c) for c in RIGIFY_DEFAULT_IK_CHAINS]
        else:
            raw_chains = []
    clean_chains: list[dict[str, Any]] = []
    for chain in raw_chains:
        if not isinstance(chain, dict) or not chain.get("limb"):
            continue
        eff = str(chain.get("effector_bone") or "").strip()
        ik_type = _infer_ik_chain_type(chain)
        clean_chains.append({
            "limb": str(chain["limb"]),
            "label": str(chain.get("label") or chain["limb"]),
            "enabled": bool(chain.get("enabled", bool(eff))) and bool(eff),
            "ik_type": ik_type,
            "effector_bone": eff,
            "pole_bone": str(chain.get("pole_bone") or "").strip(),
            "toe_ik_bone": str(chain.get("toe_ik_bone") or "").strip(),
            "chain_upper_bone": str(chain.get("chain_upper_bone") or "").strip(),
            "chain_lower_bone": str(chain.get("chain_lower_bone") or "").strip(),
            "drive_rotation": bool(chain.get("drive_rotation", True)),
            "fk_upper_bone": str(chain.get("fk_upper_bone") or "").strip(),
            "fk_lower_bone": str(chain.get("fk_lower_bone") or "").strip(),
            "fk_end_bone": str(chain.get("fk_end_bone") or "").strip(),
            "fk_toe_bone": str(chain.get("fk_toe_bone") or "").strip(),
            "switch_bone": str(chain.get("switch_bone") or "").strip(),
            "switch_property": str(chain.get("switch_property") or "IK_FK").strip(),
            "ik_value": float(chain.get("ik_value", 0.0)),
            "fk_value": float(chain.get("fk_value", 1.0)),
            "pole_property": str(chain.get("pole_property") or "").strip(),
        })
    profile["ik_chains"] = clean_chains
    profile["ik_capabilities"] = summarize_ik_capabilities(clean_chains, clean_switches)
    profile.setdefault("ik_extension", {"reserved": True, "foot_ik_enabled": False, "hand_ik_enabled": False, "targets": {}})
    return profile


def save_profile_file(profiles_dir: Path, profile: dict[str, Any]) -> Path:
    profiles_dir.mkdir(parents=True, exist_ok=True)
    normalized = validate_and_normalize_profile(profile)
    path = profiles_dir / f"{normalized['profile_id']}.retarget.json"
    path.write_text(json.dumps(normalized, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_profile_file(profiles_dir: Path, profile_id: str) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,64}", profile_id):
        raise ValueError(f"Invalid profile_id: {profile_id}")
    path = (profiles_dir / f"{profile_id}.retarget.json").resolve()
    if profiles_dir.resolve() not in path.parents or not path.is_file():
        raise FileNotFoundError(f"Mapping profile not found: {profile_id}")
    return validate_and_normalize_profile(json.loads(path.read_text(encoding="utf-8")))


def list_saved_profiles(profiles_dir: Path) -> list[dict[str, Any]]:
    if not profiles_dir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(profiles_dir.glob("*.retarget.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            data = validate_and_normalize_profile(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        items.append({
            "profile_id": data["profile_id"],
            "name": data["name"],
            "updated_at": data["updated_at"],
            "character_model": data["character_model"],
            "mapped_bones_count": sum(1 for m in data["bone_mappings"] if m["enabled"] and m["target_bone"]),
            "solver_mode": data["solver_mode"],
            "ik_capabilities": data.get("ik_capabilities") or summarize_ik_capabilities(data.get("ik_chains")),
            "file_path": str(path),
        })
    return items
