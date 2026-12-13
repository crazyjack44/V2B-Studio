"""
src/v2b/core/contracts.py
=========================
[L1 架构层 Architecture Tier]

定义全管线跨阶段、跨语言（Python <-> C++17 <-> Blender bpy <-> TypeScript UI）
强类型数据契约。全线统一采用 Human3R-FP16 作为核心 4D 联合重建引擎，
覆盖单人 4D 人景强对齐 (1 人) 与多人 4D 交互防穿模 (2~8 人)。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class AgentTier(str, Enum):
    L1_ARCH = "L1-Arch"
    L2_CORE = "L2-Core"
    L3_FOUNDATION = "L3-Foundation"
    L4_QA = "L4-QA"


class CaptureMode(str, Enum):
    """视频人物捕捉模式：全线由 Human3R-FP16 统一驱动（单人 1 人 / 多人 2~8 人）。"""
    SINGLE_PERSON = "single"
    MULTI_PERSON = "multi"


class PoseEngineType(str, Enum):
    HUMAN3R_FP16 = "Human3R-FP16"
    GVHMR_FP16 = "GVHMR-FP16"  # 遗留兼容标识
    PROMPTHMR = "PromptHMR"
    FLOWHMR = "FlowHMR"


class PrimitiveShape(str, Enum):
    PLANE = "PLANE"
    CUBE = "CUBE"
    CYLINDER = "CYLINDER"


class SemanticRole(str, Enum):
    GROUND = "GROUND"
    WALL = "WALL"
    STATIC_PROP = "STATIC_PROP"
    PLATFORM = "PLATFORM"


SMPL_24_JOINTS: tuple[str, ...] = (
    "Pelvis",
    "L_Hip",
    "R_Hip",
    "Spine1",
    "L_Knee",
    "R_Knee",
    "Spine2",
    "L_Ankle",
    "R_Ankle",
    "Spine3",
    "L_Foot",
    "R_Foot",
    "Neck",
    "L_Collar",
    "R_Collar",
    "Head",
    "L_Shoulder",
    "R_Shoulder",
    "L_Elbow",
    "R_Elbow",
    "L_Wrist",
    "R_Wrist",
    "L_Hand",
    "R_Hand",
)

SMPL_24_PARENTS: tuple[int, ...] = (
    -1,  # 0: Pelvis (Root)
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


@dataclass
class HardwareProfileContract:
    """RTX 5060 8GB VRAM 硬件预算与 Human3R 统一 4D 调度配置契约。"""
    gpu_name: str = "NVIDIA GeForce RTX 5060 (8GB VRAM)"
    total_vram_mb: int = 8192
    hard_limit_vram_mb: int = 6500
    precision: str = "fp16"
    sliding_window_size: int = 64
    sliding_window_overlap: int = 8
    use_cpp_scene_fitting: bool = True
    capture_mode: str = CaptureMode.SINGLE_PERSON.value
    max_humans: int = 1


@dataclass
class VideoMetadataContract:
    """输入视频基础元数据契约。"""
    video_path: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_sec: float


@dataclass
class CameraFramePose:
    """单帧相机 6DoF 位姿（Blender 世界坐标系：+X 右, +Y 前, +Z 上）。"""
    frame_index: int
    location: list[float]          # [x, y, z] 米
    rotation_euler: list[float]    # [rx, ry, rz] 弧度
    matrix_4x4: list[list[float]]  # 4x4 Camera-to-World 齐次矩阵
    intrinsics_px: list[list[float]] | None = None


@dataclass
class CameraTrackContract:
    """Stage 1 相机与深度反求产物契约。"""
    fps: float
    width: int
    height: int
    focal_length_mm: float
    sensor_width_mm: float = 36.0
    frames: list[CameraFramePose] = field(default_factory=list)
    depth_archive_path: str = ""
    reconstruction: dict[str, Any] | None = None


@dataclass
class SkeletonFramePose:
    """单帧世界坐标系下的人偶姿态数据。"""
    frame_index: int
    root_translation: list[float]              # [x, y, z] 骨盆世界坐标
    joint_positions_world: list[list[float]]   # 24 x [x, y, z] 关节世界坐标
    joint_rotations_quat: list[list[float]]    # 24 x [w, x, y, z] 局部旋转四元数
    foot_contact: list[bool]                   # [L_Heel, L_Toe, R_Heel, R_Toe]


@dataclass
class CharacterActorTrack:
    """
    单个被追踪人物角色的世界空间骨骼动画轨迹。
    在单人模式 (GVHMR) 下包含 1 个 Actor；
    在多人模式 (Human3R) 下包含多个共享同一度量世界坐标系的 Actor。
    """
    actor_id: str
    track_index: int
    mannequin_height_m: float = 1.75
    clay_color_rgba: list[float] = field(default_factory=lambda: [0.88, 0.85, 0.80, 1.0])
    frames: list[SkeletonFramePose] = field(default_factory=list)


@dataclass
class CharacterPoseContract:
    """
    Stage 2 人物姿态解算产物契约（全线由 Human3R-FP16 驱动木偶人 Mannequin）。
    - capture_mode == "single" (max_humans = 1) -> Human3R 单人 4D 人景强对齐模式 (零尺度漂移)
    - capture_mode == "multi"  (max_humans >= 2) -> Human3R 多人 4D 交互防穿模模式
    - `frames` 始终保留主角色 (Actor 0) 的帧序列以确保向后兼容。
    """
    skeleton_standard: str = "SMPL_24"
    capture_mode: str = CaptureMode.SINGLE_PERSON.value
    pose_engine: str = PoseEngineType.HUMAN3R_FP16.value
    actor_count: int = 1
    joint_names: list[str] = field(default_factory=lambda: list(SMPL_24_JOINTS))
    parent_indices: list[int] = field(default_factory=lambda: list(SMPL_24_PARENTS))
    mannequin_height_m: float = 1.75
    fps: float = 24.0
    frames: list[SkeletonFramePose] = field(default_factory=list)
    actors: list[CharacterActorTrack] = field(default_factory=list)
    rotation_space: str = "blender_world_joint_positions"


@dataclass
class ScenePrimitive:
    """由 C++17 RANSAC / PCA OBB 提取的单个简单几何白模结构。"""
    primitive_id: str
    shape_type: str              # PLANE | CUBE | CYLINDER
    semantic_role: str           # GROUND | WALL | STATIC_PROP | PLATFORM
    location: list[float]        # [x, y, z] 中心坐标 (m)
    rotation_euler: list[float]  # [rx, ry, rz] 欧拉角 (rad)
    scale: list[float]           # [sx, sy, sz] 半尺寸 (m)
    inlier_ratio: float = 1.0
    vertex_color: list[float] = field(default_factory=lambda: [0.82, 0.82, 0.84, 1.0])


@dataclass
class SceneBlockoutContract:
    """Stage 3 场景简单几何白模化产物契约（含人物走位走廊净空剔除统计）。"""
    primitives: list[ScenePrimitive] = field(default_factory=list)
    point_cloud_count: int = 0
    carved_dynamic_points: int = 0
    cpp_accelerated: bool = True
    reconstruction: dict = field(default_factory=dict)


@dataclass
class StageTelemetry:
    """单阶段执行与 8GB 显存审计遥测记录。"""
    stage_name: str
    agent_tier: str
    owner_model: str
    peak_vram_mb: float
    vram_after_purge_mb: float
    duration_ms: float
    status: str = "SUCCESS"


@dataclass
class BlenderAssetBundle:
    """
    Stage 4 最终输出的 Blender 主工程与辅助文件契约：
    - master_integrated_blend: 整合好 [参考地面 + 单/多人木偶姿态 + 相机 + 视频参考 + AI 合成节点] 的主资产 (.blend)
    """
    master_integrated_blend: str
    scene_blockout_obj: str
    character_pose_json: str
    blender_builder_script: str
    blender_cli_executed: bool = False
    character_template_sha256: str = ""
    blender_validation_json: str = ""
    character_pose_blend: str = ""
    scene_blockout_blend: str = ""


@dataclass
class PipelineManifest:
    """全管线顶层总清单契约 (序列化为 pipeline_manifest.json)。"""
    job_id: str
    hardware: HardwareProfileContract
    video_meta: VideoMetadataContract
    camera_track: CameraTrackContract
    character_pose: CharacterPoseContract
    scene_blockout: SceneBlockoutContract
    assets: BlenderAssetBundle
    telemetry: list[StageTelemetry] = field(default_factory=list)
    run_mode: str = "demo"
    source_video_ref: str | None = None
    export_options: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return target
