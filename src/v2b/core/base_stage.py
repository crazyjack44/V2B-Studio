"""
src/v2b/core/base_stage.py
==========================
[L1 架构层 Architecture Tier]

定义面向 RTX 5060 (8GB VRAM) 的显存时分复用管理器 `VRAMBudgetManager`
以及所有 L2 算法阶段必须继承的抽象基类 `AbstractPipelineStage`。
"""

from __future__ import annotations

import abc
import gc
import time
from typing import Any, Generator, Generic, TypeVar

from .contracts import AgentTier, HardwareProfileContract, StageTelemetry

TIn = TypeVar("TIn")
TOut = TypeVar("TOut")


class VRAMOverflowError(RuntimeError):
    """当单阶段显存申请或峰值超过 RTX 5060 8GB 安全红线 (6500 MB) 时抛出。"""


class JobCancelledError(RuntimeError):
    """当用户主动取消正在执行的管线任务时抛出。"""


class VRAMBudgetManager:
    """
    RTX 5060 (8GB VRAM) 显存守卫与滑动窗口分块控制器。
    确保任何深度学习阶段不会与其他阶段同时驻留显存，并在阶段退出时强制回收。
    """

    def __init__(self, profile: HardwareProfileContract | None = None) -> None:
        self.profile = profile or HardwareProfileContract()
        self._simulated_allocated_mb: float = 280.0  # 基础运行时上下文开销
        self._peak_stage_mb: float = self._simulated_allocated_mb

    def query_current_vram_mb(self) -> float:
        """查询当前实际或受控模拟的 GPU 显存占用 (MB)。"""
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
                return max(allocated, self._simulated_allocated_mb)
        except ImportError:
            pass
        return self._simulated_allocated_mb

    def allocate_budget(self, stage_name: str, requested_mb: float) -> None:
        """在进入模型加载前校验是否超出 RTX 5060 8GB 硬上限 (6500 MB)。"""
        projected = self._simulated_allocated_mb + requested_mb
        if projected > self.profile.hard_limit_vram_mb:
            raise VRAMOverflowError(
                f"[VRAMGuard] Stage '{stage_name}' requested {requested_mb:.1f} MB "
                f"(Projected: {projected:.1f} MB > Hard Limit: {self.profile.hard_limit_vram_mb} MB "
                f"on {self.profile.gpu_name})."
            )
        self._simulated_allocated_mb = projected
        self._peak_stage_mb = max(self._peak_stage_mb, projected)

    def offload_and_purge(self) -> float:
        """阶段结束时强制卸载模型权重、清理 Python 引用并清空 CUDA 缓存。"""
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        # 恢复至基础驱动预留水位
        self._simulated_allocated_mb = 280.0
        return self.query_current_vram_mb()

    def compute_effective_window_size(self) -> int:
        """
        面向 RTX 5060 (8GB VRAM) 的 Human3R 统一自适应滑动窗口帧长计算器：
        - 1 人模式 (单人 4D): 默认 64 帧 (平滑性最好)
        - 2 人模式 (双人交互): 48 帧
        - 3 人模式 (三人同屏): 32 帧
        - 4 人+ 模式 (多人群像): 24 帧
        保证显存占用恒定安全 (<= 5500 MB)。
        """
        base_win = max(8, self.profile.sliding_window_size)
        humans = max(1, self.profile.max_humans)
        if humans == 1:
            return min(base_win, 64)
        adaptive_win = max(24, min(64, 96 // humans))
        return min(base_win, adaptive_win)

    def iter_sliding_windows(
        self, total_frames: int
    ) -> Generator[tuple[int, int], None, None]:
        """
        将长视频切分为固定大小的重叠窗口 (默认单人 window=64, 多人自适应 window=24..48, overlap=8)，
        保证显存占用恒定，不随视频总帧数或同屏人数失控增长。
        """
        win = self.compute_effective_window_size()
        overlap = max(0, min(win // 2, self.profile.sliding_window_overlap))
        step = max(1, win - overlap)

        start = 0
        while start < total_frames:
            end = min(total_frames, start + win)
            yield start, end
            if end >= total_frames:
                break
            start += step


class AbstractPipelineStage(abc.ABC, Generic[TIn, TOut]):
    """
    L1 管线阶段抽象基类。
    所有 L2 核心层算法模块（CameraSolver / PoseExtractor / SceneReconstructor / BlenderCompiler）
    必须继承此类并实现生命周期方法。
    """

    stage_name: str = "UnnamedStage"
    agent_tier: AgentTier = AgentTier.L2_CORE
    owner_model: str = "Local Python Runtime"
    estimated_vram_mb: float = 0.0

    def __init__(self, vram_manager: VRAMBudgetManager) -> None:
        self.vram_manager = vram_manager
        self._last_telemetry: StageTelemetry | None = None

    @abc.abstractmethod
    def setup_model(self) -> None:
        """加载权重或初始化 C++/子进程上下文。"""

    @abc.abstractmethod
    def execute_stage(self, payload: TIn) -> TOut:
        """执行阶段核心计算逻辑。"""

    def teardown_vram(self) -> float:
        """卸载模型并释放显存。子类可覆写以删除特定张量引用。"""
        return self.vram_manager.offload_and_purge()

    def run(self, payload: TIn) -> tuple[TOut, StageTelemetry]:
        """标准模板方法：配额申请 -> 模型加载 -> 核心推理 -> 强制显存回收 -> 审计记录。"""
        t0 = time.perf_counter()
        self.vram_manager._peak_stage_mb = self.vram_manager.query_current_vram_mb()
        self.vram_manager.allocate_budget(self.stage_name, self.estimated_vram_mb)

        try:
            self.setup_model()
            output = self.execute_stage(payload)
            peak_mb = self.vram_manager._peak_stage_mb
        finally:
            after_purge_mb = self.teardown_vram()

        duration_ms = (time.perf_counter() - t0) * 1000.0
        telemetry = StageTelemetry(
            stage_name=self.stage_name,
            agent_tier=self.agent_tier.value,
            owner_model=self.owner_model,
            peak_vram_mb=round(peak_mb, 2),
            vram_after_purge_mb=round(after_purge_mb, 2),
            duration_ms=round(duration_ms, 2),
            status="SUCCESS",
        )
        self._last_telemetry = telemetry
        return output, telemetry
