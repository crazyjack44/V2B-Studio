<div align="center">

<a href="https://www.bilibili.com/video/BV1p2k1zoED4/">
  <img src="assets/hero_banner.png" alt="V2B Studio Hero Banner" width="100%" />
</a>

<br />
<br />

<img src="assets/v2b_icon.png" alt="V2B Studio Icon" width="76" />

# 🎬 V2B Studio — 单目视频直出 3D 白模动画与运镜

**V2B-Studio**

*将电影、电视剧与短视频片段一键转换为可编辑的 Blender 角色白模动画、动作重定向工程与相机运镜资产 —— 支持 P0 动作稳定化（减滑步/防抖动）、PromptHMR / FlowHMR 双推理引擎、画面点选主角、Blender Live Link 无损热同步、CC4/iClone 8 骨架原生映射、本地离线 GPU 推理与 MCP Server*

<br />

**简体中文** · [English](README_EN.md)

<br />

[![Release](https://img.shields.io/badge/Release-v2.3.9-0052FF?style=flat-square&logo=github)](https://github.com/crazyjack44/V2B-Studio/releases/tag/v2.3.9)
[![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0EA5E9?style=flat-square&logo=windows)](https://github.com/crazyjack44/V2B-Studio/releases/tag/v2.3.9)
[![Blender](https://img.shields.io/badge/Blender-4.5%2B%20%7C%205.3-EA7600?style=flat-square&logo=blender)](https://www.blender.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](src/v2b)
[![MCP](https://img.shields.io/badge/MCP-Server%20Ready-7C3AED?style=flat-square)](docs/MCP_SETUP_GUIDE.md)
[![License](https://img.shields.io/badge/License-Non--Commercial-DC2626?style=flat-square)](LICENSE)
[![Stars](https://img.shields.io/github/stars/crazyjack44/V2B-Studio?style=flat-square&color=1D6FFF)](https://github.com/crazyjack44/V2B-Studio/stargazers)
[![Bilibili 宣传片](https://img.shields.io/badge/%E5%AE%A3%E4%BC%A0%E7%89%87-Bilibili-FB7299?style=flat-square&logo=bilibili&logoColor=white)](https://www.bilibili.com/video/BV1p2k1zoED4/)

<br />

[宣传视频](#-宣传视频) · [下载安装](#-下载安装) · [v2.3.9 更新亮点](#-v239-更新亮点) · [模型权重](#-模型权重下载) · [MCP 接入](#-mcp-server-接入) · [核心功能](#-核心功能) · [源码结构](#-源码结构) · [运行环境](#-运行环境要求) · [许可协议](#-许可协议) · [赞赏支持](#-赞赏支持)

</div>

---

## 🎥 宣传视频

<div align="center">

<a href="https://www.bilibili.com/video/BV1p2k1zoED4/">
  <img src="assets/promo_preview.gif" alt="V2B Studio Promo Preview" width="88%" />
</a>

<br />

[![Watch on Bilibili](https://img.shields.io/badge/%E2%96%B6%20%E5%89%8D%E5%BE%80%20Bilibili%20%E8%A7%82%E7%9C%8B%E5%AE%8C%E6%95%B4%E9%AB%98%E6%B8%85%E5%AE%A3%E4%BC%A0%E7%89%87-FB7299?style=for-the-badge&logo=bilibili&logoColor=white)](https://www.bilibili.com/video/BV1p2k1zoED4/)

</div>

---

## 📦 下载安装

本仓库在 **[Releases (v2.3.9)](https://github.com/crazyjack44/V2B-Studio/releases/tag/v2.3.9)** 直接提供已打包好的 Windows x64 桌面端程序，开箱即用（默认将下载的权重、环境与工程数据存放在程序同级 `data/` 目录）：

| 发布文件 | 类型 | 说明 |
| --- | --- | --- |
| [**`V2B-Studio-Setup-2.3.9.exe`**](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.3.9/V2B-Studio-Setup-2.3.9.exe) | 安装程序（推荐） | 标准 Windows x64 安装向导，支持自定义安装目录、覆盖升级自动保护 `data/` 并自动创建快捷方式 |
| [**`V2B-Studio-2.3.9-win-x64-portable.zip`**](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.3.9/V2B-Studio-2.3.9-win-x64-portable.zip) | 免安装便携版 | 解压至**纯英文路径**后直接双击 `V2B Studio.exe` 启动 |
| [**Bilibili 宣传片 (`BV1p2k1zoED4`)**](https://www.bilibili.com/video/BV1p2k1zoED4/) | 在线宣传片 | 前往 B 站在线观看完整演示视频（另提供 [MP4 原片下载](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.2.0/V2B_Studio_Promo.mp4)） |

---

## 🆕 v2.3.9 更新亮点

- **🧩 免安装 `chumpy` 兼容（v2.3.9）**：优化 `SMPL_NEUTRAL.pkl` 旧版本导入问题，无需额外安装老旧 `chumpy` 包即可直接加载 SMPL 官网原版及纯 NumPy 清洗版文件。
- **🔄 修复 Windows 一键自动更新与 NSIS 安装包 `data/` 保护（v2.3.7）**：修复更新脚本启动时序、NSIS 空格路径 `/D=` 截断与便携版覆盖问题，安装前同盘原子保护 `data/`、更新后校验 `app.asar` 版本。

- **⚡ 修复 `xformers` 冲突与 RTX 50 系 SDPA 回退崩溃（v2.3.4）**：修复 Windows / CUDA 12.8 环境下因残缺或不兼容 `xformers` 导致的 `cannot import name 'memory_efficient_attention' / 'unbind'` 报错以及 Blackwell（RTX 50 系）导入顺序缺陷；SDPA 兼容层补齐 `memory_efficient_attention` 与 `unbind` 并在导入 PromptHMR 前主动校验接管，一键配置改为默认直接使用 PyTorch 原生 CUDA SDPA（老用户一键升级即可免重装修复）。
- **🚀 新增可选 FlowHMR 双推理引擎（v2.3.4）**：完整保留 PromptHMR 为默认引擎，同时新增独立子进程隔离的 **FlowHMR** 可选高精度推理引擎，支持全局切换及步骤 2 按镜头独立指定引擎并统一汇入多镜头 `master_integrated.blend`。
- **🦶 P0 动作稳定化管线（减滑步 / 降抖动 / 防穿地）（v2.3.3）**：新增 `motion_stabilizer.py`，集成 One-Euro 滤波（根节点位移 + SO(3) SLERP 关节旋转）、静机深度与视线射线稳定、速度/高度双判据脚部触地检测、带缓入缓出的支撑脚锁定及地面防穿透约束；打通跟踪置信度导出与 Blender 侧脚锁 IK 精修，显著改善滑步与高频抖动。
- **🎞️ 多镜头整合工程默认 Video Editing 预览界面（v2.3.3）**：多镜头导出的 `master_integrated.blend` 保持 `Master_Sequence` 为默认激活场景，自动将默认工作区切为 `Video Editing`（`SEQUENCER_PREVIEW` 实时预览 + `SCENES` 大纲视图 + VSE 片段显式绑定相机），并保留一份 3D `Layout` 工作区方便切入单镜头编辑，彻底解决双击打开看似“空工程”的困惑。
- **📦 PromptHMR 离线加载修复与缺件诊断（v2.3.3）**：自动为 PromptHMR 源码打离线补丁（避免推理阶段访问 HuggingFace/OpenCLIP），直接从 `checkpoint.ckpt` 提取缺失的 `smplx2smpl_joints.npy`；新增 `MISSING_BODY_MODEL_FILES` 结构化错误提示；多镜头任务在清理临时目录前持久化保存 `failed_shots_logs/` 与 `failed_shots_report.json`。
- **🎥 近静态浅景深镜头自动路由（v2.3.3）**：自动识别低视差近静态/半身特写镜头（`near_static_low_parallax`）并直通 `tripod_pan`，跳过脆弱的 COLMAP 求解，避免半身镜头出现虚假平移漂移。
- **🦵 纯 IK 骨架原生直接驱动与一键检查更新（v2.3.1）**：支持 Blender 内部纯 IK 骨架（`direct_ik`）直接驱动与四肢方向对齐误差检测；内置轻量在线更新检测与无损保留 `data/` 目录的一键自动升级。
- **🎯 画面点选主角 / Blender Live Link / CC4 骨架映射（v2.3.0）**：支持步骤 2 画布点选主角去除路人、零依赖 Blender Live Link 热同步插件、Reallusion CC4/iClone 8 原生自动映射与 RTX 50 系 / CUDA 12.8 SDPA 回退。

---

## 🤖 MCP Server 接入

V2B Studio 内置标准 **Model Context Protocol (MCP)** 服务端（`src/v2b/mcp_server.py`），支持接入 **Antigravity / Claude Desktop / Cursor** 等 AI 客户端，通过自然语言完成视频预检、多镜头导出、动作重定向预览、秒级重烘焙与 Blender Live Link 热同步。

### 1. 安装依赖

```powershell
python -m pip install mcp
```

### 2. 客户端配置示例（`stdio` 模式）

```json
{
  "mcpServers": {
    "v2b-studio": {
      "command": "python",
      "args": ["-m", "v2b.mcp_server"],
      "cwd": "path/to/V2B-Studio",
      "env": {
        "PYTHONPATH": "path/to/V2B-Studio/src"
      }
    }
  }
}
```

> 也支持 HTTP 模式启动：`python -m v2b.mcp_server --transport streamable-http --host 127.0.0.1 --port 8765`

### 3. 核心 MCP 工具能力

| 能力分组 | 代表工具 | 典型自然语言指令 |
| --- | --- | --- |
| 环境与预检 | `v2b_health`、`v2b_preflight_video` | “检查 Blender 与 GPU 环境，并检测这段 MP4 的切镜点” |
| 异步导出任务 | `v2b_run_video_job`、`v2b_run_multi_shot_job`、`v2b_get_job_status` | “把这个视频导出为 Blender 白模与运镜工程，并跟踪进度” |
| 重定向与重烘 | `v2b_inspect_character_model`、`v2b_preview_retarget`、`v2b_rebake_job` | “渲染这个角色的站姿三视图预览，确认无误后重烘焙刚才的任务” |
| Blender Live Link | `v2b_blender_live_status`、`v2b_sync_to_live_blender` | “检查本机 Blender 连接状态，把刚生成的工程热同步进去” |

完整参数与 18 个 Tools / 5 个 Resources 清单见 [MCP 接入指南](docs/MCP_SETUP_GUIDE.md)。

---

## ✨ 核心功能

- **🎞️ 多镜头视频智能切分与画面点选主角**：支持长视频自动镜头检测、时间轴微调与画布点选主角/去路人，按镜头独立重建相机坐标系与目标角色轨迹。
- **🧍 多人追踪、双引擎 3D 人体恢复与 P0 动作稳定化**：支持默认 PromptHMR 与可选 FlowHMR 双推理引擎（支持全局及按镜头独立切换），结合目标检测、ByteTrack 跨帧身份维持与 One-Euro / 脚部触地锁定后处理，支持单人文字提示词、遮挡轨迹拼接与 PyTorch 原生 SDPA 加速回退。
- **🎥 背景稀疏特征运镜恢复**：自动排除前景人物掩码，基于 COLMAP 稀疏背景重建与近静态/三脚架自适应路由恢复真实相机位姿与焦距，与人物和参考地面处于同一世界坐标系。
- **🦴 Retarget Studio 动作重定向**：支持导入 Rigify、Reallusion CC4/iClone 8、Mixamo、UE5-Blender-Rig、Quaternius 等自定义 `.blend` / `.fbx` 角色模型，提供自动骨骼映射、纯 IK / FK→IK 切换、多角度转向预览、朝向偏差诊断与秒级重烘焙。
- **⚡ Blender Live Link 与可编辑工程导出**：支持一键热同步至正在运行的 Blender，或独立导出 `master_integrated.blend`（多镜头默认直达 Video Editing 剪辑预览，含人物动画 + 恢复相机 + 参考地面 + 原片相机参考图）。

---

## 📂 源码结构

仓库中公开了核心 Python 管线与后端服务源码：

```text
src/v2b/
├── __init__.py                 # 包入口与版本元数据
├── __main__.py                 # CLI 命令行入口
├── mcp_server.py               # Model Context Protocol (MCP) 服务端（18 Tools / 5 Resources）
├── api/
│   └── server.py               # 本地 Web UI、异步任务、点选检测、Live Link 与重定向 API 服务
├── core/
│   ├── base_stage.py           # 管线阶段抽象基类与显存预算管理
│   ├── contracts.py            # 相机、人体轨迹、场景与导出清单数据契约
│   └── pipeline_orchestrator.py# 端到端多阶段编排、失败日志持久化与 Blender 导出验证调度
└── modules/
    ├── actor_picker.py         # 画面单帧人物检测缓存与点选主角轨迹匹配
    ├── blender_live_link.py    # Blender Live Link 状态探测、热同步与插件一键安装
    ├── motion_stabilizer.py    # P0 动作稳定化（One-Euro 滤波、脚部触地锁定、地面防穿地）
    ├── pose_engines.py         # PromptHMR / FlowHMR 双引擎注册、路由与健康检查
    ├── flowhmr_cache.py        # FlowHMR 推理缓存读取与统一坐标转换
    ├── flowhmr_video.py        # FlowHMR 独立子进程推理封装
    ├── video_validator.py      # 输入视频格式校验与结构化错误诊断
    ├── video_slicer.py         # 多镜头切分与片段裁剪
    ├── weights_downloader.py   # PromptHMR 权重检测、离线源码修补、关节映射提取与镜像下载
    ├── prompthmr_cache.py      # 逐帧推理缓存加载、世界坐标对齐与动作稳定化接入
    ├── prompthmr_video.py      # PromptHMR 推理调用封装
    ├── background_camera.py    # 前景掩码排除、近静态低视差路由与 COLMAP 背景相机求解
    ├── track_stitcher.py       # 多人跨帧轨迹拼接、遮挡桥接与低置信度平滑
    ├── retarget_profile.py     # Rigify / CC4 / Mixamo / 纯 IK 骨架重定向配置与转向检验
    ├── retarget_studio_service.py # Retarget Studio 骨骼检视与多角度预览渲染服务
    ├── camera_solver.py        # 相机轨迹求解模块
    ├── pose_extractor.py       # 人体姿态提取适配门面
    ├── scene_reconstructor.py  # 参考地面与场景白模重建
    ├── human3r_adapter.py      # 多人 4D 轨迹适配器
    └── gvhmr_adapter.py        # 历史 GVHMR 适配器
```

---

## 💻 运行环境要求

- **操作系统**：Windows 10 / 11 (64-bit)
- **GPU**：推荐 NVIDIA RTX 显卡（8GB+ 显存，支持 CUDA；兼容 RTX 50 系 / CUDA 12.8）
- **Blender**：建议安装 **Blender 4.5+**（已在 Blender 5.3 验证通过）
- **首次启动配置**：打开桌面端应用后会自动进入环境配置向导，可一键检测 15 项必需推理依赖或指定本地 Blender / Python 路径。外部深度学习模型权重（PromptHMR / FlowHMR / SMPL-X / YOLO）需按照各自上游开源或非商业许可协议自行获取。
- **角色模型说明**：本仓库与 Release 安装包不含预设私有角色 `.blend` 文件，启动后可在 **Retarget Studio** 中直接导入开源角色（如 [UE5-Blender-Rig](https://github.com/cjmlima/UE5-Blender-Rig) CC0、[Quaternius](https://quaternius.com) CC0）或任意自定义 `.blend` / `.fbx`（含 CC4 / iClone 8 / Mixamo / Rigify）绑定模型。

---

## 🧩 模型权重下载

V2B Studio 支持在应用内**一键自动下载公开权重**（优先从 ModelScope / Hugging Face 镜像直连拉取并支持 HTTP 断点续传；如镜像不可用，向导与弹窗均提供 Google Drive 官方入口）：
- **桌面端向导 / Web UI**：点击右上角 **模型权重**（或配置向导第 ⑤ 步）中的 **一键下载公开权重** 按钮（打包版默认保存在 `<exe所在目录>/data/weights/PromptHMR`）。
- **命令行**：

```powershell
$env:PYTHONPATH = "src"
python -m v2b.modules.weights_downloader --dest weights/PromptHMR
```

### 部分权重官方链接参考

| 权重内容 | 存放路径 | 获取方式与官方链接 |
| --- | --- | --- |
| **PromptHMR 推理源码** | `prompt_hmr/` | [yufu-wang/PromptHMR](https://github.com/yufu-wang/PromptHMR)（支持一键下载） |
| **PromptHMR 主模型权重**（`checkpoint.ckpt`） | `data/pretrain/phmr/` | [Google Drive 权重目录](https://drive.google.com/drive/folders/1EQ7arZz135T-WpxkS_K1R_hjZp3prh-y?usp=share_link) · [官方 fetch_data.sh](https://github.com/yufu-wang/PromptHMR/blob/main/scripts/fetch_data.sh)（优先 ModelScope 一键下载） |
| **YOLOv8x 检测权重**（`yolov8x.pt`） | `data/pretrain/` | [Ultralytics Releases](https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8x.pt)（优先 ModelScope / HF 一键下载） |
| **SMPL 映射补充参数**（`smpl_mean_params.npz`、`smplx2smpl.pkl`） | `data/`、`data/body_models/` | [Google Drive 补充目录](https://drive.google.com/drive/folders/1JU7CuU2rKkwD7WWjvSZJKpQFFk_Z6NL7?usp=share_link) · [smplx 补充文件](https://drive.google.com/file/d/1v9Qy7ZXWcTM8_a9K2nSLyyVrJMFYcUOk/view)（优先 HF 镜像一键下载） |
| **SMPL-X 人体模型**（`SMPLX_NEUTRAL.npz`） | `data/body_models/smplx/` | [SMPL-X 官网](https://smpl-x.is.tue.mpg.de/)（需免费注册登录） |
| **SMPL 人体模型**（`SMPL_NEUTRAL.pkl`） | `data/body_models/smpl/` | [SMPL 官网](https://smpl.is.tue.mpg.de/)（需免费注册登录） |

---

## 📄 许可协议

本项目采用 **[非商用许可协议 (Non-Commercial Software License)](LICENSE)** 发布：

- **允许用途**：个人学习、非盈利创作测试、评测及学术/科研研究，允许在保留 `LICENSE` 及原始版权声明的前提下修改和非商业分发。
- **禁止商用**：未经版权方事先书面授权，**严禁**将本软件（包括源码、安装包、脚本及衍生作品）用于任何直接或间接商业用途（如商业销售、商业影视/游戏/广告项目交付、商业 SaaS/云服务或 API 接入等）。
- **第三方声明**：PromptHMR、FlowHMR、SMPL-X、SMPL、YOLOv8、PyCOLMAP、Blender 等外部模型权重与依赖组件均适用其各自上游许可协议，使用前请自行遵守。

---

## ☕ 赞赏支持

<div align="center">

**如果有用的话，请我喝杯咖啡吧 ☕**

<br />

<img src="assets/wechat_sponsor.jpg" alt="微信赞赏码" width="260" />

</div>
