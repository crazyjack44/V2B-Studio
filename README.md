<div align="center">

<a href="https://github.com/crazyjack44/V2B-Studio/releases/download/v2.2.0/V2B_Studio_Promo.mp4">
  <img src="assets/hero_banner.png" alt="V2B Studio Hero Banner" width="100%" />
</a>

<br />
<br />

<img src="assets/v2b_icon.png" alt="V2B Studio Icon" width="76" />

# 🎬 V2B Studio — 单目视频直出 3D 白模动画与运镜

**V2B-Studio**

*将电影、电视剧与短视频片段一键转换为可编辑的 Blender 角色白模动画、动作重定向工程与相机运镜资产 —— 支持本地离线 GPU 推理、多镜头切分、多人追踪与 Retarget Studio 实时预览*

<br />

**简体中文** · [English](README_EN.md)

<br />

[![Release](https://img.shields.io/badge/Release-v2.2.0-0052FF?style=flat-square&logo=github)](https://github.com/crazyjack44/V2B-Studio/releases/tag/v2.2.0)
[![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0EA5E9?style=flat-square&logo=windows)](https://github.com/crazyjack44/V2B-Studio/releases/tag/v2.2.0)
[![Blender](https://img.shields.io/badge/Blender-4.5%2B%20%7C%205.3-EA7600?style=flat-square&logo=blender)](https://www.blender.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](src/v2b)
[![MCP](https://img.shields.io/badge/MCP-Server%20Ready-7C3AED?style=flat-square)](docs/MCP_SETUP_GUIDE.md)
[![License](https://img.shields.io/badge/License-Non--Commercial-DC2626?style=flat-square)](LICENSE)
[![Stars](https://img.shields.io/github/stars/crazyjack44/V2B-Studio?style=flat-square&color=1D6FFF)](https://github.com/crazyjack44/V2B-Studio/stargazers)
[![Promo Video](https://img.shields.io/badge/%E5%AE%A3%E4%BC%A0%E7%89%87-1080p%2060fps-059669?style=flat-square&logo=youtube)](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.2.0/V2B_Studio_Promo.mp4)

<br />

[宣传视频](#-宣传视频) · [下载安装](#-下载安装) · [模型权重](#-模型权重下载) · [MCP 接入](#-mcp-server-接入) · [核心功能](#-核心功能) · [源码结构](#-源码结构) · [运行环境](#-运行环境要求) · [许可协议](#-许可协议)

</div>

---

## 🎥 宣传视频

<div align="center">

<a href="https://github.com/crazyjack44/V2B-Studio/releases/download/v2.2.0/V2B_Studio_Promo.mp4">
  <img src="assets/promo_preview.gif" alt="V2B Studio Promo Preview" width="88%" />
</a>

<br />

> **点击上方动图或下方按钮观看 / 下载完整 1080p 60fps 高清宣传片（56 秒 · 含原声配乐与音效）**

[![Watch Full HD Promo](https://img.shields.io/badge/%E2%96%B6%20%E8%A7%82%E7%9C%8B%20%2F%20%E4%B8%8B%E8%BD%BD%E5%AE%8C%E6%95%B4%E9%AB%98%E6%B8%85%E5%AE%A3%E4%BC%A0%E7%89%87%20(V2B__Studio__Promo.mp4)-0052FF?style=for-the-badge)](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.2.0/V2B_Studio_Promo.mp4)

</div>

---

## 📦 下载安装

本仓库在 **[Releases (v2.2.0)](https://github.com/crazyjack44/V2B-Studio/releases/tag/v2.2.0)** 直接提供已打包好的 Windows x64 桌面端程序，开箱即用：

| 发布文件 | 类型 | 大小 | 说明 |
| --- | --- | --- | --- |
| [**`V2B-Studio-Setup-2.2.0.exe`**](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.2.0/V2B-Studio-Setup-2.2.0.exe) | 安装程序（推荐） | 82.0 MB | 标准 Windows 安装向导，支持自定义安装目录并自动创建桌面与开始菜单快捷方式 |
| [**`V2B-Studio-2.2.0-win-x64-portable.zip`**](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.2.0/V2B-Studio-2.2.0-win-x64-portable.zip) | 免安装便携版 | 115.6 MB | 解压至**纯英文路径**后直接双击 `V2B Studio.exe` 启动 |
| [**`V2B_Studio_Promo.mp4`**](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.2.0/V2B_Studio_Promo.mp4) | 高清宣传片 | 53.8 MB | 1920×1080 @ 60fps 完整演示宣传片（含音轨） |

---

## 🤖 MCP Server 接入

V2B Studio 内置标准 **Model Context Protocol (MCP)** 服务端（`src/v2b/mcp_server.py`），支持接入 **Antigravity / Claude Desktop / Cursor** 等 AI 客户端，通过自然语言完成视频预检、多镜头导出、动作重定向预览与秒级重烘焙。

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

完整参数与 16 个 Tools / 5 个 Resources 清单见 [MCP 接入指南](docs/MCP_SETUP_GUIDE.md)。

---

## ✨ 核心功能

- **🎞️ 多镜头视频智能切分**：支持长视频自动镜头检测与手动时间轴微调，按镜头独立重建相机坐标系与角色轨迹。
- **🧍 多人追踪与 3D 人体动作恢复**：结合目标检测、ByteTrack 跨帧身份维持与 PromptHMR 姿态推理，支持可选人物体型文字提示词与遮挡轨迹拼接。
- **🎥 背景稀疏特征运镜恢复**：自动排除前景人物掩码，基于 COLMAP 稀疏背景重建恢复真实相机位姿与焦距，与人物和参考地面处于同一世界坐标系。
- **🦴 Retarget Studio 动作重定向**：支持导入开源或自定义 `.blend` / `.fbx` 角色模型（如 `UE5-Blender-Rig`、`Quaternius` 或 Blender `Rigify` 角色），提供自动骨骼映射、FK/IK 切换、实时三视图预览与秒级重烘焙。
- **🧩 输出可编辑 Blender 工程**：
  - `master_integrated.blend`：人物动画 + 恢复相机 + 参考地面 + 原片相机参考图整合工程
---

## 📂 源码结构

仓库中公开了核心 Python 管线与后端服务源码：

```text
src/v2b/
├── __init__.py                 # 包入口与版本元数据
├── __main__.py                 # CLI 命令行入口
├── mcp_server.py               # Model Context Protocol (MCP) 服务端
├── api/
│   └── server.py               # 本地 Web UI 与异步任务/重定向 API 服务
├── core/
│   ├── base_stage.py           # 管线阶段抽象基类与显存预算管理
│   ├── contracts.py            # 相机、人体轨迹、场景与导出清单数据契约
│   └── pipeline_orchestrator.py# 端到端多阶段编排与 Blender 导出验证调度
└── modules/
    ├── video_validator.py      # 输入视频格式、帧率与编码校验
    ├── video_slicer.py         # 多镜头切分与片段裁剪
    ├── weights_downloader.py   # PromptHMR 模型权重检测与一键下载
    ├── prompthmr_cache.py      # 逐帧推理缓存加载与世界坐标对齐
    ├── prompthmr_video.py      # PromptHMR 推理调用封装
    ├── background_camera.py    # 前景掩码排除与 COLMAP 背景相机位姿求解
    ├── track_stitcher.py       # 多人跨帧轨迹拼接与遮挡桥接
    ├── retarget_profile.py     # Rigify / 自定义骨架重定向配置模型
    ├── retarget_studio_service.py # Retarget Studio 骨骼检视与预览渲染服务
    ├── camera_solver.py        # 相机轨迹求解模块
    ├── pose_extractor.py       # 人体姿态提取适配门面
    ├── scene_reconstructor.py  # 参考地面与场景白模重建
    ├── human3r_adapter.py      # 多人 4D 轨迹适配器
    └── gvhmr_adapter.py        # 历史 GVHMR 适配器
```

---

## 💻 运行环境要求

- **操作系统**：Windows 10 / 11 (64-bit)
- **GPU**：推荐 NVIDIA RTX 显卡（8GB+ 显存，支持 CUDA）
- **Blender**：建议安装 **Blender 4.5+**
- **首次启动配置**：打开桌面端应用后会自动进入环境配置向导，可一键检测或指定本地 Blender 路径与推理 Python 环境。外部深度学习模型权重（PromptHMR / SMPL-X / YOLO）需按照各自上游开源或非商业许可协议自行获取。
- **角色模型说明**：本仓库与 Release 安装包不含预设角色 `.blend` 文件，启动后可在 **Retarget Studio** 中直接导入开源角色（如 [UE5-Blender-Rig](https://github.com/cjmlima/UE5-Blender-Rig) CC0、[Quaternius](https://quaternius.com) CC0）或任意自定义 `.blend` / `.fbx` 绑定模型。

---

## 🧩 模型权重下载

V2B Studio 支持在应用内**一键自动下载公开权重**（无需逐个手动找链接）：
- **桌面端向导 / Web UI**：点击右上角 **模型权重**（或配置向导第 ⑤ 步）中的 **一键下载公开权重** 按钮。
- **命令行**：

```powershell
$env:PYTHONPATH = "src"
python -m v2b.modules.weights_downloader --dest weights/PromptHMR
```

### 部分权重官方链接参考

| 权重内容 | 存放路径 | 获取方式与官方链接 |
| --- | --- | --- |
| **PromptHMR 推理源码** | `prompt_hmr/` | [yufu-wang/PromptHMR](https://github.com/yufu-wang/PromptHMR)（支持一键下载） |
| **PromptHMR 主模型权重**（`checkpoint.ckpt`） | `data/pretrain/phmr/` | [Google Drive 权重目录](https://drive.google.com/drive/folders/1EQ7arZz135T-WpxkS_K1R_hjZp3prh-y?usp=share_link) · [官方 fetch_data.sh](https://github.com/yufu-wang/PromptHMR/blob/main/scripts/fetch_data.sh)（支持一键下载） |
| **YOLOv8x 检测权重**（`yolov8x.pt`） | `data/pretrain/` | [Ultralytics Releases](https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8x.pt)（支持一键下载） |
| **SMPL 映射补充参数**（`smpl_mean_params.npz`、`smplx2smpl.pkl`） | `data/`、`data/body_models/` | [Google Drive 补充目录](https://drive.google.com/drive/folders/1JU7CuU2rKkwD7WWjvSZJKpQFFk_Z6NL7?usp=share_link) · [smplx 补充文件](https://drive.google.com/file/d/1v9Qy7ZXWcTM8_a9K2nSLyyVrJMFYcUOk/view)（支持一键下载） |
| **SMPL-X 人体模型**（`SMPLX_NEUTRAL.npz`） | `data/body_models/smplx/` | [SMPL-X 官网](https://smpl-x.is.tue.mpg.de/)（需免费注册登录） |
| **SMPL 人体模型**（`SMPL_NEUTRAL.pkl`） | `data/body_models/smpl/` | [SMPL 官网](https://smpl.is.tue.mpg.de/)（需免费注册登录） |

---

## 📄 许可协议

本项目采用 **[非商用许可协议 (Non-Commercial Software License)](LICENSE)** 发布：

- **允许用途**：个人学习、非盈利创作测试、评测及学术/科研研究，允许在保留 `LICENSE` 及原始版权声明的前提下修改和非商业分发。
- **禁止商用**：未经版权方事先书面授权，**严禁**将本软件（包括源码、安装包、脚本及衍生作品）用于任何直接或间接商业用途（如商业销售、商业影视/游戏/广告项目交付、商业 SaaS/云服务或 API 接入等）。
- **第三方声明**：PromptHMR、SMPL-X、SMPL、YOLOv8、PyCOLMAP、Blender 等外部模型权重与依赖组件均适用其各自上游许可协议，使用前请自行遵守。
