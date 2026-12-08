<div align="center">

<a href="https://github.com/crazyjack44/V2B-Studio/releases/download/v2.2.0/V2B_Studio_Promo.mp4">
  <img src="assets/hero_banner.png" alt="V2B Studio Hero Banner" width="100%" />
</a>

<br />
<br />

<img src="assets/v2b_icon.png" alt="V2B Studio Icon" width="76" />

# 🎬 V2B Studio — Monocular Video to 3D Clay Mannequin & Camera in Blender

**V2B-Studio**

*Convert movie, TV, and short-form video clips directly into editable Blender character clay animations, retargeted rigs, and recovered camera tracks — featuring Click-to-Pick Actor selection, Blender Live Link hot sync, native CC4/iClone 8 rig support, offline local GPU inference, and MCP Server*

<br />

[简体中文](README.md) · **English**

<br />

[![Release](https://img.shields.io/badge/Release-v2.3.1-0052FF?style=flat-square&logo=github)](https://github.com/crazyjack44/V2B-Studio/releases/tag/v2.3.1)
[![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0EA5E9?style=flat-square&logo=windows)](https://github.com/crazyjack44/V2B-Studio/releases/tag/v2.3.1)
[![Blender](https://img.shields.io/badge/Blender-4.5%2B%20%7C%205.3-EA7600?style=flat-square&logo=blender)](https://www.blender.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](src/v2b)
[![MCP](https://img.shields.io/badge/MCP-Server%20Ready-7C3AED?style=flat-square)](docs/MCP_SETUP_GUIDE.md)
[![License](https://img.shields.io/badge/License-Non--Commercial-DC2626?style=flat-square)](LICENSE)
[![Stars](https://img.shields.io/github/stars/crazyjack44/V2B-Studio?style=flat-square&color=1D6FFF)](https://github.com/crazyjack44/V2B-Studio/stargazers)
[![Promo Video](https://img.shields.io/badge/Promo%20Video-1080p%2060fps-059669?style=flat-square&logo=youtube)](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.2.0/V2B_Studio_Promo.mp4)

<br />

[Promo Video](#-promo-video) · [Download](#-download) · [What's New in v2.3.1](#-whats-new-in-v231) · [Model Weights](#-model-weights) · [MCP Server](#-mcp-server-integration) · [Key Features](#-key-features) · [Source Structure](#-source-structure-src) · [Requirements](#-system-requirements) · [License](#-license) · [Support](#-support-the-project)

</div>

---

## 🎥 Promo Video

<div align="center">

<a href="https://github.com/crazyjack44/V2B-Studio/releases/download/v2.2.0/V2B_Studio_Promo.mp4">
  <img src="assets/promo_preview.gif" alt="V2B Studio Promo Preview" width="88%" />
</a>

<br />

> **Click the animated preview above or the button below to watch / download the full 1080p 60fps HD promo video (56s with full stereo soundtrack & SFX)**

[![Watch Full HD Promo](https://img.shields.io/badge/%E2%96%B6%20Watch%20%2F%20Download%20Full%20HD%20Promo%20Video%20(V2B__Studio__Promo.mp4)-0052FF?style=for-the-badge)](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.2.0/V2B_Studio_Promo.mp4)

</div>

---

## 📦 Download

Pre-built Windows x64 desktop packages are published directly in **[Releases (v2.3.1)](https://github.com/crazyjack44/V2B-Studio/releases/tag/v2.3.1)** (by default storing downloaded weights, runtimes, and outputs in `./data` next to the executable):

| Asset | Type | Notes |
| --- | --- | --- |
| [**`V2B-Studio-Setup-2.3.1.exe`**](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.3.1/V2B-Studio-Setup-2.3.1.exe) | Installer (Recommended) | Standard Windows x64 NSIS installer with custom directory selection and shortcuts |
| [**`V2B-Studio-2.3.1-win-x64-portable.zip`**](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.3.1/V2B-Studio-2.3.1-win-x64-portable.zip) | Portable Archive | Extract to an **ASCII-only path** and launch `V2B Studio.exe` directly |
| [**`V2B_Studio_Promo.mp4`**](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.2.0/V2B_Studio_Promo.mp4) | HD Promo Video | Full 1920×1080 @ 60fps showcase video with audio |

---

## 🆕 What's New in v2.3.1

- **🦵 Native Direct-IK Fix for Pure-IK Rigs (v2.3.1)**: Skeleton inspection now reads intra-armature Blender `IK` constraints, effectors, and pole targets directly to distinguish `direct_ik` (pure-IK) from `fk_snap` rigs; pure-IK armatures without FK chains or IK/FK switches are driven directly from SMPL-X joint positions/orientations, with a new per-limb drive mode selector, pure-IK detection badges, and limb alignment error diagnostics in Retarget Studio.
- **🔄 Built-In One-Click Auto-Updater (v2.3.1)**: Lightweight GitHub Releases update check with concise release notes and one-click upgrade for both NSIS and portable builds while preserving the local `data/` directory.

- **🎯 Click-to-Pick Actor (Remove Bystanders)**: Lightweight CPU-only single-frame person detection (0 MB VRAM) in Step 2 lets you click actors directly on the preview canvas to keep or exclude them, bind per-actor text prompts, and filter PromptHMR inference strictly to selected subjects across single-shot and multi-shot clips.
- **⚡ Blender Live Link**: Built-in zero-dependency Blender add-on (`v2b_live_link_addon.py`) with one-click installation from V2B Studio, enabling thread-safe hot sync (`replace_v2b` preserving user-created lights, props, and materials, or `open_file`) into a running Blender session — plus two new MCP tools.
- **🦴 Native Reallusion CC4 / iClone 8 Support & Multi-Angle Retarget Diagnostics**: Dedicated auto-mapping for CC3/CC4/iClone 8/ActorCore skeletons with automatic `RL_BoneRoot -> CC_Base_Hip` `use_connect` unlock; similarity-transform fix for Y-up/Z-up rotated FBX/Mixamo armatures (`RotX 90°`) and joint-to-joint leg-length scaling; new `turn_45` / `side_90` calibration poses, interactive Test Yaw (-180° to +180°) preview slider, and torso/end-effector orientation error metrics.
- **🚀 RTX 50-Series / CUDA 12.8 & Mirror Downloads**: Automatic PyTorch native SDPA fallback when `xformers` wheels are unavailable, full 15-package dependency checks in the setup wizard, and resumable ModelScope / Hugging Face mirrors with Google Drive fallback links.

---

## 🤖 MCP Server Integration

V2B Studio includes a built-in **Model Context Protocol (MCP)** server (`src/v2b/mcp_server.py`) so AI assistants such as **Antigravity / Claude Desktop / Cursor** can inspect videos, run multi-shot exports, preview retargeted poses, fast-rebake Blender projects, and push updates via Blender Live Link.

### 1. Install Dependency

```powershell
python -m pip install mcp
```

### 2. Client Configuration (`stdio` transport)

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

> Streamable HTTP transport is also supported: `python -m v2b.mcp_server --transport streamable-http --host 127.0.0.1 --port 8765`

### 3. Core MCP Capabilities

| Group | Representative Tools | Example Prompt |
| --- | --- | --- |
| Health & Preflight | `v2b_health`, `v2b_preflight_video` | "Check Blender/GPU readiness and detect shot cuts in this MP4" |
| Async Export Jobs | `v2b_run_video_job`, `v2b_run_multi_shot_job`, `v2b_get_job_status` | "Export this video to a Blender character & camera project and track progress" |
| Retarget & Rebake | `v2b_inspect_character_model`, `v2b_preview_retarget`, `v2b_rebake_job` | "Render 3-view calibration previews for this character, then rebake the job" |
| Blender Live Link | `v2b_blender_live_status`, `v2b_sync_to_live_blender` | "Check live Blender connection and hot-sync the latest exported job" |

See [docs/MCP_SETUP_GUIDE.md](docs/MCP_SETUP_GUIDE.md) for the full reference of all 18 Tools and 5 Resources.

---

## ✨ Key Features

- **🎞️ Multi-Shot Video Slicer & Click-to-Pick Actor**: Automatic shot-cut detection, timeline trimming, and interactive canvas actor selection to remove bystanders; each shot reconstructs its own coherent world coordinate system.
- **🧍 Multi-Person Tracking & 3D Human Recovery**: Combines person detection, ByteTrack identity tracking, and PromptHMR pose estimation with per-actor text prompts, occlusion stitching, and native PyTorch SDPA fallback.
- **🎥 Background-Masked Camera Recovery**: Masks out moving foreground actors and recovers true camera motion and focal length via sparse COLMAP background reconstruction aligned with the actors and reference ground plane.
- **🦴 Retarget Studio**: Supports Rigify, Reallusion CC4/iClone 8, Mixamo, `UE5-Blender-Rig`, `Quaternius`, and custom `.blend` / `.fbx` characters with auto bone mapping, FK/IK switching, multi-angle Test Yaw previews, orientation diagnostics, and fast re-baking.
- **⚡ Blender Live Link & Editable Export**: Hot-sync exported assets directly into a running Blender instance, or open standalone `master_integrated.blend` projects containing character animations, recovered cameras, reference floors, and source video backdrops.

---

## 📂 Source Structure (`src/`)

This repository includes the core Python pipeline and local API service source code under `src/`:

```text
src/v2b/
├── __init__.py                 # Package entrypoint & version metadata
├── __main__.py                 # CLI entrypoint
├── mcp_server.py               # Model Context Protocol (MCP) server (18 Tools / 5 Resources)
├── api/
│   └── server.py               # Local Web UI, async job queue, Actor Picker, Live Link & Retarget API
├── core/
│   ├── base_stage.py           # Abstract pipeline stage & VRAM budget manager
│   ├── contracts.py            # Camera, pose, scene & manifest data contracts
│   └── pipeline_orchestrator.py# Multi-stage orchestration & Blender validation runner
└── modules/
    ├── actor_picker.py         # Single-frame CPU person detection cache & track matching
    ├── blender_live_link.py    # Blender Live Link probe, hot sync & one-click add-on installer
    ├── video_validator.py      # Input MP4 format, FPS & codec validation
    ├── video_slicer.py         # Multi-shot cut detection & clip slicing
    ├── weights_downloader.py   # PromptHMR weight inspection & ModelScope/HF one-click downloader
    ├── prompthmr_cache.py      # Per-frame prediction cache & world-space alignment
    ├── prompthmr_video.py      # PromptHMR inference wrapper
    ├── background_camera.py    # Foreground masking & COLMAP camera recovery
    ├── track_stitcher.py       # Multi-actor track stitching & occlusion bridging
    ├── retarget_profile.py     # Rigify / CC4 / Mixamo / custom rig mapping & Test Yaw calibration
    ├── retarget_studio_service.py # Retarget Studio inspection & multi-angle preview service
    ├── camera_solver.py        # Camera trajectory solver
    ├── pose_extractor.py       # Human pose extraction adapter facade
    ├── scene_reconstructor.py  # Reference ground & scene blockout reconstruction
    ├── human3r_adapter.py      # Multi-actor 4D trajectory adapter
    └── gvhmr_adapter.py        # Legacy GVHMR adapter
```

---

## 💻 System Requirements

- **OS**: Windows 10 / 11 (64-bit)
- **GPU**: NVIDIA RTX GPU recommended (8GB+ VRAM with CUDA; RTX 50-series / CUDA 12.8 supported)
- **Blender**: **Blender 4.5+** recommended (verified round-trip on Blender 5.3)
- **First-Launch Setup**: The built-in setup wizard validates all 15 PromptHMR / ByteTrack dependencies and guides you through configuring local Blender and Python paths. External model weights (PromptHMR / SMPL-X / YOLO) must be obtained separately in accordance with their respective upstream licenses.
- **Character Models**: Neither this repository nor the Release packages bundle any preset character `.blend` file. Import any open-source rig (e.g., [UE5-Blender-Rig](https://github.com/cjmlima/UE5-Blender-Rig) CC0, [Quaternius](https://quaternius.com) CC0) or custom `.blend` / `.fbx` (CC4 / iClone 8 / Mixamo / Rigify) character inside **Retarget Studio**.

---

## 🧩 Model Weights

V2B Studio provides a built-in **one-click public weights downloader** (prioritizing resumable ModelScope / Hugging Face mirrors, with official Google Drive links provided in the UI as fallback):
- **Desktop Setup Wizard / Web UI**: Click **模型权重 (Model Weights)** in the top bar (or step ⑤ in Setup Wizard) and press **一键下载公开权重** (packaged builds store weights under `<exe_dir>/data/weights/PromptHMR` by default).
- **CLI**:

```powershell
$env:PYTHONPATH = "src"
python -m v2b.modules.weights_downloader --dest weights/PromptHMR
```

### Official Weight Links

| Weight / Asset | Relative Path | Official Source & Download |
| --- | --- | --- |
| **PromptHMR Inference Code** | `prompt_hmr/` | [yufu-wang/PromptHMR](https://github.com/yufu-wang/PromptHMR) (one-click supported) |
| **PromptHMR Checkpoint** (`checkpoint.ckpt`) | `data/pretrain/phmr/` | [Google Drive Folder](https://drive.google.com/drive/folders/1EQ7arZz135T-WpxkS_K1R_hjZp3prh-y?usp=share_link) · [Official fetch_data.sh](https://github.com/yufu-wang/PromptHMR/blob/main/scripts/fetch_data.sh) (ModelScope mirror one-click) |
| **YOLOv8x Detector** (`yolov8x.pt`) | `data/pretrain/` | [Ultralytics Releases](https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8x.pt) (ModelScope / HF mirror one-click) |
| **SMPL Supplementary Files** (`smpl_mean_params.npz`, `smplx2smpl.pkl`) | `data/`, `data/body_models/` | [Google Drive Folder](https://drive.google.com/drive/folders/1JU7CuU2rKkwD7WWjvSZJKpQFFk_Z6NL7?usp=share_link) · [smplx File](https://drive.google.com/file/d/1v9Qy7ZXWcTM8_a9K2nSLyyVrJMFYcUOk/view) (HF mirror one-click) |
| **SMPL-X Body Model** (`SMPLX_NEUTRAL.npz`) | `data/body_models/smplx/` | [SMPL-X Official Site](https://smpl-x.is.tue.mpg.de/) (free registration required) |
| **SMPL Body Model** (`SMPL_NEUTRAL.pkl`) | `data/body_models/smpl/` | [SMPL Official Site](https://smpl.is.tue.mpg.de/) (free registration required) |

---

## 📄 License

This project is released under a **[Non-Commercial Software License](LICENSE)**:

- **Permitted Use**: Free to use, modify, and redistribute strictly for **Non-Commercial Use** (personal learning, non-monetized evaluation, and academic or scientific research), provided that the `LICENSE` file and copyright notices remain intact and derivative works retain the same non-commercial restriction.
- **Commercial Use Prohibited**: Any direct or indirect **Commercial Use** (including commercial sales, commercial film/TV/game/advertising production, client delivery, or hosted SaaS/cloud/API services) is strictly prohibited without prior written authorization from the copyright holder.
- **Third-Party Components**: External weights and dependencies (PromptHMR, SMPL-X, SMPL, Ultralytics YOLOv8, PyCOLMAP, Blender) are governed by their own respective upstream licenses.

---

## ☕ Support the Project

<div align="center">

**If you find V2B Studio helpful, buy me a coffee ☕**

<br />

<img src="assets/wechat_sponsor.jpg" alt="WeChat Reward QR Code" width="260" />

</div>
