<div align="center">

<a href="https://www.bilibili.com/video/BV1p2k1zoED4/">
  <img src="assets/hero_banner.png" alt="V2B Studio Hero Banner" width="100%" />
</a>

<br />
<br />

<img src="assets/v2b_icon.png" alt="V2B Studio Icon" width="76" />

# 🎬 V2B Studio — Monocular Video to 3D Clay Mannequin & Camera in Blender

**V2B-Studio**

*Convert movie, TV, and short-form video clips directly into editable Blender character clay animations, retargeted rigs, and recovered camera tracks — featuring P0 motion stabilization, PromptHMR / FlowHMR dual pose engines, Click-to-Pick Actor selection, Blender Live Link hot sync, native CC4/iClone 8 rig support, offline local GPU inference, and MCP Server*

<br />

[简体中文](README.md) · **English**

<br />

[![Release](https://img.shields.io/badge/Release-v2.3.9-0052FF?style=flat-square&logo=github)](https://github.com/crazyjack44/V2B-Studio/releases/tag/v2.3.9)
[![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0EA5E9?style=flat-square&logo=windows)](https://github.com/crazyjack44/V2B-Studio/releases/tag/v2.3.9)
[![Blender](https://img.shields.io/badge/Blender-4.5%2B%20%7C%205.3-EA7600?style=flat-square&logo=blender)](https://www.blender.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](src/v2b)
[![MCP](https://img.shields.io/badge/MCP-Server%20Ready-7C3AED?style=flat-square)](docs/MCP_SETUP_GUIDE.md)
[![License](https://img.shields.io/badge/License-Non--Commercial-DC2626?style=flat-square)](LICENSE)
[![Stars](https://img.shields.io/github/stars/crazyjack44/V2B-Studio?style=flat-square&color=1D6FFF)](https://github.com/crazyjack44/V2B-Studio/stargazers)
[![Bilibili Promo](https://img.shields.io/badge/Promo%20Video-Bilibili-FB7299?style=flat-square&logo=bilibili&logoColor=white)](https://www.bilibili.com/video/BV1p2k1zoED4/)

<br />

[Promo Video](#-promo-video) · [Download](#-download) · [What's New in v2.3.9](#-whats-new-in-v239) · [Model Weights](#-model-weights) · [MCP Server](#-mcp-server-integration) · [Key Features](#-key-features) · [Source Structure](#-source-structure-src) · [Requirements](#-system-requirements) · [License](#-license) · [Support](#-support-the-project)

</div>

---

## 🎥 Promo Video

<div align="center">

<a href="https://www.bilibili.com/video/BV1p2k1zoED4/">
  <img src="assets/promo_preview.gif" alt="V2B Studio Promo Preview" width="88%" />
</a>

<br />

[![Watch on Bilibili](https://img.shields.io/badge/%E2%96%B6%20Watch%20Full%20HD%20Promo%20Video%20on%20Bilibili-FB7299?style=for-the-badge&logo=bilibili&logoColor=white)](https://www.bilibili.com/video/BV1p2k1zoED4/)

</div>

---

## 📦 Download

Pre-built Windows x64 desktop packages are published directly in **[Releases (v2.3.9)](https://github.com/crazyjack44/V2B-Studio/releases/tag/v2.3.9)** (by default storing downloaded weights, runtimes, and outputs in `./data` next to the executable):

| Asset | Type | Notes |
| --- | --- | --- |
| [**`V2B-Studio-Setup-2.3.9.exe`**](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.3.9/V2B-Studio-Setup-2.3.9.exe) | Installer (Recommended) | Standard Windows x64 NSIS installer with custom directory selection, atomic `data/` preservation on upgrade, and shortcuts |
| [**`V2B-Studio-2.3.9-win-x64-portable.zip`**](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.3.9/V2B-Studio-2.3.9-win-x64-portable.zip) | Portable Archive | Extract to an **ASCII-only path** and launch `V2B Studio.exe` directly |
| [**Bilibili Promo (`BV1p2k1zoED4`)**](https://www.bilibili.com/video/BV1p2k1zoED4/) | Online Promo Video | Watch the full HD showcase on Bilibili ([Direct MP4 Download](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.2.0/V2B_Studio_Promo.mp4)) |

---

## 🆕 What's New in v2.3.9

- **🧩 Zero-Install `chumpy` Compatibility (v2.3.9)**: Improved legacy `SMPL_NEUTRAL.pkl` loading so official SMPL `.pkl` files work out of the box without installing legacy `chumpy`.
- **🔄 Reliable Windows Self-Updater & NSIS `data/` Protection (v2.3.7)**: Fixed updater script launch handshake, NSIS `/D=` space-path truncation, atomic `data/` preservation across upgrades, and post-update `app.asar` version verification.

- **⚡ Fix `xformers` Import Crash & RTX 50-Series SDPA Fallback Ordering (v2.3.4)**: Resolved `ImportError: cannot import name 'memory_efficient_attention' / 'unbind' from 'xformers.ops'` on Windows / CUDA 12.8 environments with mismatched `xformers` wheels, moved SDPA shim setup ahead of all PromptHMR imports (including Blackwell SM 12.x), added runtime CUDA verification, and switched one-click setup to use PyTorch native CUDA SDPA directly (existing users can fix it in one click via in-app update without reinstalling environments).
- **🚀 Optional FlowHMR Dual Pose Engine (v2.3.4)**: Retains PromptHMR as the default engine while adding an isolated optional **FlowHMR** engine with global and per-shot engine routing seamlessly unified into multi-shot `master_integrated.blend` exports.
- **🦶 P0 Motion Stabilization Pipeline (Anti-Foot-Slide, De-Jitter & Floor Clamp) (v2.3.3)**: Added `motion_stabilizer.py` combining One-Euro filtering (root translation + SO(3) SLERP joint rotations), static-camera depth/ray stabilization, dual velocity/height foot-contact detection, eased stance-foot locking, anti-penetration floor clamping, tracking confidence propagation, and Blender-side foot-lock IK polish.
- **🎞️ Default Video Editing Workspace for Multi-Shot Projects (v2.3.3)**: Multi-shot `master_integrated.blend` keeps `Master_Sequence` as the active default scene while automatically opening in the `Video Editing` workspace (`SEQUENCER_PREVIEW`, `SCENES` Outliner, and explicit `scene_camera` bindings on VSE strips) alongside a preserved 3D `Layout` workspace—eliminating the confusing "empty 3D viewport" on initial open.
- **📦 Offline PromptHMR Patching & Diagnostics (v2.3.3)**: Automatically patches PromptHMR source files to run offline without HuggingFace/OpenCLIP downloads, extracts `smplx2smpl_joints.npy` directly from `checkpoint.ckpt`, adds structured `MISSING_BODY_MODEL_FILES` error reporting, and persists `failed_shots_logs/` and `failed_shots_report.json` before multi-shot temp cleanup.
- **🎥 Near-Static / Shallow-DOF Camera Routing (v2.3.3)**: Detects low-parallax near-static close-up shots (`near_static_low_parallax`) and routes them directly to `tripod_pan`, skipping fragile COLMAP solves and preventing false drift on half-body framing.
- **🦵 Native Direct-IK & One-Click Auto-Updater (v2.3.1)**: Supports pure-IK Blender rigs (`direct_ik`) with limb alignment diagnostics, plus built-in GitHub Releases update checking and lossless in-app upgrades preserving `./data`.
- **🎯 Click-to-Pick Actor, Blender Live Link & CC4 Support (v2.3.0)**: Includes CPU single-frame actor selection to remove bystanders, zero-dependency Blender Live Link hot sync, native Reallusion CC4/iClone 8 mapping, and RTX 50-series / CUDA 12.8 SDPA fallback.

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
- **🧍 Multi-Person Tracking, Dual-Engine 3D Human Recovery & P0 Motion Stabilization**: Supports default PromptHMR and optional FlowHMR pose engines (global & per-shot routing), combining person detection, ByteTrack identity tracking, and One-Euro / foot-contact locking post-processing with per-actor text prompts, occlusion stitching, and native PyTorch SDPA fallback.
- **🎥 Background-Masked Camera Recovery**: Masks out moving foreground actors and recovers true camera motion and focal length via sparse COLMAP background reconstruction and near-static tripod routing aligned with the actors and reference ground plane.
- **🦴 Retarget Studio**: Supports Rigify, Reallusion CC4/iClone 8, Mixamo, `UE5-Blender-Rig`, `Quaternius`, and custom `.blend` / `.fbx` characters with auto bone mapping, pure-IK / FK-IK switching, multi-angle Test Yaw previews, orientation diagnostics, and fast re-baking.
- **⚡ Blender Live Link & Editable Export**: Hot-sync exported assets directly into a running Blender instance, or open standalone `master_integrated.blend` projects (opening multi-shot edits directly into the Video Editing workspace) containing character animations, recovered cameras, reference floors, and source video backdrops.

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
│   └── pipeline_orchestrator.py# Multi-stage orchestration, failure log persistence & Blender validation
└── modules/
    ├── actor_picker.py         # Single-frame CPU person detection cache & track matching
    ├── blender_live_link.py    # Blender Live Link probe, hot sync & one-click add-on installer
    ├── motion_stabilizer.py    # P0 motion stabilization (One-Euro filter, foot-contact lock, floor clamp)
    ├── pose_engines.py         # PromptHMR / FlowHMR dual-engine registry, routing & health checks
    ├── flowhmr_cache.py        # FlowHMR prediction cache loader & coordinate conversion
    ├── flowhmr_video.py        # FlowHMR isolated subprocess inference wrapper
    ├── video_validator.py      # Input MP4 format validation & structured error classification
    ├── video_slicer.py         # Multi-shot cut detection & clip slicing
    ├── weights_downloader.py   # PromptHMR inspection, offline patching, joint extraction & mirror downloads
    ├── prompthmr_cache.py      # Per-frame prediction cache, world alignment & motion stabilization
    ├── prompthmr_video.py      # PromptHMR inference wrapper
    ├── background_camera.py    # Foreground masking, near-static routing & COLMAP camera recovery
    ├── track_stitcher.py       # Multi-actor track stitching, occlusion bridging & low-confidence smoothing
    ├── retarget_profile.py     # Rigify / CC4 / Mixamo / pure-IK rig mapping & Test Yaw calibration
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
- **First-Launch Setup**: The built-in setup wizard validates all 15 PromptHMR / ByteTrack dependencies and guides you through configuring local Blender and Python paths. External model weights (PromptHMR / FlowHMR / SMPL-X / YOLO) must be obtained separately in accordance with their respective upstream licenses.
- **Character Models**: Neither this repository nor the Release packages bundle any third-party private character `.blend` file. Import any open-source rig (e.g., [UE5-Blender-Rig](https://github.com/cjmlima/UE5-Blender-Rig) CC0, [Quaternius](https://quaternius.com) CC0) or custom `.blend` / `.fbx` (CC4 / iClone 8 / Mixamo / Rigify) character inside **Retarget Studio**.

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
- **Third-Party Components**: External weights and dependencies (PromptHMR, FlowHMR, SMPL-X, SMPL, Ultralytics YOLOv8, PyCOLMAP, Blender) are governed by their own respective upstream licenses.

---

## ☕ Support the Project

<div align="center">

**If you find V2B Studio helpful, buy me a coffee ☕**

<br />

<img src="assets/wechat_sponsor.jpg" alt="WeChat Reward QR Code" width="260" />

</div>
