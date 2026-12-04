<div align="center">

<a href="https://github.com/crazyjack44/V2B-Studio/releases/download/v2.2.0/V2B_Studio_Promo.mp4">
  <img src="assets/hero_banner.png" alt="V2B Studio Hero Banner" width="100%" />
</a>

<br />
<br />

<img src="assets/v2b_icon.png" alt="V2B Studio Icon" width="76" />

# 🎬 V2B Studio — Monocular Video to 3D Clay Mannequin & Camera in Blender

**V2B-Studio**

*Convert movie, TV, and short-form video clips directly into editable Blender character clay animations, retargeted rigs, and recovered camera tracks — featuring offline local GPU inference, multi-shot slicing, multi-person tracking, and real-time Retarget Studio*

<br />

[简体中文](README.md) · **English**

<br />

[![Release](https://img.shields.io/badge/Release-v2.2.0-0052FF?style=flat-square&logo=github)](https://github.com/crazyjack44/V2B-Studio/releases/tag/v2.2.0)
[![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0EA5E9?style=flat-square&logo=windows)](https://github.com/crazyjack44/V2B-Studio/releases/tag/v2.2.0)
[![Blender](https://img.shields.io/badge/Blender-4.5%2B%20%7C%205.3-EA7600?style=flat-square&logo=blender)](https://www.blender.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](src/v2b)
[![Stars](https://img.shields.io/github/stars/crazyjack44/V2B-Studio?style=flat-square&color=1D6FFF)](https://github.com/crazyjack44/V2B-Studio/stargazers)
[![Promo Video](https://img.shields.io/badge/Promo%20Video-1080p%2060fps-059669?style=flat-square&logo=youtube)](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.2.0/V2B_Studio_Promo.mp4)

<br />

[Promo Video](#-promo-video) · [Download](#-download) · [Key Features](#-key-features) · [Source Structure](#-source-structure-src) · [Requirements](#-system-requirements) · [Open-Source Mannequin](#-open-source-mannequin-asset)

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

Pre-built Windows x64 desktop packages are published directly in **[Releases (v2.2.0)](https://github.com/crazyjack44/V2B-Studio/releases/tag/v2.2.0)**:

| Asset | Type | Size | Notes |
| --- | --- | --- | --- |
| [**`V2B-Studio-Setup-2.2.0.exe`**](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.2.0/V2B-Studio-Setup-2.2.0.exe) | Installer (Recommended) | 82.3 MB | Standard Windows x64 NSIS installer with custom directory selection and shortcuts |
| [**`V2B-Studio-2.2.0-win-x64-portable.zip`**](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.2.0/V2B-Studio-2.2.0-win-x64-portable.zip) | Portable Archive | 115.9 MB | Extract to an **ASCII-only path** and launch `V2B Studio.exe` directly |
| [**`V2B_Studio_Promo.mp4`**](https://github.com/crazyjack44/V2B-Studio/releases/download/v2.2.0/V2B_Studio_Promo.mp4) | HD Promo Video | 53.8 MB | Full 1920×1080 @ 60fps showcase video with audio |

---

## ✨ Key Features

- **🎞️ Multi-Shot Video Slicer**: Automatic shot-cut detection with interactive timeline trimming; each shot reconstructs its own coherent world coordinate system.
- **🧍 Multi-Person Tracking & 3D Human Recovery**: Combines person detection, ByteTrack identity tracking, and PromptHMR pose estimation with optional per-person text prompts and occlusion stitching.
- **🎥 Background-Masked Camera Recovery**: Masks out moving foreground actors and recovers true camera motion and focal length via sparse COLMAP background reconstruction aligned with the actors and reference ground plane.
- **🦴 Retarget Studio**: Ships with an open-source Rigify clay mannequin and supports importing custom `.blend` / `.fbx` characters with auto bone mapping, FK/IK switching, multi-view preview renders, and fast re-baking.
- **🧩 Editable Blender Project Export**:
  - `character_pose.blend` — Per-actor rig and independent baked Actions
  - `scene_blockout.blend` — Scale-aligned reference ground plane & scene blockout
  - `master_integrated.blend` — Unified character animation, recovered camera, reference floor, and source video backdrop

---

## 📂 Source Structure (`src/`)

This repository includes the core Python pipeline and local API service source code under `src/` (packaging/build scripts and private assets are excluded):

```text
src/v2b/
├── __init__.py                 # Package entrypoint & version metadata
├── __main__.py                 # CLI entrypoint
├── api/
│   └── server.py               # Local Web UI, async job queue & Retarget Studio API
├── core/
│   ├── base_stage.py           # Abstract pipeline stage & VRAM budget manager
│   ├── contracts.py            # Camera, pose, scene & manifest data contracts
│   └── pipeline_orchestrator.py# Multi-stage orchestration & Blender validation runner
└── modules/
    ├── video_validator.py      # Input MP4 format, FPS & codec validation
    ├── video_slicer.py         # Multi-shot cut detection & clip slicing
    ├── prompthmr_cache.py      # Per-frame prediction cache & world-space alignment
    ├── prompthmr_video.py      # PromptHMR inference wrapper
    ├── background_camera.py    # Foreground masking & COLMAP camera recovery
    ├── track_stitcher.py       # Multi-actor track stitching & occlusion bridging
    ├── retarget_profile.py     # Rigify & custom armature retarget profile schema
    ├── retarget_studio_service.py # Retarget Studio inspection & preview service
    ├── camera_solver.py        # Camera trajectory solver
    ├── pose_extractor.py       # Human pose extraction adapter facade
    ├── scene_reconstructor.py  # Reference ground & scene blockout reconstruction
    ├── human3r_adapter.py      # Multi-actor 4D trajectory adapter
    └── gvhmr_adapter.py        # Legacy GVHMR adapter
```

---

## 💻 System Requirements

- **OS**: Windows 10 / 11 (64-bit)
- **GPU**: NVIDIA RTX GPU recommended (8GB+ VRAM with CUDA; verified locally on RTX 5060 8GB)
- **Blender**: **Blender 4.5+** recommended (verified round-trip on Blender 5.3)
- **First-Launch Setup**: The built-in setup wizard guides you through configuring local Blender and Python inference paths. External model weights (PromptHMR / SMPL-X / YOLO) must be obtained separately in accordance with their respective upstream licenses.

---

## 🪪 Open-Source Mannequin Asset

- The default character mannequin bundled in the desktop release (`human_model.blend`) has been replaced with a **fully open-source clay mannequin**:
  - Armature generated from Blender's official built-in **Rigify** add-on (GPL-3.0);
  - Articulated clay mannequin mesh procedurally generated for public domain use (CC0-1.0).
- You can import any custom `.blend` or `.fbx` character inside **Retarget Studio** at any time.
