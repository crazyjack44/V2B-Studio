"""Export editable Blender projects from a video, with optional cached predictions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core.pipeline_orchestrator import BlenderExportError, PipelineOrchestrator


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--predictions", type=Path, help="Reuse existing per-frame predictions")
    parser.add_argument("--retarget-profile", type=str, default=None, help="Saved retarget profile ID or .retarget.json path")
    parser.add_argument(
        "--auto-gravity-align",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically level world +Z to gravity from upright people and feet (default: enabled)",
    )
    parser.add_argument(
        "--keyframe-step",
        type=int,
        default=15,
        help="Insert Blender keyframes every N frames (1=every frame, 10-20 recommended; default: 15)",
    )
    parser.add_argument("--backend", choices=["image"], help=argparse.SUPPRESS)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        template_path, profile_path = None, None
        if args.retarget_profile:
            from .modules.retarget_studio_service import RetargetStudioService

            template_path, profile_path = RetargetStudioService().resolve_profile_for_pipeline(args.retarget_profile)
        manifest = PipelineOrchestrator().run_pipeline(
            job_id=args.output.resolve().name,
            video_path=args.video,
            output_dir=args.output,
            prediction_dir=args.predictions,
            infer_video=args.predictions is None,
            character_template=template_path,
            retarget_profile=profile_path,
            auto_gravity_align=args.auto_gravity_align,
            keyframe_step=args.keyframe_step,
            progress_callback=lambda message, percent, _vram: print(f"[{percent}%] {message}", flush=True),
        )
    except (BlenderExportError, OSError, ValueError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(manifest.assets.master_integrated_blend)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
