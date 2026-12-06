"""Backend orchestration service for the SMPL-X Retarget Calibration Studio."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

from ..core.pipeline_orchestrator import BlenderExportError, _find_blender_executable
from .retarget_profile import (
    SMPLX_JOINT_META,
    SMPLX_PARENTS,
    build_auto_profile_from_inspection,
    default_rigify_profile,
    discover_scene_motion_clips,
    get_builtin_pose_frame,
    list_builtin_poses,
    list_saved_profiles,
    load_profile_file,
    load_scene_motion_frame,
    rotate_pose_frame_yaw,
    save_profile_file,
    validate_and_normalize_profile,
)

SUPPORTED_MODEL_EXTENSIONS = {".blend", ".fbx"}
MAX_MODEL_UPLOAD_BYTES = 256 * 1024**2
MAX_PREVIEW_SESSIONS = 24


class RetargetStudioService:
    """Manages character model imports, Blender inspection, 3-view previews, and mapping profiles."""

    def __init__(self, repo_root: Path | None = None, data_dir: Path | None = None) -> None:
        self.repo_root = (repo_root or Path(__file__).resolve().parents[3]).resolve()
        env_data = os.environ.get("V2B_DATA_DIR", "").strip()
        self.data_dir = (data_dir or (Path(env_data) if env_data else self.repo_root)).resolve()
        self.blender_scripts_dir = self.repo_root / "blender_scripts"
        self.builtin_model_path = self.repo_root / "blender_models" / "human_model.blend"
        if self.data_dir == self.repo_root:
            self.custom_models_dir = self.repo_root / "blender_models" / "custom"
        else:
            self.custom_models_dir = self.data_dir / "custom_models"
        self.profiles_dir = self.data_dir / "retarget_profiles"
        self.outputs_dir = self.data_dir / "outputs"
        self.previews_dir = self.outputs_dir / "_retarget_previews"

    def _require_blender(self) -> str:
        exe = _find_blender_executable()
        if not exe:
            raise BlenderExportError(
                "未找到 Blender 可执行文件。请安装 Blender 或设置环境变量 V2B_BLENDER_EXECUTABLE。"
            )
        return exe

    def _run_blender_studio(self, args: list[str], timeout: int = 180) -> None:
        blender_exe = self._require_blender()
        script = self.blender_scripts_dir / "retarget_studio.py"
        cmd = [
            blender_exe,
            "-b",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "-P",
            str(script),
            "--",
            *args,
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise BlenderExportError(f"Blender 标定执行失败: {exc}") from exc
        if proc.returncode != 0:
            raise BlenderExportError(
                f"Blender 标定脚本执行失败 (exit {proc.returncode}):\n"
                f"{proc.stderr[-3000:]}\n{proc.stdout[-2000:]}"
            )

    def _to_repo_relative(self, path: Path) -> str:
        resolved = path.resolve()
        try:
            return resolved.relative_to(self.repo_root).as_posix()
        except ValueError:
            return str(resolved)

    def resolve_model_path(self, model_id_or_path: str) -> tuple[str, Path]:
        """Resolve a model_id (`builtin_human_model`, `model_xxx`) or repo-relative path safely."""
        if model_id_or_path == "builtin_human_model":
            if not self.builtin_model_path.is_file():
                raise FileNotFoundError(f"内置模板不存在: {self.builtin_model_path}")
            return "builtin_human_model", self.builtin_model_path

        if re.fullmatch(r"model_[A-Za-z0-9]{4,32}", model_id_or_path):
            folder = (self.custom_models_dir / model_id_or_path).resolve()
            if self.custom_models_dir.resolve() in folder.parents and folder.is_dir():
                for candidate in sorted(folder.iterdir()):
                    if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_MODEL_EXTENSIONS:
                        return model_id_or_path, candidate
            raise FileNotFoundError(f"未找到上传的角色模型: {model_id_or_path}")

        # Repo/data-relative path check (must remain inside blender_models/ or custom_models/)
        candidate = Path(model_id_or_path)
        if not candidate.is_absolute():
            data_cand = (self.data_dir / candidate).resolve()
            candidate = data_cand if data_cand.is_file() else (self.repo_root / candidate).resolve()
        else:
            candidate = candidate.resolve()
        models_root = (self.repo_root / "blender_models").resolve()
        custom_root = self.custom_models_dir.resolve()
        allowed = (
            models_root in candidate.parents
            or custom_root in candidate.parents
            or candidate == self.builtin_model_path.resolve()
        )
        if not allowed:
            raise ValueError("角色模型路径必须位于项目的 blender_models 或用户模型目录内。")
        if not candidate.is_file() or candidate.suffix.lower() not in SUPPORTED_MODEL_EXTENSIONS:
            raise FileNotFoundError(f"角色模型文件不存在或格式不支持: {model_id_or_path}")
        if candidate == self.builtin_model_path.resolve():
            return "builtin_human_model", candidate
        return candidate.parent.name, candidate

    def list_models(self) -> list[dict[str, Any]]:
        models: list[dict[str, Any]] = []
        if self.builtin_model_path.is_file():
            models.append({
                "model_id": "builtin_human_model",
                "filename": self.builtin_model_path.name,
                "format": "blend",
                "model_path": self._to_repo_relative(self.builtin_model_path),
                "size_bytes": self.builtin_model_path.stat().st_size,
                "is_builtin": True,
                "label": "内置 Rigify 白模 (human_model.blend)",
            })
        if self.custom_models_dir.is_dir():
            for folder in sorted(self.custom_models_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                if not folder.is_dir():
                    continue
                meta_file = folder / "model_meta.json"
                if meta_file.is_file():
                    try:
                        meta = json.loads(meta_file.read_text(encoding="utf-8"))
                        models.append(meta)
                        continue
                    except (OSError, json.JSONDecodeError):
                        pass
                for item in sorted(folder.iterdir()):
                    if item.is_file() and item.suffix.lower() in SUPPORTED_MODEL_EXTENSIONS:
                        models.append({
                            "model_id": folder.name,
                            "filename": item.name,
                            "format": item.suffix.lstrip(".").lower(),
                            "model_path": self._to_repo_relative(item),
                            "size_bytes": item.stat().st_size,
                            "is_builtin": False,
                            "label": f"{item.name} ({folder.name})",
                        })
                        break
        return models

    def list_poses_and_clips(self) -> dict[str, Any]:
        return {
            "smplx_joints": list(SMPLX_JOINT_META),
            "smplx_parents": list(SMPLX_PARENTS),
            "builtin_poses": list_builtin_poses(),
            "scene_clips": discover_scene_motion_clips(self.outputs_dir),
        }

    def save_uploaded_model(self, filename: str, raw_bytes: bytes) -> dict[str, Any]:
        clean_name = Path(filename or "character.blend").name
        # Keep safe filename chars while preserving CJK / alphanumeric / .-_
        clean_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", clean_name).strip()
        suffix = Path(clean_name).suffix.lower()
        if suffix not in SUPPORTED_MODEL_EXTENSIONS:
            raise ValueError("仅支持导入 .blend 或 .fbx 格式的人物模型文件。")
        if not 0 < len(raw_bytes) <= MAX_MODEL_UPLOAD_BYTES:
            raise ValueError("模型文件不能为空，且不能超过 256 MiB。")

        model_id = f"model_{uuid.uuid4().hex[:10]}"
        folder = self.custom_models_dir / model_id
        folder.mkdir(parents=True, exist_ok=True)
        model_path = folder / clean_name
        model_path.write_bytes(raw_bytes)
        sha256 = hashlib.sha256(raw_bytes).hexdigest()

        meta = {
            "model_id": model_id,
            "filename": clean_name,
            "format": suffix.lstrip("."),
            "model_path": self._to_repo_relative(model_path),
            "size_bytes": len(raw_bytes),
            "sha256": sha256,
            "is_builtin": False,
            "label": clean_name,
        }
        (folder / "model_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return self.inspect_model(model_id)

    def _builtin_cache_key(self) -> dict:
        script = self.blender_scripts_dir / "retarget_studio.py"
        retarget_script = self.blender_scripts_dir / "retarget.py"
        return {
            "sha256": hashlib.sha256(self.builtin_model_path.read_bytes()).hexdigest(),
            "script_mtime_ns": script.stat().st_mtime_ns if script.is_file() else None,
            "retarget_mtime_ns": retarget_script.stat().st_mtime_ns if retarget_script.is_file() else None,
        }

    @staticmethod
    def _read_cache(path: Path, key: dict) -> dict | None:
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("key") == key and isinstance(cached.get("value"), dict):
                return cached["value"]
        except (OSError, ValueError):
            pass
        return None

    @staticmethod
    def _write_cache(path: Path, key: dict, value: dict) -> None:
        temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
        try:
            temp.write_text(json.dumps({"key": key, "value": value}, ensure_ascii=False), encoding="utf-8")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    def _inspect_with_blender(self, model_path: Path, armature_name: str) -> dict:
        self.previews_dir.mkdir(parents=True, exist_ok=True)
        inspect_dir = self.previews_dir / f"inspect_{uuid.uuid4().hex[:10]}"
        inspect_dir.mkdir(parents=True, exist_ok=True)
        out_json = inspect_dir / "inspection.json"

        try:
            args = ["--mode", "inspect", "--model", str(model_path), "--out-json", str(out_json)]
            if armature_name:
                args.extend(["--armature", armature_name])
            self._run_blender_studio(args, timeout=180)
            return json.loads(out_json.read_text(encoding="utf-8"))
        finally:
            shutil.rmtree(inspect_dir, ignore_errors=True)

    def inspect_model(self, model_id_or_path: str, armature_name: str = "") -> dict[str, Any]:
        model_id, model_path = self.resolve_model_path(model_id_or_path)
        cache_path = self.previews_dir / "_builtin_inspect_cache.json"
        key = self._builtin_cache_key() if model_id == "builtin_human_model" and not armature_name else None
        inspection = self._read_cache(cache_path, key) if key is not None else None
        if inspection is None:
            inspection = self._inspect_with_blender(model_path, armature_name)
            if key is not None:
                self._write_cache(cache_path, key, inspection)

        return self._inspection_result(model_id, model_path, inspection)

    def _inspection_result(self, model_id: str, model_path: Path, inspection: dict) -> dict:
        rel_path = self._to_repo_relative(model_path)
        inspection = {**inspection, "model_id": model_id, "model_path": rel_path}
        auto_profile = build_auto_profile_from_inspection(
            inspection,
            model_id=model_id,
            model_path=rel_path,
            filename=model_path.name,
            sha256=inspection.get("sha256", ""),
        )
        return {
            "model_id": model_id,
            "inspection": inspection,
            "auto_profile": auto_profile,
        }

    @staticmethod
    def _preview_profile_hash(profile: dict) -> str:
        config = {k: v for k, v in profile.items() if k not in {"profile_id", "name", "created_at", "updated_at"}}
        return hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    def _prune_old_previews(self) -> None:
        if not self.previews_dir.is_dir():
            return
        sessions = sorted(
            (p for p in self.previews_dir.iterdir() if p.is_dir() and p.name.startswith("pv_")),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for stale in sessions[MAX_PREVIEW_SESSIONS:]:
            shutil.rmtree(stale, ignore_errors=True)

    def run_preview(
        self,
        profile_raw: dict[str, Any],
        *,
        pose_id: str = "standing",
        clip_id: str | None = None,
        actor_id: str | None = None,
        frame_idx: int = 0,
        render_size: int = 512,
        test_yaw_deg: float = 0.0,
    ) -> dict[str, Any]:
        profile = validate_and_normalize_profile(profile_raw)
        char_model = profile["character_model"]
        model_id, model_path = self.resolve_model_path(char_model.get("model_id") or char_model["model_path"])
        size_clamped = max(256, min(1024, int(render_size)))
        test_yaw = max(-180.0, min(180.0, float(test_yaw_deg or 0.0)))
        cache_key = None
        cache_path = self.previews_dir / "_builtin_standing_cache.json"
        if (
            model_id == "builtin_human_model"
            and not clip_id
            and (pose_id or "standing") == "standing"
            and size_clamped == 512
            and abs(test_yaw) <= 1e-4
        ):
            model_key = self._builtin_cache_key()
            inspection = self._read_cache(self.previews_dir / "_builtin_inspect_cache.json", model_key)
            if inspection is not None:
                auto = self._inspection_result(model_id, model_path, inspection)["auto_profile"]
                config_hash = self._preview_profile_hash(profile)
                if config_hash == self._preview_profile_hash(validate_and_normalize_profile(auto)):
                    cache_key = {**model_key, "profile_sha256": config_hash, "render_size": size_clamped}
        if cache_key is not None:
            cached = self._read_cache(cache_path, cache_key)
            if cached is not None:
                session = str(cached.get("session_id", ""))
                views = cached.get("views") or {}
                if (re.fullmatch(r"pv_[a-f0-9]{12}", session)
                        and views == {"front": "front.png", "side": "side.png", "top": "top.png"}
                        and all((self.previews_dir / session / name).is_file() for name in views.values())):
                    return {**cached, "profile": profile}

        if clip_id:
            pose_frame = load_scene_motion_frame(self.outputs_dir, clip_id, actor_id=actor_id, frame_idx=frame_idx)
        else:
            pose_frame = get_builtin_pose_frame(pose_id or "standing")
        if abs(test_yaw) > 1e-4:
            pose_frame = rotate_pose_frame_yaw(pose_frame, test_yaw)

        session_id = f"pv_{uuid.uuid4().hex[:12]}"
        session_dir = self.previews_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        profile_file = session_dir / "draft_profile.json"
        pose_file = session_dir / "pose_frame.json"
        profile_file.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
        pose_file.write_text(json.dumps(pose_frame, indent=2, ensure_ascii=False), encoding="utf-8")

        self._run_blender_studio(
            [
                "--mode", "preview",
                "--model", str(model_path),
                "--profile", str(profile_file),
                "--pose", str(pose_file),
                "--out-dir", str(session_dir),
                "--render-size", str(size_clamped),
            ],
            timeout=180,
        )
        result_file = session_dir / "preview_result.json"
        if not result_file.is_file():
            raise BlenderExportError("Blender 未生成 preview_result.json。")
        result = json.loads(result_file.read_text(encoding="utf-8"))
        result["session_id"] = session_id
        result["view_urls"] = {
            view: f"/api/retarget/previews/{session_id}/{filename}"
            for view, filename in (result.get("views") or {}).items()
        }
        result["profile"] = profile
        if cache_key is not None:
            self._write_cache(cache_path, cache_key, result)
        self._prune_old_previews()
        return result

    def list_profiles(self) -> list[dict[str, Any]]:
        return list_saved_profiles(self.profiles_dir)

    def get_profile(self, profile_id: str) -> dict[str, Any]:
        return load_profile_file(self.profiles_dir, profile_id)

    def delete_profile(self, profile_id: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", profile_id):
            raise ValueError(f"Invalid profile_id: {profile_id}")
        if profile_id == default_rigify_profile()["profile_id"]:
            raise ValueError("不能删除内置映射方案。")
        target = self.profiles_dir / f"{profile_id}.retarget.json"
        if target.resolve().parent != self.profiles_dir.resolve() or target.is_symlink() or not target.is_file():
            raise FileNotFoundError(f"Mapping profile not found: {profile_id}")
        target.unlink()

    def delete_model(self, model_id: str) -> None:
        if model_id == "builtin_human_model":
            raise ValueError("不能删除内置角色模型。")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", model_id):
            raise ValueError(f"Invalid model_id: {model_id}")
        target = self.custom_models_dir / model_id
        if target.resolve() != self.custom_models_dir.resolve() / model_id or not target.is_dir():
            raise FileNotFoundError(f"Model not found: {model_id}")
        shutil.rmtree(target)

    def save_profile(self, profile_raw: dict[str, Any]) -> dict[str, Any]:
        normalized = validate_and_normalize_profile(profile_raw)
        # Ensure referenced model path is valid and compute sha256 if empty
        char_model = normalized["character_model"]
        model_id, model_path = self.resolve_model_path(char_model.get("model_id") or char_model["model_path"])
        char_model["model_id"] = model_id
        char_model["model_path"] = self._to_repo_relative(model_path)
        char_model["filename"] = model_path.name
        char_model["format"] = model_path.suffix.lstrip(".").lower()
        if not char_model.get("sha256"):
            char_model["sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()

        saved_path = save_profile_file(self.profiles_dir, normalized)
        return {
            "profile": normalized,
            "profile_id": normalized["profile_id"],
            "file_path": self._to_repo_relative(saved_path),
            "download_url": f"/api/retarget/profiles/{normalized['profile_id']}?download=1",
        }

    def resolve_profile_for_pipeline(self, profile_id: str | Path | None) -> tuple[Path | None, Path | None]:
        """Resolve a saved profile ID or JSON path into (character_template_path, profile_json_path)."""
        if not profile_id:
            return None, None
        candidate = Path(str(profile_id))
        if candidate.is_file():
            profile = validate_and_normalize_profile(json.loads(candidate.read_text(encoding="utf-8")))
            profile_path = candidate.resolve()
        else:
            profile = self.get_profile(str(profile_id))
            profile_path = (self.profiles_dir / f"{profile['profile_id']}.retarget.json").resolve()
        char_model = profile["character_model"]
        _, model_path = self.resolve_model_path(char_model.get("model_id") or char_model["model_path"])
        return model_path, profile_path
