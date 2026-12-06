"""Loopback-only Blender Live Link client and headless add-on installer."""
from __future__ import annotations

from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import subprocess


def validate_live_port(raw_port=None) -> int:
    if raw_port is None:
        return 9876
    if type(raw_port) not in (int, str) or not str(raw_port).isascii() or not str(raw_port).isdigit():
        raise ValueError("Live Link 端口必须为 1024–65535 之间的整数。")
    port = int(raw_port)
    if not 1024 <= port <= 65535:
        raise ValueError("Live Link 端口须在 1024–65535 范围内。")
    return port


def _request(port, endpoint, timeout, payload=None):
    conn = HTTPConnection("127.0.0.1", validate_live_port(port), timeout=timeout)
    try:
        body = json.dumps(payload).encode() if payload is not None else None
        conn.request("POST" if body else "GET", "/v2b-live/" + endpoint, body,
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = json.loads(response.read(1024 * 1024))
        if not isinstance(data, dict):
            raise ValueError
        if response.status != 200 or not data.get("ok"):
            raise RuntimeError(data.get("error") or "Blender Live Link 请求失败。")
        return data
    except TimeoutError as exc:
        raise RuntimeError("等待 Blender 超时，请在 Blender 中检查同步状态。") from exc
    except (OSError, HTTPException, ValueError) as exc:
        raise RuntimeError("无法连接 Blender Live Link，请检查插件监听状态、端口或端口占用。") from exc
    finally:
        conn.close()


def probe_live_blender(port: int = 9876, timeout: float = .8) -> dict:
    port = validate_live_port(port)
    try:
        data = _request(port, "ping", timeout)
        if data.get("app") != "blender":
            raise RuntimeError("该端口由其他程序占用。")
        return {**data, "connected": True, "port": port, "error": None}
    except RuntimeError as exc:
        return dict(connected=False, port=port, blender_version=None, scene=None,
                    filepath=None, addon_version=None, error=str(exc))


def push_blend_to_live_blender(blend_path: Path, *, job_id: str, port: int = 9876,
                               mode: str = "replace_v2b", timeout: float = 30.) -> dict:
    if mode not in ("replace_v2b", "open_file"):
        raise ValueError("同步模式无效。")
    path = Path(blend_path).resolve()
    if path.suffix.lower() != ".blend":
        raise ValueError("请选择 Blender .blend 工程。")
    if not path.is_file():
        raise FileNotFoundError("任务的 Blender 工程不存在。")
    return _request(port, "sync", timeout, dict(blend_path=str(path), mode=mode, job_id=job_id))


def install_live_link_addon(addon_path: Path, blender_exe: str | None = None, timeout: float = 60.) -> dict:
    from ..core.pipeline_orchestrator import _find_blender_executable

    exe = blender_exe or _find_blender_executable()
    if not exe:
        raise RuntimeError("未发现 Blender，请安装 Blender 或配置 V2B_BLENDER_EXECUTABLE。")
    path = Path(addon_path).resolve(strict=True)
    module = "v2b_live_link_addon"
    script = f"""
import bpy, json, sys
bpy.ops.preferences.addon_install(filepath={str(path)!r}, overwrite=True)
bpy.ops.preferences.addon_enable(module={module!r})
if {module!r} not in bpy.context.preferences.addons:
    raise RuntimeError('Live Link enable failed')
if 'FINISHED' not in bpy.ops.wm.save_userpref():
    raise RuntimeError('Could not save user preferences')
print('V2B_INSTALLED=' + json.dumps(sys.modules[{module!r}].__file__))
"""
    try:
        proc = subprocess.run([exe, "--background", "--python-exit-code", "1", "--python-expr", script],
                              capture_output=True, timeout=timeout, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Blender 插件安装超时。") from exc
    paths = [s.partition("=")[2] for s in proc.stdout.splitlines() if s.startswith("V2B_INSTALLED=")]
    if proc.returncode or not paths:
        raise RuntimeError("Blender 未完成插件安装：" + (proc.stderr or proc.stdout)[-600:])
    return dict(ok=True, blender=str(exe), module=module, installed_path=json.loads(paths[-1]))
