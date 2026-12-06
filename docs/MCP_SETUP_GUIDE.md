# V2B Studio MCP Server 接入指南

V2B Studio 已内置标准的 **Model Context Protocol (MCP)** 服务端（[src/v2b/mcp_server.py](../src/v2b/mcp_server.py)），支持通过 `stdio` 或 `streamable-http` 协议让 AI 编程助手与桌面端代理直接调用视频分析、多人人体/相机重建、Blender 工程导出与 Retarget Studio 动作重定向能力。

---

## 1. 安装依赖

确保当前 Python 3.10+ 环境已安装官方 `mcp` SDK：

```powershell
python -m pip install mcp
```

或使用可选依赖从项目根目录安装命令行入口 `v2b-mcp`：

```powershell
python -m pip install -e ".[mcp]"
```

---

## 2. 启动方式

### `stdio` 模式（默认，推荐用于 Antigravity / Claude Desktop / Cursor）

```powershell
$env:PYTHONPATH = "f:\Videoto3D\src"
python -m v2b.mcp_server
```

若已安装 `pip install -e ".[mcp]"`，也可以直接运行：

```powershell
v2b-mcp
```

### `streamable-http` 模式（本地 HTTP MCP 服务）

```powershell
$env:PYTHONPATH = "f:\Videoto3D\src"
python -m v2b.mcp_server --transport streamable-http --host 127.0.0.1 --port 8765
```

可选参数 `--data-dir <目录>` 可覆盖默认的 `V2B_DATA_DIR`（`outputs/`、`uploads/` 与 `retarget_profiles/` 存储目录）。

---

## 3. MCP 客户端配置示例

### Antigravity / Claude Desktop / Cursor (`mcpServers`)

将以下配置添加到客户端的 MCP 配置文件中（Windows 路径按实际仓库位置调整）：

```json
{
  "mcpServers": {
    "v2b-studio": {
      "command": "python",
      "args": ["-m", "v2b.mcp_server"],
      "cwd": "F:/Videoto3D",
      "env": {
        "PYTHONPATH": "F:/Videoto3D/src"
      }
    }
  }
}
```

如果使用独立的 Conda / venv Python，建议把 `"command"` 写为解释器绝对路径（例如 `"D:/anaconda/python.exe"`）。

---

## 4. 提供的 Tools 与 Resources

### Tools（18 个）

| 类别 | Tool 名称 | 说明 |
| --- | --- | --- |
| Live Link | `v2b_blender_live_status` | 检测本机正在运行的 Blender Live Link 插件监听状态 |
| Live Link | `v2b_sync_to_live_blender` | 将指定任务导出的 `.blend` 无损热同步到正在运行的 Blender（仅限本地回环） |
| 环境与存储 | `v2b_health` | 检查显卡 VRAM 配额、Blender 可用性、当前运行中任务及输出目录 |
| 环境与存储 | `v2b_storage_summary` | 查看 `outputs/`、临时上传与预览缓存占用空间 |
| 镜头预检 | `v2b_preflight_video` | 校验本地视频格式、分辨率/FPS，并自动检测镜头切分点（`default_shots`） |
| 异步任务 | `v2b_run_video_job` | 提交单镜头本地视频导出任务，立即返回 `job_id` |
| 异步任务 | `v2b_run_multi_shot_job` | 按显式镜头切分计划提交多镜头导出任务 |
| 异步任务 | `v2b_run_demo_job` | 提交演示或内置缓存样片任务用于验证 Blender 导出链路 |
| 任务管理 | `v2b_list_jobs` | 列出活跃及历史任务摘要 |
| 任务管理 | `v2b_get_job_status` | 查询任务进度、阶段、ETA、日志或最终产物路径 |
| 任务管理 | `v2b_cancel_job` | 取消排队中或正在执行的任务 |
| 任务管理 | `v2b_get_job_manifest` | 读取完成任务的清单摘要（`include_full=True` 可看完整清单） |
| 任务管理 | `v2b_rebake_job` | 复用已有推理缓存，快速切换角色/关键帧步长/FK-IK 模式重烘焙 `.blend` |
| 重定向 | `v2b_list_models` | 列出可用角色模型（`.blend` / `.fbx`）和内置校准动作 |
| 重定向 | `v2b_list_profiles` | 列出已保存的 `.retarget.json` 映射方案 |
| 重定向 | `v2b_inspect_character_model` | 使用 Blender 解析角色骨架与绑定信息并生成自动映射方案 |
| 重定向 | `v2b_preview_retarget` | 渲染 front/side/top 三视图校准图，支持通过 `return_images` 直接内联返回 PNG 图像 |
| 重定向 | `v2b_save_retarget_profile` | 校验并保存自定义动作重定向映射方案 |

### Resources（5 个只读资源）

- `v2b://health` — 运行时健康与 GPU/Blender 状态
- `v2b://jobs` — 历史与当前任务列表
- `v2b://jobs/{job_id}/manifest` — 指定任务的清单摘要与 `.blend` 路径
- `v2b://retarget/models` — 可用角色模型列表
- `v2b://retarget/profiles` — 已保存映射方案列表

---

## 5. 典型 Agent 调用流程

1. 调用 `v2b_health` 确认 Blender 与 GPU 状态正常。
2. 调用 `v2b_preflight_video(video_path="...")` 检查视频参数与镜头切分点。
3. 根据是否多镜头，调用 `v2b_run_video_job` 或 `v2b_run_multi_shot_job` 获取 `job_id`。
4. 轮询 `v2b_get_job_status(job_id)` 直到 `status == "completed"`。
5. 调用 `v2b_get_job_manifest(job_id)` 获取生成的 `master_integrated.blend` 等工程路径；如需更换角色或调整 FK/IK，可先用 `v2b_preview_retarget` 看图校准，再调用 `v2b_rebake_job` 秒级重烘焙。
