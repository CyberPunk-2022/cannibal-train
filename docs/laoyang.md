# 老杨 · 实验助手

在看板右下角悬停，蓝发小人会挥手并显示「问问老杨」。点击打开对话，输入问题后按 Enter 发送，Shift + Enter 换行。回复通过 SSE 实时显示，支持 Markdown 表格、列表和代码块。若 Markdown 组件加载失败，界面会保留纯文本。

拖住标题栏移动聊天窗，拖动四边或四角调整大小。双击标题栏或点击右上角的最大化按钮可放大和还原。调整过的布局会保存在当前浏览器，点「恢复默认布局」可回到右下角。也可以按 Tab 聚焦「老杨」标题，用方向键移动、Shift 加方向键调整大小、Home 恢复默认。

可以先问「按相同的数据划分比较最近的实验，哪一类漏检最多？」。在任务详情页也可以直接问「这个任务从第几轮开始过拟合？请根据验证曲线给出下一轮只改一个变量的方案。」

## 从仓库根目录启动

看板负责训练和 GPU 调度，助手独立运行并提供页面。请先确认没有训练或排队任务。已有看板使用 8003 时，先将它切换到 18003。同一数据库只运行一个训练看板实例。

在训练环境中运行以下命令。

```bash
python -m pip install -r requirements.txt
python scripts/dashboard.py --host 127.0.0.1 --port 18003
```

另开终端，使用 Python 3.11 或更高版本。助手可单独使用虚拟环境。

```bash
python -m pip install -r requirements-assistant.txt
python scripts/laoyang.py
```

打开 [本机看板](http://127.0.0.1:8003/)，点击老杨右上角的「模型设置」，填入专用 DeepSeek API Key。通过界面填写的 Key 只在助手运行期间生效，重启训练看板不会清除它。助手也可在启动时从环境变量读取以下配置。

| 变量 | 用途 |
| --- | --- |
| `DEEPSEEK_API_KEY` | 给整个助手实例使用的 Key，所有项目共用 |
| `LAOYANG_MODEL` | 默认使用 `deepseek-v4-flash` |
| `DEEPSEEK_BASE_URL` | 可选，须支持 DSH 使用的 Messages 协议和工具调用 |

远程使用时，两个服务都只监听服务器回环地址。请在本机执行下面的命令，把 `training-host` 换成 SSH 别名，然后保持隧道连接。

```bash
ssh -NT -L 127.0.0.1:8003:127.0.0.1:8003 training-host
```

这是供可信用户使用的单用户界面，没有独立账户或项目级权限管理。不要把端口暴露到公网。对话、工具读取的代码片段、日志和实验数据会按需发送给模型服务。使用前请确认数据可以共享，避免在消息或项目源码中写入密钥。

## 工具和确认

每轮对话都在独立的 DeepSeek Harness 进程中运行。助手通过 MCP 调用下列工具，禁用了通用终端和文件系统工具。切换项目会切换对话。进入任务详情页会带上当前任务编号。

| 操作 | 工具 | 执行条件 |
| --- | --- | --- |
| 查询项目、模型模板、实验、评估、训练曲线和告警 | `project_info`、`list_experiments`、`inspect_run`、`training_history`、`recent_alerts` | 只读，限当前项目的实验 |
| 搜索代码、按行阅读文件 | `search_code`、`read_code` | 读取项目源码、配置、脚本、测试和文档，排除数据集、输出目录和隐藏文件 |
| 创建任务、启动、停止、续训、评估 | `create_task`、`manage_task` | 变更前确认，查询评估进度无需确认。训练经过原看板调度 |
| 修改现有源码或模板 | `propose_edit` | 确认差异后备份并替换唯一匹配片段，仅允许模型、训练、数据处理、评估和模型模板目录 |
| 重启训练看板 | `restart_dashboard` | 需开启托管并确认。重启可能打断评估或推理 |

确认卡等待 3 分钟，拒绝或超时后操作失效。停止回复不会撤销已经执行的操作。修改代码和重启看板前会检查所有项目的训练队列，有正在运行或排队的任务时会拒绝执行。修改代码会影响共用该目录的项目，请先审阅差异。Python 编译检查和 YAML 解析不保证训练行为正确。助手不会自动提交、推送或部署更改。

## 可选的看板重启

在 Linux 或 macOS 上，可改用下面的方式启动这两个进程。保留命令参数顺序，两个终端都从同一仓库根目录运行。

```bash
# 训练环境
mkdir -p output
python -u scripts/dashboard.py --host 127.0.0.1 --port 18003 > output/dashboard.log 2>&1 &
echo $! > output/dashboard.pid
```

```bash
# 助手环境
python scripts/laoyang.py --dashboard-pid-file output/dashboard.pid
```

助手会核对 PID、工作目录、启动参数和解释器，再重启对应进程并检查项目接口。若看板已经退出，请手动启动并更新 PID 文件。重启后的日志位于助手状态目录的 `dashboard.log`。

## 数据和故障恢复

- `--port` 默认 8003，提供静态页面和对话接口。普通 HTTP 和 WebSocket 请求转给 `--dashboard-port` 指定的内部看板，默认 18003。单独使用原先的 `scripts/dashboard.py` 仍可运行普通看板。
- `--project-root` 默认指向当前仓库。若助手部署在独立目录，请将它指向训练看板实际使用的仓库。训练服务暂不可用时，老杨仍可对话、读取代码并只读查询该目录下的 SQLite 历史和训练日志。
- `--state-dir` 默认指向助手仓库的 `output/laoyang`，其中包含对话数据库 `assistant.sqlite`、DSH 会话和 `backups` 原文件备份。新开对话会切换会话，旧记录仍在磁盘上。请保护该目录，每个目录只运行一个助手实例。
- 安装 `requirements-dev.txt` 和 `requirements-assistant.txt` 后可执行 `python -m unittest discover -s tests -v`，无需真实 Key。
