"""Project-scoped MCP tool implementations. All GPU work goes through the dashboard."""
from __future__ import annotations

import difflib
import hashlib
import inspect
import json
import os
import re
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Literal, get_type_hints

import httpx
import psutil
import yaml
from pydantic import ConfigDict, create_model

from . import experiments
from .context import SKILLS, skill
from .history import History

TOOLS = {}


def tool(fn):
    hints = get_type_hints(fn)
    fields = {k: (hints[k], ... if p.default is p.empty else p.default)
              for k, p in inspect.signature(fn).parameters.items() if k != "self"}
    schema = create_model(fn.__name__, __config__=ConfigDict(extra="forbid", strict=True), **fields)
    TOOLS[fn.__name__] = (fn, schema)
    return fn


def specs():
    return [{"name": name, "description": fn.__doc__, "inputSchema": schema.model_json_schema()}
            for name, (fn, schema) in TOOLS.items()]


def excerpt(value, size=14000):
    return json.dumps(value, ensure_ascii=False, default=str)[:size]


def redact(text):
    text = re.sub(r"(?i)(api[_-]?key|authorization|password|token|secret)([\s'\":=]+)[^,\n]{3,}",
                  r"\1\2[hidden]", text)
    return re.sub(r"\b(?:sk-|ghp_|github_pat_)[\w-]{12,}", "[hidden]", text)


class Tools:
    def __init__(self, project, sid, root, state, port, pid_file=None):
        self.project = project
        self.sid = sid
        self.root = Path(root)
        self.state = Path(state)
        self.history = History(self.state)
        self.port = port
        self.pid_file = Path(pid_file) if pid_file else None
        self.base = f"http://127.0.0.1:{port}/api"

    def call(self, name, arguments):
        fn, schema = TOOLS[name]
        return fn(self, **schema.model_validate(arguments).model_dump())

    def request(self, path, payload=None):
        with httpx.Client(timeout=15, trust_env=False) as client:
            res = client.get(self.base + path) if payload is None else client.post(self.base + path, json=payload)
        if not res.is_success:
            raise ValueError(f"看板返回 {res.status_code}，{res.text[:250]}")
        return res.json()

    def action(self, description, perform):
        event = self.history.approve(self.sid, description)
        try:
            result = perform()
        except Exception:
            self.history.change(self.sid, event, "running", "failed")
            raise
        self.history.change(self.sid, event, "running", "done")
        return result

    def rows(self):
        try:
            tasks = self.request("/tasks?project_id=" + self.project)
            return [task for task in tasks if task.get("project_id") == self.project]
        except httpx.TransportError:
            # Read-only access remains available while the dashboard restarts.
            path = self.root / "output/dashboard/dashboard.sqlite"
            db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=2)
            try:
                db.row_factory = sqlite3.Row
                rows = []
                for record in db.execute("SELECT * FROM tasks WHERE project_id=? ORDER BY created_at DESC",
                                         (self.project,)):
                    t = dict(record)
                    t["config"] = json.loads(t.pop("config_json") or "{}")
                    t["eval_metrics"] = json.loads(t.pop("eval_metrics_json") or "{}")
                    rows.append(t)
                return rows
            finally:
                db.close()

    def row(self, task_id):
        if re.fullmatch(r"[a-zA-Z0-9_-]+", task_id):
            for task in self.rows():
                if task["id"] == task_id and task["project_id"] == self.project:
                    return task
        raise ValueError("未找到当前项目的任务")

    def project_record(self):
        try:
            project = self.request("/projects/" + self.project)
        except httpx.TransportError:
            path = self.root / "output/dashboard/dashboard.sqlite"
            db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=2)
            try:
                db.row_factory = sqlite3.Row
                row = db.execute("SELECT * FROM projects WHERE id=?", (self.project,)).fetchone()
                project = dict(row) if row else {}
                for k in ("class_names", "split_ratio"):
                    project[k] = json.loads(project.get(k + "_json") or "[]")
            finally:
                db.close()
        if not isinstance(project, dict) or project.get("id") != self.project:
            raise ValueError("当前项目不存在")
        return project

    def summary(self, task):
        return experiments.summary(self.root, task)

    @tool
    def list_experiments(self, offset: int = 0, limit: int = 10, current_classes: bool = False):
        """实验分页（含早停、配置来源）。current_classes 仅保留与当前项目类别顺序相同的任务。"""
        rows = self.rows()
        if current_classes:
            classes = self.project_record().get("class_names")
            rows = [t for t in rows if classes and (t.get("config") or {}).get("class_names") == classes]
        start = max(0, offset)
        runs = []
        for task in rows[start:start+max(1, min(limit, 30))]:
            item = self.summary(task)
            if runs and len(excerpt([*runs, item])) > 13200:
                break
            runs.append(item)
        end = start + len(runs)
        return {"total": len(rows), "next_offset": end if end < len(rows) else None, "runs": runs}

    @tool
    def compare_experiments(self, task_ids: list[str] | None = None, split: Literal["val", "test"] = "val",
                            offset: int = 0):
        """传入任务 ID 对比，默认全部同类别顺序任务。按完整配置及评估口径分组，均值、样本标准差和证据。每页最多 8 组，每组列最近 12 个 ID。"""
        rows = self.rows()
        if task_ids:
            ids = set(task_ids)
            rows = [t for t in rows if t["id"] in ids]
            if len(rows) != len(ids):
                raise ValueError("请只选择本项目已有的任务")
        else:
            classes = self.project_record().get("class_names")
            rows = [t for t in rows if classes and (t.get("config") or {}).get("class_names") == classes]
        return experiments.page(experiments.compare(rows, split), offset)

    @tool
    def read_skill(self, name: str):
        """加载分析或操作流程，传入系统提示中的英文技能名。"""
        return {"skill": SKILLS.get(name), "workflow": skill(name)}

    @tool
    def project_info(self):
        """读取当前项目类别、划分参数和可用训练模板路径。"""
        project = self.project_record()
        return {"project": {k: project.get(k) for k in ("name", "class_names", "split_seed", "split_ratio")},
                "templates": [c["path"] for c in self.request("/configs")]}

    @tool
    def inspect_run(self, task_id: str):
        """读取实验配置、评估指标、各类别表现和训练状态。"""
        task = self.row(task_id)
        cfg = task["config"]
        return {**self.summary(task), "config": {k: cfg.get(k) for k in (
            "class_names", "train", "model", "optimizer", "eval", "scheduler", "split_seed")},
            "evaluation": task.get("eval_metrics")}

    @tool
    def training_history(self, task_id: str, tail: int = 20, log: bool = False):
        """查询最近各轮训练和验证损失、学习率，log=true 时返回日志末尾。"""
        row = self.row(task_id)
        count = max(1, min(tail, 100))
        try:
            path = "/metrics/" + task_id
            if log:
                return self.request(path + f"/log?tail={count}")["lines"]
            return self.request(path)[-count:]
        except httpx.TransportError:
            from collections import deque
            path = Path(row["train_log" if log else "metrics_log"]).resolve()
            path.relative_to((self.root / "output").resolve())
            with path.open(encoding="utf-8", errors="replace") as f:
                return list(deque(f, maxlen=count))

    @tool
    def recent_alerts(self):
        """当前项目的近期训练告警。"""
        rows = self.request("/alerts/?limit=100")["items"]
        return [{k: r.get(k) for k in ("ts", "task_id", "code_slug", "code", "task_name")}
                for r in rows if r.get("project_id") == self.project][:20]

    @tool
    def create_task(self, name: str, model_config_path: str, epochs: int, batch_size: int,
                    lr: float | None = None, start: bool = False):
        """按现有模板提交训练方案，需要用户确认。start=true 时创建后自动进入训练队列。"""
        if not name.strip() or len(name) > 60 or any(x in name for x in ("/", "\\", "..", "\n")):
            raise ValueError("请使用简短任务名")
        if model_config_path not in [c["path"] for c in self.request("/configs")]:
            raise ValueError("请先通过 project_info 选择可用的模板路径")
        if not (1 <= epochs <= 10000 and 1 <= batch_size <= 2048 and (lr is None or 0 < lr <= 1)):
            raise ValueError("无效的训练参数")
        overrides = {"train": {"epochs": epochs, "batch_size": batch_size}}
        if lr is not None:
            overrides["optimizer"] = {"lr": lr}
        body = dict(project_id=self.project, name=name, model_config_path=model_config_path, overrides=overrides)

        def submit():
            created = self.request("/tasks", body)
            if start:
                try:
                    created = self.request("/tasks/" + created["id"] + "/start", {})
                except (ValueError, httpx.HTTPError):
                    return {**self.summary(created), "warning": "任务已创建，请核对启动状态，勿重复创建"}
            return self.summary(created)

        title = "创建并启动训练" if start else "创建待训练任务"
        detail = f"{title} · {name}\n{model_config_path}\n{epochs} 轮 · Batch {batch_size} · 学习率 {lr or '默认'}"
        return self.action(detail, submit)

    @tool
    def manage_task(self, task_id: str, action: Literal["start", "stop", "resume", "evaluate", "eval_status"],
                    extra_epochs: int = 10, split: Literal["val", "test"] = "val"):
        """启动、停止、创建续训任务、评估或查询评估进度。改变状态前由前端确认。"""
        t = self.row(task_id)
        path = "/tasks/" + task_id
        if action == "eval_status":
            return self.request(path + "/eval/status")
        if action == "resume" and not 1 <= extra_epochs <= 10000:
            raise ValueError("无效的追加轮数")
        labels = {"start": "启动训练", "stop": "停止训练或取消排队", "resume": f"创建续训任务，追加 {extra_epochs} 轮",
                  "evaluate": f"在 {split} 集上评估"}
        route = f"eval/start?split={split}" if action == "evaluate" else action

        def submit():
            result = self.request(path + "/" + route, {"extra_epochs": extra_epochs} if action == "resume" else {})
            return result if action == "evaluate" else self.summary(result)
        return self.action(f"{labels[action]} · {t['name']}\n任务 {task_id}", submit)

    SOURCE_PATHS = ("src", "scripts", "tests", "configs", "docs", "README*", "requirements*")

    def sources(self):
        # Include local model variants, but exclude data, hidden files and generated artifacts.
        files = subprocess.check_output([
            "git", "-C", str(self.root), "ls-files", "-z", "--cached", "--others",
            "--exclude-standard", "--", *self.SOURCE_PATHS,
        ], timeout=5)
        for name in files.decode().split("\0"):
            path = self.root / name
            if any(part.startswith(".") for part in Path(name).parts):
                continue
            if not name or path.suffix not in {".py", ".yaml", ".yml", ".md", ".html", ".css", ".js", ".cjs", ".txt"}:
                continue
            if not (name.startswith(("src/", "scripts/", "configs/", "docs/", "tests/", "README", "requirements"))):
                continue
            if path.is_relative_to(self.state) or path.name in {"PROJECT.md", "assistant.sqlite"}:
                continue
            if not path.is_symlink() and path.is_file() and path.resolve().is_relative_to(self.root):
                yield name

    @tool
    def search_code(self, query: str = "", offset: int = 0):
        """列出项目代码或查找普通字符串，按文件和行号分页。"""
        import itertools

        def matches():
            for name in self.sources():
                if not query or query.casefold() in name.casefold():
                    yield name
                elif (self.root / name).stat().st_size <= 1000000:
                    with (self.root / name).open(encoding="utf-8", errors="replace") as f:
                        for n, line in enumerate(f, 1):
                            if query.casefold() in line.casefold():
                                yield f"{name}:{n} {line.strip()[:200]}"
        start = max(0, offset)
        return list(itertools.islice(matches(), start, start + 60))

    def source(self, path):
        if path not in self.sources():
            raise ValueError("请从 search_code 返回的项目源码中选择文件")
        source = self.root / path
        if source.stat().st_size > 1000000:
            raise ValueError("文件过大")
        return source

    @tool
    def read_code(self, path: str, line: int = 1, count: int = 100):
        """读取指定项目源文件的行。"""
        start = max(1, line)
        lines = self.source(path).read_text(encoding="utf-8").splitlines()
        return [f"{n} {s}" for n, s in enumerate(lines[start-1:start-1+min(max(count, 1), 180)], start)]

    def idle(self):
        if any(t["status"] in ("running", "queued") for t in self.request("/tasks")):
            raise ValueError("仍有训练或排队任务，请稍后再操作")

    @tool
    def propose_edit(self, path: str, original: str, replacement: str):
        """对现有源码做一次精确替换。显示 diff 供确认，备份原文件。不会提交或推送。"""
        file = self.source(path)
        if not path.startswith(("src/models/", "src/training/", "src/data/", "src/evaluation/", "configs/models/")):
            raise ValueError("仅允许改动训练、模型、评估、数据处理源码和模型模板")
        raw = file.read_bytes()
        before = raw.decode().replace("\r\n", "\n")
        if not original or before.count(original) != 1 or original == replacement:
            raise ValueError("目标片段必须唯一且有实际改动")
        after = before.replace(original, replacement)
        if file.suffix == ".py":
            compile(after, path, "exec")
        elif file.suffix in (".yml", ".yaml"):
            yaml.safe_load(after)
        diff = "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True), path, path))
        if len(diff) > 6000 or redact(diff) != diff:
            raise ValueError("请缩小修改范围并排除敏感内容")

        def apply():
            self.idle()
            if self.source(path).read_bytes() != raw:
                raise ValueError("文件已变化，请重新检查")
            backup = self.state / "backups" / hashlib.sha256(raw).hexdigest() / path
            backup.parent.mkdir(parents=True, exist_ok=True)
            backup.write_bytes(raw)
            tmp = file.with_name(file.name + "." + self.sid + ".tmp")
            try:
                with tmp.open("xb") as stream:
                    stream.write(after.replace("\n", "\r\n" if b"\r\n" in raw else "\n").encode())
                tmp.chmod(file.stat().st_mode)
                os.replace(tmp, file)
            finally:
                tmp.unlink(missing_ok=True)
            return {"changed": path, "backup": str(backup.relative_to(self.state))}
        return self.action("修改源文件 · " + path + "\n" + diff, apply)

    @tool
    def restart_dashboard(self):
        """只重启已托管的本项目看板进程。需确认，训练或排队时拒绝。"""
        if not self.pid_file:
            raise ValueError("未配置托管进程")

        def restart():
            pid = int(self.pid_file.read_text().strip())
            worker = psutil.Process(pid)
            args = worker.cmdline()
            expected = ["scripts/dashboard.py", "--host", "127.0.0.1", "--port", str(self.port)]
            if Path(worker.cwd()).resolve() != self.root or args[1:] not in (expected, ["-u", *expected]):
                raise ValueError("看板进程身份不匹配")
            self.idle()
            # Preserve the dashboard's venv and CUDA settings. The resolved
            # executable alone can point at a system Python without the venv.
            env = {k: v for k, v in worker.environ().items() if not k.startswith(("DSH_", "DEEPSEEK_"))}
            if os.path.dirname(args[0]):
                python = self.root / args[0]
            else:
                python = Path(shutil.which(args[0], path=env.get("PATH", "")) or worker.exe())
            if not python.samefile(worker.exe()):
                raise ValueError("训练环境已变化，请手动重启看板")
            worker.terminate()
            worker.wait(timeout=25)
            with (self.state / "dashboard.log").open("ab") as log:
                new = subprocess.Popen([python, "-u", *expected], cwd=self.root, start_new_session=True,
                                       stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                       env=env)
            self.pid_file.write_text(str(new.pid))
            for _ in range(50):
                if new.poll() is not None:
                    break
                try:
                    self.request("/projects")
                    return "看板已重启并通过健康检查"
                except httpx.HTTPError:
                    time.sleep(0.5)
            raise ValueError("看板启动未通过健康检查，请查看 dashboard.log")
        return self.action("重启训练看板 · 可能中断正在进行的评估或推理", restart)
