"""
告警注册表：数字码 + 元数据 + 可选轮询/生命周期钩子 + 可空后处理。
写入 dashboard.sqlite 的 alerts 表经 emit_alert；列为 record_id/ts/code/code_slug/task 等，detail 为 JSON。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable

import yaml

from .db import DASHBOARD_DB_LOCK, alerts_clear, alerts_insert_record

logger = logging.getLogger("dashboard.alert_registry")

# 与 TaskStore 共用，供外部如需与告警写入串行化时引用
ALERTS_JSONL_LOCK = DASHBOARD_DB_LOCK

# 仓库内默认告警配置（主来源，低耦合）
_BUNDLED_ALERT_CONFIG = (
    Path(__file__).resolve().parent.parent.parent.parent / "configs" / "dashboard" / "alert_config.yaml"
)

_FALLBACK_ALERT_KEYS: dict[str, Any] = {
    "enabled": True,
    "poll_interval_sec": 30.0,
    "gpu_util_threshold_pct": 8,
    "gpu_low_duration_sec": 180,
    "cooldown_sec": 3600,
    "max_alert_lines": 10000,
    "residual_train_guard_enabled": True,
    "residual_train_guard_kill": True,
    "trn_gpu_idle_pyspy_dump": True,
    "pyspy_timeout_sec": 30.0,
    "pyspy_log_max_bytes": 100_000,
}


class AlertCode(IntEnum):
    """稳定数字告警码（勿改已有值，新告警递增）。"""

    TRN_GPU_IDLE = 1001
    TRN_RESIDUAL_TRAIN = 1002


# 旧版仅写字符串 code 时的兼容映射
LEGACY_SLUG_TO_ID: dict[str, int] = {
    "TRN_GPU_IDLE": int(AlertCode.TRN_GPU_IDLE),
    "TRN_RESIDUAL_TRAIN": int(AlertCode.TRN_RESIDUAL_TRAIN),
}

PostFireFn = Callable[[dict[str, Any], dict[str, Any]], None]
# 第一个参数为 AlertMonitor，避免循环导入不写具体类型
PollTickFn = Callable[[Any], None]
BeforeTrainFn = Callable[..., None]


@dataclass(frozen=True)
class AlertDefinition:
    """单条告警注册项：list 为权威来源，见 register_alert 构建 BY_ID/BY_SLUG。"""

    id: int
    slug: str
    display_name: str
    post_fire: PostFireFn | None = None
    poll_tick: PollTickFn | None = None
    before_train_start: BeforeTrainFn | None = None


_ALERT_DEFINITIONS: list[AlertDefinition] = []
_BY_ID: dict[int, AlertDefinition] = {}
_BY_SLUG: dict[str, AlertDefinition] = {}


def register_alert(defn: AlertDefinition) -> None:
    if defn.id in _BY_ID:
        raise ValueError(f"告警 id 重复: {defn.id}")
    if defn.slug in _BY_SLUG:
        raise ValueError(f"告警 slug 重复: {defn.slug}")
    _ALERT_DEFINITIONS.append(defn)
    _BY_ID[defn.id] = defn
    _BY_SLUG[defn.slug] = defn


def alert_definitions() -> tuple[AlertDefinition, ...]:
    return tuple(_ALERT_DEFINITIONS)


def get_alert_by_id(aid: int) -> AlertDefinition | None:
    return _BY_ID.get(aid)


def get_alert_by_slug(slug: str) -> AlertDefinition | None:
    return _BY_SLUG.get(slug)


def iter_poll_alerts() -> list[AlertDefinition]:
    return [d for d in _ALERT_DEFINITIONS if d.poll_tick is not None]


def iter_before_train_alerts() -> list[AlertDefinition]:
    return [d for d in _ALERT_DEFINITIONS if d.before_train_start is not None]


def resolve_definition_for_code(code: Any, code_slug: str | None = None) -> AlertDefinition | None:
    if isinstance(code, int):
        d = get_alert_by_id(code)
        if d:
            return d
    if isinstance(code, str):
        if code.isdigit():
            d = get_alert_by_id(int(code))
            if d:
                return d
        return get_alert_by_slug(code) or _from_legacy_slug(code)
    if code_slug:
        return get_alert_by_slug(code_slug) or _from_legacy_slug(code_slug)
    return None


def _from_legacy_slug(slug: str) -> AlertDefinition | None:
    aid = LEGACY_SLUG_TO_ID.get(slug)
    return get_alert_by_id(aid) if aid is not None else None


def normalize_record_codes(record: dict[str, Any], defn: AlertDefinition) -> dict[str, Any]:
    out = dict(record)
    out["code"] = defn.id
    out["code_slug"] = defn.slug
    return out


def _data_dir_from_alerts_path(path: Path) -> Path:
    """兼容历史上传入 data_dir / 'alerts.jsonl' 的调用方式。"""
    if path.name == "alerts.jsonl":
        return path.parent
    if path.is_dir():
        return path
    return path.parent


def emit_alert(
    path: Path,
    record: dict[str, Any],
    *,
    definition: AlertDefinition,
    cfg: dict[str, Any] | None = None,
    extra_post_ctx: dict[str, Any] | None = None,
) -> None:
    """写入 SQLite alerts 表并执行该告警注册的 post_fire（若有）。"""
    rec = normalize_record_codes(record, definition)
    data_dir = _data_dir_from_alerts_path(path)
    max_keep = int((cfg or {}).get("max_alert_lines", _FALLBACK_ALERT_KEYS["max_alert_lines"]))
    append_alert_jsonl(data_dir, rec, max_keep=max_keep)
    if definition.post_fire is not None:
        ctx: dict[str, Any] = {}
        if cfg is not None:
            ctx["config"] = cfg
        if extra_post_ctx:
            ctx.update(extra_post_ctx)
        try:
            definition.post_fire(rec, ctx)
        except Exception:
            logger.exception("告警后处理异常 slug=%s id=%s", definition.slug, definition.id)


def enrich_record_for_api(record: dict[str, Any]) -> dict[str, Any]:
    """为 API 列表补充 display_name、code_display；不修改持久化中的原始 dict。"""
    item = dict(record)
    slug = item.get("code_slug")
    code = item.get("code")
    dfn = resolve_definition_for_code(code, slug if isinstance(slug, str) else None)
    if dfn is None and isinstance(code, str) and not str(code).isdigit():
        dfn = resolve_definition_for_code(None, code)
    if dfn:
        item.setdefault("display_name", dfn.display_name)
        item["code_display"] = f"{dfn.id} · {dfn.slug}"
    else:
        c = item.get("code", "?")
        s = item.get("code_slug", "")
        item.setdefault("display_name", "未知告警")
        item["code_display"] = f"{c}" + (f" · {s}" if s else "")
    pn = item.get("project_name")
    pid = item.get("project_id")
    if pn:
        item.setdefault("project_display", str(pn))
    elif pid:
        item.setdefault("project_display", str(pid))
    return item


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return raw if isinstance(raw, dict) else {}


def load_alert_config(data_dir: Path) -> dict[str, Any]:
    """加载告警配置：仓库默认 → 合并 output/dashboard/alert_config.yaml。"""
    cfg: dict[str, Any] = {}
    if _BUNDLED_ALERT_CONFIG.is_file():
        try:
            cfg = _load_yaml_dict(_BUNDLED_ALERT_CONFIG)
        except Exception as e:
            logger.warning("读取仓库告警配置 %s 失败: %s", _BUNDLED_ALERT_CONFIG, e)
            cfg = {}
    else:
        logger.warning("未找到仓库告警配置 %s，使用代码兜底键", _BUNDLED_ALERT_CONFIG)

    if not cfg:
        cfg = dict(_FALLBACK_ALERT_KEYS)
    else:
        for k, v in _FALLBACK_ALERT_KEYS.items():
            if k not in cfg:
                cfg[k] = v

    overlay = data_dir / "alert_config.yaml"
    if overlay.is_file():
        try:
            user = _load_yaml_dict(overlay)
            for k, v in user.items():
                cfg[k] = v
        except Exception as e:
            logger.warning("读取数据目录 alert_config.yaml 失败，忽略覆盖: %s", e)

    return cfg


def append_alert_jsonl(
    path: Path,
    record: dict[str, Any],
    *,
    max_keep: int | None = None,
) -> None:
    """path 为 data_dir 或 data_dir/alerts.jsonl（仅用于解析目录）。"""
    data_dir = _data_dir_from_alerts_path(path)
    keep = int(max_keep if max_keep is not None else _FALLBACK_ALERT_KEYS["max_alert_lines"])
    alerts_insert_record(data_dir, record, max_keep=keep)


def clear_alerts_jsonl(path: Path) -> None:
    data_dir = _data_dir_from_alerts_path(path)
    alerts_clear(data_dir)
