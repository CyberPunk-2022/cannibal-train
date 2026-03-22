# 告警注册表

## 结论

**以 `list[AlertDefinition]` 为权威来源（单一登记处）**，在模块加载时用其构建 **`dict[int, AlertDefinition]`（按数字告警码）**，必要时再构建 **`dict[str, AlertDefinition]`（按 slug）**。

- 遍历执行（轮询 runner、文档生成、单测枚举）→ 直接 **for defn in ALERT_DEFS**。
- 从 `alerts.jsonl` / API 反查元数据 → **BY_ID[code]** O(1)。
- 从字符串 slug 兼容旧数据 → **BY_SLUG[slug]** O(1)。

避免维护 **两份** 独立结构导致漏登记、顺序不一致。

## 对比

| 结构 | 优点 | 缺点 |
|------|------|------|
| **仅 list** | 顺序即优先级/阅读顺序；新增告警只 append | 按 `id`/`slug` 查找需线性扫描 |
| **仅 dict[int, …]** | 按数字码 O(1) | 若需稳定遍历顺序，依赖 Py3.7+ 插入序；全表扫要写 `.values()` |
| **仅 dict[str, slug]** | 兼容旧字符串码 | 数字码需再建一层映射 |
| **list + 派生 dict**（推荐） | 单一真相 + 两种访问模式 | 启动时多一次构建（可 `_ensure_index()` 惰性建） |

## 实现要点

1. 注册时校验 **`id` 唯一、`slug` 唯一**，重复则 `ValueError`（启动失败优于静默覆盖）。
2. 若存在 **装饰器注册**，最终仍收敛到 **一个 list**，再 `build_indices()`。
3. 配置 YAML **不必**与注册表同构；配置仍是 `alert_config.yaml` 的 key-value，通过 **slug 或 id** 与 `AlertDefinition` 关联即可。

## 实现位置（仓库）

- [`src/dashboard/core/alert_registry.py`](../../src/dashboard/core/alert_registry.py)：`AlertCode`、`AlertDefinition`、`register_alert`、`emit_alert`、`append_alert_jsonl`、`load_alert_config`、`enrich_record_for_api`
- [`src/dashboard/core/alert_definitions.py`](../../src/dashboard/core/alert_definitions.py)：`register_builtin_alerts()`
- [`src/dashboard/core/alert_monitor.py`](../../src/dashboard/core/alert_monitor.py)：`poll_trn_gpu_idle_alerts`、`post_fire_trn_gpu_idle`、`AlertMonitor`
