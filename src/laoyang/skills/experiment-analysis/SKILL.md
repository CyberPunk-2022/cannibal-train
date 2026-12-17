---
name: experiment-analysis
description: 核查可比性，回答实验表现、排名和波动问题。
---

1. 先明确问题的时间范围、任务集合、指标和数据集。查看快照的 registered、same_class_order 和 evaluated。list_experiments 用 next_offset 翻页，未翻完不能声称覆盖全部。对“最近一批”按同一轮计划和时间选 ID，写出筛选依据。
2. 调 compare_experiments，指定任务 ID 可限定本批。按 protocol 逐项核对类别顺序、train 与目标 split 哈希、指标版本、GT 分布、AP 最低分及 P/R 工作点。相同 GT 只能辅助核对。历史缺失字段保持未知。不要把新评估与旧缓存、不同阈值的 P/R 混合排名。
3. 调 inspect_run 看每组代表任务。核对模型开关、预训练、损失权重、训练预算、增强、种子和续训。模板还原不代表实跑参数。配置相同也未必是独立重复。用户关心模型结构时再读 model-research。
4. 先给出可比范围，再列组别、n、均值、样本标准差、区间、任务 ID。单次结果没有标准差。组间差值写清绝对值或百分点。区分“这批观测更高”和“该改动有因果收益”。不确定时提出最低成本的验证动作。
