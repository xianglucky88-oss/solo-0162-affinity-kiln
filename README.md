# solo-0162-affinity-kiln

An implicit-feedback factor learning library. Weighted observations distinguish preference from confidence; alternating ridge solves, cold-user fold-in, score masking and version-bound retrieval provide an end-to-end recommendation model.

使用 Python 3.11.2 与标准库。 在仓库根目录可直接导入 `affinitykiln`。

```sh
python3 -B -m affinitykiln
```

## 可运行工作流

- `sparse objective`：稀疏算法和全矩阵目标一致
- `iterative normal equations`：迭代预算内更新两侧并汇报残差
- `normal equation residual`：完成交替两侧的闭式更新
- `training trajectory`：目标沿更新代际逐步下降
- `cold empty user`：空交互身份得到零向量
- `new user fold-in`：新用户与现有物品向量一起使用
- `masked batch`：每个请求独立应用排除和候选约束
- `version binding`：恢复代际和候选语义
- `holdout rank metrics`：时间留出结果按未来行为计算
- `catalog coverage`：输出服务覆盖和目录覆盖
- `contribution diagnostics`：输出观测项置信度和目标贡献

## 库入口

`Catalog`, `Interaction`, `Sparse.build`, `Confidence`, `initialize`, `fit`, `Model`, `fold_in`, `rank`, `batch`.

命令末尾可加单个工作流名称。构建使用 `python3 -m compileall -q affinitykiln`。自动测试留待后续，公开工作流可离线运行。

## 展示点击/结束校准

新增 `affinitykiln.displaycal`（兼容入口 `affinitykiln.calibration`、`affinitykiln.display_calibration`，以及 `affinitykiln.evaluation.calibration`）。它只消费目录端冻结分数，在调用方给定的有限 `(temperature, stop_weight)` 组合中，按展示等权平均训练负对数似然选择参数；完全并列时保留组合列表中的最早项。

模型在未结束状态使用：

```text
P(item i | state) ∝ exp(score_i / temperature)
P(active_end | state) = stop_weight / (Σ_j exp(score_j / temperature) + stop_weight)
```

已点击商品退出；活动组达到限额后，该组内未点击商品退出；跨组商品同时计入所有所属组限额。页面点击上限达到后立即终止，不提供主动结束项。若仍有操作机会但无合格商品，主动结束概率为 1。缺少点击顺序时，训练评分用子集 DP 汇总最终点击集合的所有合法顺序，不枚举排列。

```python
from affinitykiln.displaycal import (
    fit_calibration, display_log_probability, next_step_probabilities,
    parse_catalog, parse_candidate, parse_display, parse_rules,
)

train_catalog = parse_catalog({
    "version": "catalog-train-v1",
    "declared_shards": ["shard-0", "shard-1"],
    "shards": {
        "shard-0": {"scores": {"item-a": 1.2, "item-b": -0.4}},
        "shard-1": {"scores": {"item-c": 0.7},
                    "item_groups": {"item-a": ["activity-g1"]}},
    },
}, role="training")
rules = parse_rules({"page_cap": 5, "group_limits": {"activity-g1": 1}})
training = [
    {"display_id": "d1", "catalog_version": "catalog-train-v1",
     "visible_items": ["item-a", "item-b", "item-c"],
     "clicked_items": ["item-a", "item-b"], "end_reason": "active_stop"},
]
fit = fit_calibration(training, [(0.5, 1.0), (1.0, 1.0), (2.0, 2.0)],
                      train_catalog, rules)
holdout_catalog = parse_catalog({"version": "catalog-holdout-v1", "scores": {...}},
                                role="holdout")
holdout = fit.score_holdout([...], holdout_catalog, rules)
query_catalog = parse_catalog({"version": "catalog-online-v1", "scores": {...}},
                              role="online")
report = fit.next_step({"query_id": "q1", "visible_items": [...],
                       "clicked_items": ["item-a"]}, query_catalog, rules)
```

也可运行完整 JSON 任务：

```sh
python3 -B -m affinitykiln.displaycal --input task.json --output result.json
```

任务文档包含 `candidates`、`rules`、`training`、`holdout`、`online` 三个相互独立的目录声明。目录版本或声明分片不齐、已选项不在目录、点击数或组限额超限都会在错误中给出展示身份；声明主动结束但点击数已达页面上限时，该展示的对数概率为 `-inf`、事件质量为 0。训练批没有任何有限候选似然时抛出 `UnestimableCalibrationError`（CLI/任务安全模式返回 `status: "unestimable"`）。

校验脚本：

```sh
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
```
