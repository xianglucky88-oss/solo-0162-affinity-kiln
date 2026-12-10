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
- `site joint training`：原始行为明细留站，按站汇聚累计强度联合训练；按站拆分、同一用户物品行为跨站拆分、加入空分站时逐轮因子与损失和集中训练一致（≤1e-8），缺站本轮贡献未到齐不发布同轮模型

## 分站联合训练

同一用户在多个站点对同一物品留下的多笔行为，原始明细保留在各站 `Site` 内；站点只上报按用户-物品对累计的强度（含精确求和部分），协调器按轮收齐全部必需分站贡献后合并出完整行为表，再复用既有 `round.update` 的置信度、目录内未观测项口径、初始因子、正则与轮数。

```python
from affinitykiln import Catalog, Interaction, Confidence, initialize, Site, joint_fit, Request

catalog = Catalog(('ada', 'bela'), ('amber', 'basalt', 'cobalt'))
conf = Confidence(alpha=2.0)
initial = initialize(catalog, rank=3, seed=19)
sites = (
    Site('north', (Interaction('ada', 'amber', 3), Interaction('ada', 'amber', 2))),
    Site('south', (Interaction('ada', 'amber', 1), Interaction('bela', 'basalt', 4))),
    Site('ghost', ()),                       # 空分站也必须交付本轮空贡献
)
result = joint_fit(catalog, sites, confidence=conf, ridge=0.2,
                   rounds=20, initial=initial)
pub = result.publication                    # 模型与 loss 绑定同一轮
print(pub.round_number, pub.generation, pub.loss)
pub.batch([Request('q', 'ada', 3)])         # 既有批量推荐入口复核分数与同分排序
# 也可直接拿到该轮 Model：train_joint_model(catalog, sites, ...)
```

推送式轮屏障协议（`SiteCoordinator.begin_round/submit/complete_round/publish`）在必需站点贡献未到齐时抛出 `MissingContributionError` 且不发布；跨轮/跨代际提交抛出 `MixedRoundError`。发布物可用 `Publication.write/read` 做 JSON 往返，或用命令行核验站点目录：

```sh
python3 -B -m affinitykiln site-joint --catalog examples/catalog.json \
  --sites-dir examples/sites --rounds 20 --out publication.json
```

自检脚本（可直接运行，也兼容 pytest）：`python3 -B tests/test_site_joint_selfcheck.py`。

## 库入口

`Catalog`, `Interaction`, `Sparse.build`, `Confidence`, `initialize`, `fit`, `Model`, `fold_in`, `rank`, `batch`；分站联合训练另有 `Site`, `SiteCoordinator`, `joint_fit`（别名 `fit_sites`/`train_sites`/`SiteTrainer`，见 `affinitykiln.sites` 与 `affinitykiln.federated`）。

命令末尾可加单个工作流名称。构建使用 `python3 -m compileall -q affinitykiln`。自动测试留待后续，公开工作流可离线运行。
