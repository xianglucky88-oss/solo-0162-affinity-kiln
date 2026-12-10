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
- `federated joint ranking`：同版各站模型留本地，经重叠物品校准可逆坐标变换后联合出榜，含不可参与站点的原因报告

## 联邦合榜子系统

`affinitykiln/federated` 在不导出任何站点因子表的前提下联合同版目录：

- 站点用重叠物品拟合可逆变换 `v_b = Q v_a`（允许不等比例缩放），用户侧按 `u_b = Q^{-T} u_a` 映射以保持打分不变；重叠向量张不满因子空间时该站以 `insufficient_overlap` 排除。
- 允许经中间站多跳寻路；同一目标存在多条可核对路径且变换/分数不一致时，以 `inconsistent_path` 或 `inconsistent_score` 排除并保留其余站点。
- 各站对映射后的用户向量在本地分片打分，回收后按既有屏蔽、`(-score, key)` 同分顺序和商品身份合并，同一商品最多出现一次。

测试：`python3 -I tests/test_federated_ranking.py`。

## 库入口

`Catalog`, `Interaction`, `Sparse.build`, `Confidence`, `initialize`, `fit`, `Model`, `fold_in`, `rank`, `batch`.

命令末尾可加单个工作流名称。构建使用 `python3 -m compileall -q affinitykiln`。自动测试留待后续，公开工作流可离线运行。
