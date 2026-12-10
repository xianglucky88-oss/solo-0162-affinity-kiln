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
- `gaussian fold-in delivery`：高斯折入后验、可复现抽样因子、分片入榜频率

## 库入口

`Catalog`, `Interaction`, `Sparse.build`, `Confidence`, `initialize`, `fit`, `Model`, `fold_in`, `rank`, `batch`, `fold_in_posterior`, `sample_factor`, `sample_factors`, `Shard`, `deliver`, `entry_frequency`.

命令末尾可加单个工作流名称。构建使用 `python3 -m compileall -q affinitykiln`。自动测试留待后续，公开工作流可离线运行。
