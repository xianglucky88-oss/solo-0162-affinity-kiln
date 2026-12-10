# Product specification

An implicit-feedback factor learning library. Weighted observations distinguish preference from confidence; alternating ridge solves, cold-user fold-in, score masking and version-bound retrieval provide an end-to-end recommendation model.

## Operation

- Positive implicit interactions receive confidence greater than one; unobserved pairs have zero preference and unit confidence.
- Both orientations share an identity catalog and coalesce repeated events before transforming confidence.
- Alternating solves use complete opposite-factor Gram terms with sparse observed corrections.
- Published models retain the full item and user generation and support cold-user fold-in and masked top-k ranking.
- Evaluation separates holdout records from training and reports rank and exposure metrics.

## Responsibility map

- `affinitykiln/schema.py` — Interaction records and strictly typed catalog keys.
- `affinitykiln/catalog.py` — Stable ordinal assignment for users and items including cold entities.
- `affinitykiln/observations.py` — Coalesce repeated interaction strengths before weighting.
- `affinitykiln/sparse.py` — Store both physical row access and transposed interaction access.
- `affinitykiln/confidence.py` — Map raw behavior totals to positive confidence with a unit missing baseline.
- `affinitykiln/factors.py` — Immutable factor generations and dimensional validation.
- `affinitykiln/initialize.py` — Seed factors reproducibly with centered small random values.
- `affinitykiln/numeric/inner.py` — Stable dot products and residual norms for factor vectors.
- `affinitykiln/numeric/gram.py` — Form the shared Gram matrix across the complete opposite factor table.
- `affinitykiln/numeric/equation.py` — Apply observed confidence corrections to all-item ridge normal equations.
- `affinitykiln/numeric/ldlt.py` — Symmetric LDL factorization with positive pivot checks.
- `affinitykiln/numeric/solve.py` — Solve a symmetric normal equation and calculate its residual.
- `affinitykiln/training/half.py` — Update one side using an immutable opposite generation.
- `affinitykiln/training/objective.py` — Compute the exact implicit objective without materializing unobserved pairs.
- `affinitykiln/training/round.py` — Bind user and item half-updates into a single completed model version.
- `affinitykiln/training/session.py` — Train until a relative objective plateau while retaining accepted generations.
- `affinitykiln/serving/model.py` — Tie the learned factor generation to its training identities and policy.
- `affinitykiln/serving/fold_in.py` — Fit an unseen user against the frozen item generation.
- `affinitykiln/serving/scoring.py` — Score a specific identity or external factor against indexed items.
- `affinitykiln/serving/ranking.py` — Find the highest scoring eligible products with deterministic tie handling.
- `affinitykiln/serving/batch.py` — Dispatch recommendations by query ID while preserving each exclusion mask.
- `affinitykiln/serving/wire.py` — Round-trip the versioned factor model through portable JSON.
- `affinitykiln/evaluation/holdout.py` — Split one known item per eligible user without changing catalog identities.
- `affinitykiln/evaluation/metrics.py` — Compute recall and discounted rank for held-out single-item judgments.
- `affinitykiln/evaluation/reference.py` — Explicit dense objective for bounded numerical comparison.
- `affinitykiln/evaluation/coverage.py` — Count catalog exposure and mean recommendation overlap across users.
- `affinitykiln/evaluation/explain.py` — Expose weighted positive and baseline normal-equation contributions for a user.
- `affinitykiln/example_data.py` — Build a tiny interaction history including cold users and repeated positives.
- `affinitykiln/workflows.py` — Run training, retrieval, evaluation, fold-in and round-trip examples.
- `affinitykiln/__init__.py` — Public implicit-feedback training and model interfaces.
- `affinitykiln/__main__.py` — Print reproducible library examples.
- `affinitykiln/sites.py` — Site-resident raw behavior shards; round-barriered collection of per-pair cumulative strengths (with exact-sum partials), global table merge, round-by-round equivalence to centralized training (≤1e-8), and same-round model/loss publication.
- `affinitykiln/federated.py` — Alternative vocabulary/aliases for the site-partitioned joint trainer.
- `affinitykiln/__main__.py` — Print reproducible library examples.

## Runtime

Python 3.11.2, no external dependencies. The example module executes the library and emits observable workflow results.

## 工作流结果

- `sparse_objective`：稀疏算法和全矩阵目标一致。只累计已观测项会低估目标。
- `iterative_normal_equations`：迭代预算内更新两侧并汇报残差。超出预算保留可见的未收敛状态。
- `normal_equation_residual`：完成交替两侧的闭式更新。分解遇到非正主元时失败。
- `training_trajectory`：目标沿更新代际逐步下降。目标异常上升时拒绝该次更新。
- `cold_empty_user`：空交互身份得到零向量。忽略未观测基数会改变正规方程。
- `new_user_fold_in`：新用户与现有物品向量一起使用。未知物品或非正强度被拒绝。
- `masked_batch`：每个请求独立应用排除和候选约束。未知身份不能评分。
- `version_binding`：恢复代际和候选语义。因子形状与目录不一致时拒绝。
- `holdout_rank_metrics`：时间留出结果按未来行为计算。留出记录提前参与训练时结果失真。
- `catalog_coverage`：输出服务覆盖和目录覆盖。候选过滤后覆盖率下降。
- `contribution_diagnostics`：输出观测项置信度和目标贡献。解释若使用另一版因子会和得分冲突。
- `site_joint_training`：同一组行为按站拆分、同一用户物品的多笔行为跨站拆分、加入空分站时，每轮用户因子、物品因子和整批损失与集中训练参考绝对误差不超过 1e-8；原始行为明细留站，跨站累计强度合并后再套用原置信度与目录内未观测项口径；必需分站本轮贡献未到齐或轮次/代际错位时不发布混轮或残缺模型；发布模型与损失属于同一轮，既有批量推荐入口可用该轮模型复核分数和同分排序。

公开工作流使用离线样例。测试套件延期。
