# 在 ϵ-Nash 条件下的预测性维护完整方法论

## 1. 方法定位

这套方法论分成两层：

1. 理论上的完整 ϵ-Nash 审计方法。
2. 与你当前代码和导出数据严格一致的可复现实装版本。

需要明确的是：

- 当前 GSL-DQN 框架是一个 **governed cooperative maintenance executor**。
- 它当前 **不是** 一个 exact Nash equilibrium solver。
- 因此论文中必须使用 `empirical epsilon-Nash stability`、`approximate Nash-stability audit`、`unilateral deviation audit` 这类保守表述。
- 只有在显式实现 Nash-Q、minimax-Q、完整 best-response 求解或其他均衡求解器时，才可以声称“求解了 Nash equilibrium”。

---

## 2. 理论上的完整 ϵ-Nash 方法

### 2.1 将预测性维护问题表述为受约束 Markov game

记系统包含 `N` 个局部决策单元，玩家集合为：

- Case 1: 工厂 / 关键装置 / 维护单元。
- Case 2: 飞机 / 飞机组。

在时间步 `t`，系统状态记为 `s_t`，由以下部分组成：

- 健康指标 `HI_t`
- 劣化趋势与剩余退化信息
- 运行工况与任务上下文
- 备件库存与补给状态
- 维修班组 / 设施 / 机位等共享资源占用
- 预算或成本使用状态
- 治理向量 `g_t`

玩家 `i` 的动作集合记为 `A_i(s_t)`，但真正允许执行的动作必须经过同一个 feasibility shield，因此有效动作集合为：

```text
Ã_i(s_t) = { a_i in A_i(s_t) : shield(s_t, a_i) = valid }
```

联合动作为：

```text
a_t = (a_1,t, a_2,t, ..., a_N,t)
```

转移由环境动力学、维护行为、退化演化和共享资源约束共同决定。

### 2.2 治理条件下的个体 ledger utility

对每个玩家 `i`，定义治理条件下的局部效用：

```text
U_i =
  operating_value_i
  - preventive_maintenance_cost_i
  - corrective_maintenance_cost_i
  - failure_cost_i
  - downtime_or_delay_cost_i
  - stockout_cost_i
  - resource_conflict_penalty_i
  - HI_risk_penalty_i
```

治理向量 `g` 的作用不是改变历史轨迹，而是重加权 ledger 中的收益与惩罚项，例如：

```text
U_i^g = w_profit^g * value_i
      - w_maint^g * pm_cost_i
      - w_fail^g * fail_cost_i
      - w_hi^g * hi_risk_penalty_i
      - other_fixed_costs_i
```

### 2.3 完整的 ϵ-Nash 条件

对固定治理条件 `g`，若联合策略 `π*` 满足：

```text
U_i(a_i*, a_-i*; g) >= U_i(a_i, a_-i*; g) - ϵ
for all i, for all a_i in Ã_i(s_t)
```

则称该联合策略在该治理条件下是 `ϵ-Nash stable`。

等价地，可以定义完整的 Nash gap：

```text
ϵ_Nash(g) =
max_i max_{a_i in Ã_i(s_t)}
[
  U_i(a_i, a_-i*; g) - U_i(a_i*, a_-i*; g)
]_+
```

其中 `[x]_+ = max(x, 0)`。

若 `ϵ_Nash(g)` 足够小，则说明在固定其他玩家不变时，任何单个玩家都无法通过单边偏离显著改善自身效用。

### 2.4 理论上的完整审计流程

完整方法应当按下面步骤执行：

1. 训练 governed cooperative policy `π*`。
2. 固定 `π*`，执行评估 rollout，导出每一步的：
   - 状态
   - HI
   - valid-action mask
   - 当前联合动作
   - 个体 utility
   - 全局 reward
   - 资源占用
   - mask reason
3. 对每个玩家 `i` 和每个时间步 `t`：
   - 固定其他玩家动作 `a_-i*`
   - 枚举或近似搜索 `Ã_i(s_t)` 中的可行动作
   - 计算所有单边偏离的 utility gain
4. 若一步偏离不足以代表完整激励，可进一步训练 constrained best-response policy：
   - 冻结其他玩家
   - 仅训练玩家 `i`
   - 使用同一个 shield 和同一个 governance-conditioned ledger
5. 计算：
   - one-step deviation gain
   - rollout best-response gain
   - empirical ϵ-Nash gap
   - mean Nash gap
   - max Nash gap
   - Nash stability rate
6. 在多种治理条件下重复：
   - baseline
   - availability-first
   - cost-saving
   - safety-first
   - disruption mode
7. 若需要跨算法比较，则必须在所有算法上导出同粒度的 step-level local-utility evidence。

---

## 3. 与你当前代码严格一致的可复现实装版本

### 3.1 为什么当前实现必须使用 local proxy

你当前可复现的导出结果并没有同时提供：

- 所有 baseline 的逐步个体效用导出
- 每个时间步每个 agent 的完整 valid-action mask
- 每个可行动作的完整反事实 rollout
- 已训练好的 constrained best-response solver

因此，当前最严格且不作弊的做法是：

- 不声称 exact equilibrium
- 不虚构不存在的动作空间审计结果
- 只在现有导出数据真正支持的范围内，构造 **local one-step unilateral deviation proxy**

### 3.2 当前实现的偏离候选集合

当前代码使用的偏离候选集合不是“所有可行动作”，而是：

```text
D_i(s_t) = { current action, matched no-maintenance action }
```

也就是说，当前可复现审计只回答下面这个问题：

```text
在其他 agent 固定不变时，
如果 agent i 在当前步把动作改成“defer / no maintenance”，
它的局部 ledger utility 会不会变得更好？
```

所以当前实现得到的是：

```text
local empirical epsilon-Nash proxy
```

而不是完整的：

```text
full-action-space Nash equilibrium audit
```

### 3.3 当前代码中的状态、玩家与作用域

#### Case 1

当前 Case 1 的历史导出并不是一个完整的“每个 plant 同时动作向量”表，而是通过动作标签识别当前作用的维护单元。因此当前代码将玩家映射为：

- `compressor`
- `separator`
- `stripper`
- `system_hold`

这意味着：

- 理论上 Case 1 可以写成多 plant / 多单元 Markov game。
- 但在当前复现实装里，审计作用域更准确地说是：
  `active maintenance-unit decision audit`

#### Case 2

Case 2 的导出是 aircraft-level，因此当前代码把玩家直接定义为：

- `Aircraft_2`
- `Aircraft_3`
- `Aircraft_4`

并且将当前 rollout 与 no-maintenance baseline 按 `(step, aircraft_id)` 精确配对。

### 3.4 当前代码中的效用重构

#### Case 1

当前代码从导出的 ledger 列中重构局部效用：

```text
current_gross_profit  = dqn_gross_profit
current_pm_cost       = dqn_pm_cost
current_fail_cost     = dqn_fail_cost
current_proxy_utility = dqn_net_reward_proxy
```

偏离候选使用 no-maintenance 导出：

```text
candidate_gross_profit  = none_gross_profit
candidate_pm_cost       = none_pm_cost
candidate_fail_cost     = none_fail_cost
candidate_proxy_utility = none_net_reward_proxy
```

然后将 proxy reward 中没有显式拆出的风险部分，作为 residual HI-risk penalty 反推：

```text
residual_penalty =
max(0, gross_profit - pm_cost - fail_cost - proxy_utility)
```

治理重加权后的效用写成：

```text
U_i^g =
  w_profit^g * gross_profit
  - w_maint^g * pm_cost
  - w_fail^g * fail_cost
  - w_hi^g * residual_penalty
```

#### Case 2

Case 2 除了 gross profit、PM cost、failure cost 外，还有 logistics cost：

```text
U_i^g =
  w_profit^g * gross_profit
  - logistics_cost
  - w_maint^g * pm_cost
  - w_fail^g * fail_cost
  - w_hi^g * residual_penalty
```

其中：

```text
residual_penalty =
max(0, gross_profit - pm_cost - fail_cost - logistics_cost - proxy_utility)
```

### 3.5 当前实现的经验 ϵ-Nash gap

对每个 `(agent, step, governance_profile)`，当前实现计算：

```text
current_utility   = U_i^g(current action, fixed others)
candidate_utility = U_i^g(no maintenance, fixed others)
```

然后定义：

```text
nash_gap_i,t^g =
max(0, candidate_utility - current_utility)
```

并令：

```text
best_response_utility = max(current_utility, candidate_utility)
best_response_action  = argmax{current, candidate}
```

于是当前代码中的 profile-level empirical epsilon-Nash gap 为：

```text
epsilon_Nash^g =
max_{i,t} nash_gap_i,t^g
```

需要强调：

- 这不是对 `Ã_i(s_t)` 全动作空间取最大。
- 这是对当前观测到的 `{current, no-maintenance}` 候选集合取最大。
- 因此它是完整 Nash gap 的 **保守下界** 或 **局部代理值**。

### 3.6 当前实现的稳定性指标

当前代码导出的核心指标包括：

- `current_utility`
- `best_response_utility`
- `candidate_deviation_utility`
- `nash_gap`
- `relative_nash_gap`
- `current_action`
- `best_response_action`
- `hi_value`
- `failure_risk_change`
- `resource_conflict_change`
- `deviation_ledger_shift`

其中：

```text
relative_nash_gap = nash_gap / max(|current_utility|, 1e-6)
```

稳定率定义为：

```text
nash_stability_rate =
mean( nash_gap <= tolerance )
```

当前代码对每个治理 profile 使用的容忍阈值是：

```text
tolerance = 0.05 * median(|current_gross_profit|)
```

这不是理论上唯一合法的阈值，而是当前实现中一个可复现、尺度稳定、便于跨 profile 比较的经验阈值。

### 3.7 当前实现如何处理 failure risk 与 resource discipline

当前代码没有把所有风险与资源冲突完全货币化到单独列中，而是做了两层处理：

1. 在效用中，通过 residual HI-risk penalty 体现一部分安全风险。
2. 在审计指标中，单独监控偏离后风险与资源纪律的变化。

其中 failure-risk 变化定义为：

```text
failure_risk_change =
(1 - HI_candidate) - (1 - HI_current)
```

若该值为正，说明偏离提高了失败风险。

资源负载变化通过同一步其他 agent 固定、仅替换当前 agent 的 maintenance flag 来估算：

```text
resource_conflict_change =
candidate_resource_load - current_resource_load
```

由于当前偏离动作是 `no maintenance`，它通常只会减少资源占用，因此：

- `deviation_resource_violation_count` 当前实现中为 `0`
- 这不表示系统绝对不存在资源竞争
- 只表示当前这个“defer / no maintenance”反事实不会新增资源违例

### 3.8 当前代码中的治理 profile

当前实现使用 5 个治理 profile：

- `baseline`
- `availability-first`
- `cost-saving`
- `safety-first`
- `disruption-mode`

其来源为：

- 历史 notebook 已导出的 phase 权重
- `table_governance_sensitivity.csv`
- 若缺少某些 balanced / conservative 行，则使用保守构造值作为 fallback

这些治理 profile 只改变 ledger reweighting，不改变原始 rollout 轨迹。

---

## 4. 当前可复现方法的完整算法流程

下面给出与你当前代码一致的完整流程：

### Step 1. 保持原始 GSL-DQN 训练结果不变

先保留原始论文主结果：

- 累积回报
- failure cost
- PM cost
- HI trajectory
- governance sensitivity

Nash-stability audit 只作为附加审计层，不回写训练过程。

### Step 2. 读取历史 rollout 导出

从 `predictive_loop_core.py` 提供的导出函数中读取：

- `case1_rollout`
- `case2_rollout`
- `case2_no_maint`
- governance sensitivity 表

### Step 3. 构造 base audit table

#### Case 1

从当前 policy 与 no-maint baseline 中抽取：

- 当前动作
- 候选 no-maint 偏离动作
- 当前与候选的 gross profit / PM cost / failure cost / proxy utility / HI

#### Case 2

将当前 rollout 与 no-maint baseline 按 `(step, aircraft_id)` 合并，构成逐步反事实配对表。

### Step 4. 在每个治理 profile 下重构 utility

对每一行都分别计算：

- `current_residual_penalty`
- `candidate_residual_penalty`
- `current_utility`
- `candidate_utility`

### Step 5. 计算局部单边偏离增益

对每个 `(agent, step, profile)` 计算：

```text
nash_gap = max(0, candidate_utility - current_utility)
```

若 `nash_gap > 0`，说明该 agent 在该步存在一个有利可图的“延后维护 / 不维护”激励。

### Step 6. 聚合得到治理层面的 ϵ-Nash 指标

对每个治理 profile 聚合：

- `mean_nash_gap`
- `max_nash_gap`
- `epsilon_nash`
- `nash_stability_rate`
- `profitable_deviation_rate`
- `positive_failure_risk_rate`
- `most_unstable_agent`
- `most_unstable_step`

### Step 7. 生成审计图与报告

当前代码输出：

- 柱线组合主图
- governance comparison matrix 热图
- unilateral deviation hotspot map
- markdown 报告
- LaTeX subsection

---

## 5. 如何在论文中表述“ϵ-Nash 条件”

推荐使用下面这类表述：

```text
The learned governed maintenance policy is further evaluated through an empirical epsilon-Nash stability audit.
Under a fixed governance-conditioned ledger and the same feasibility shield, we freeze the actions of all non-deviating agents and estimate whether a local decision unit can improve its own utility through a unilateral deviation.
```

如果你要强调当前实现是保守审计，应继续补一句：

```text
Because the present reproducibility package only exports a matched no-maintenance counterfactual rather than the full feasible action set, the reported epsilon-Nash gap should be interpreted as a local one-step deviation proxy rather than an exact equilibrium computation.
```

中文可写成：

```text
本文进一步在相同治理账本与可行性屏蔽约束下，对所学习到的联合维护策略进行经验 ϵ-Nash 稳定性审计。
具体而言，在固定其他决策单元动作不变的条件下，我们估计单个局部单元是否能够通过单边偏离改善其自身效用。
由于当前可复现实验仅导出了与当前动作配对的 no-maintenance 反事实，而非完整可行动作集合，因此本文报告的是局部一步偏离意义下的经验 ϵ-Nash 代理值，而不是精确均衡求解结果。
```

---

## 6. 什么时候可以升级为“更强的 ϵ-Nash 方法”

如果后续你要把当前 local proxy 升级成更强版本，需要补齐下面任一项：

1. 导出每个 agent 在每一步的完整 valid-action mask。
2. 对每个 agent 枚举所有 shield-feasible 动作并计算 one-step counterfactual utility。
3. 增加 `constrained_best_response_training.py`：
   - 冻结其他 agent
   - 训练单个 agent 的 constrained DQN best response
   - 比较 rollout-level gain
4. 为 DQN / QMIX / IQL / VDN / MAPPO 等 baseline 导出相同粒度的局部 utility 轨迹。

做到这些之后，才能更严格地报告：

- full-action-space one-step epsilon-Nash gap
- rollout best-response epsilon-Nash gap
- cross-algorithm Nash-stability ranking

---

## 7. 你当前代码对应的最终科学结论边界

基于你当前的数据与实现，最严格、最稳妥的结论边界是：

- 你已经完成了 **empirical epsilon-Nash stability audit**
- 但尚未完成 **exact Nash equilibrium solving**
- 你当前报告的是 **local one-step unilateral deviation proxy**
- 偏离动作当前限定为 **matched no-maintenance counterfactual**
- 该结果可以作为“战略稳定性”证据
- 不能把它写成“本方法已求得 Nash equilibrium”

如果在论文里要一句话概括，可以直接用：

```text
The proposed governed maintenance policy is not claimed to solve an exact Nash equilibrium; instead, it is audited through an empirical epsilon-Nash stability analysis based on shield-consistent unilateral no-maintenance deviations under governance-conditioned ledger utilities.
```
