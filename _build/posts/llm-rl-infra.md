---
title: "大规模 RL 训练的 Infra：从 MiniMax Forge V2 / M4 看大模型公司怎么做"
title_en: "Infrastructure for Large-Scale RL: MiniMax Forge V2 / M4 and How Big-Model Labs Build It"
summary: "调研大模型公司的大规模 RL 基础设施：MiniMax Forge V1/V2、M1/M2/M4（CISPO、MOPD、预测式 Rollout 调度、Semi-Async、Fast MegaEngine、Tree-MSA、Rollout-Driven EPLB、bit-wise 训推一致、Checkpoint Service），DeepSeek V3.2/V4 + DSec，Qwen3.5 异步 RL 框架，Kimi K2.5 统一 Agentic RL 环境，Seed1.5/DAPO/VAPO，以及 veRL/HybridFlow、AReaL、PipelineRL 等开源 infra；最后给出「如何做大规模并行 RL」的实施蓝图与关键点清单。"
summary_en: "How large-model labs build large-scale RL infrastructure: MiniMax Forge V1/V2 and M4 (CISPO, MOPD, predictive rollout scheduling, semi-async, Fast MegaEngine, Tree-MSA, rollout-driven EPLB, bit-wise train-infer alignment, Checkpoint Service), DeepSeek V3.2/V4 + DSec, Qwen3.5 async RL framework, Kimi K2.5 unified agentic RL environment, Seed1.5/DAPO/VAPO, and open-source infra veRL, AReaL, PipelineRL."
tags: ["RL", "Infra", "Agent", "并行训练", "MiniMax", "DeepSeek", "Qwen", "Kimi", "Seed"]
tags_en: ["RL", "Infra", "Agent", "Distributed Training", "MiniMax", "DeepSeek", "Qwen", "Kimi", "Seed"]
toc: "true"
---

> **四问读法（2026-12-28 起）**：本文每个系统/方法/参考都先回答——**① 解决什么问题 → ② 问题的价值 → ③ 为什么能解决 → ④ 怎么解决**；全部条目见文末 **§13 四问总表**。覆盖 2025-04 → 2026-12 的公开材料（以 MiniMax 的 Forge V1/V2、M4 RL/MOPD 博客为主，配 DeepSeek、Qwen、Kimi、ByteDance Seed 的论文/技术报告与 NVIDIA MLPerf 实测记录）。所有数字为作者/厂商自报或官方博客复述，**规模、模型、评测协议不同，不要横向直接比大小**。

## 0. TL;DR：十二句话

1. **瓶颈在 rollout，不在梯度**。大规模 RL 里 GPU 时间主要花在「生成轨迹」：NVIDIA 的 Qwen3.5-397B GRPO 记录里，64 GPU 配置下一条 rollout 约 140 s，其中 decode 占一半以上，工具调用只占 ~5%。训练步在等最慢的轨迹。
2. **训练步长决定 rollout 的延迟预算**。不是「推理越快越好」，而是「让 trainer 不等」：NVIDIA 用 trainer step time 反推每条 rollout 的 latency budget，并把 staleness 限制在 **最多 4 个训练步**（最多 5×512 条在途），据此选 prefill/decode 布局。
3. **大模型公司的共同结构 = 训推解耦（或共卡混合）+ 异步 + 有界 off-policy + 预测式调度 + 权重高速同步 + 容错**。不同公司只是在「共卡 vs 分离」「同步 vs 异步」这条轴上选不同的折中点。
4. **MiniMax 的 Forge V1（M2.5 时代，2026-02）**：把 Agent 与训练解耦成「Agent Side / Middleware（Gateway + Data Pool）/ Training & Inference Side」；**Windowed FIFO**（只看队列前 W=0.3N，窗口内乱序取、窗口边界严格阻塞）平衡吞吐与分布一致性；**Prefix-Tree Merging** 报告 **40× 训练加速**；混合 PD + 全局 L3 KV Cache；CISPO 算法；接入 **10 万+** 真实 Agent 脚手架、最长 200k 上下文、日处理数百万样本。
5. **MiniMax 的 Forge V2（M4，2026-12）**：**3T 参数、1M 上下文、万卡集群**、每天几十组 Domain-Expert RL / MOPD 实验；**Predictive Rollout Scheduling**（每 5 s 用 AFlow 的 session 表预测剩余工具耗时/输出长度 → 预测式 P/D 配比）比固定配比 +51%、比滞后式 +13%；**Semi-Async** 只留少量节点跑 **Fast MegaEngine** 处理长尾（长尾推理耗时 −60%，rollout 端到端 1.2–1.3×）；**Checkpoint Service** + 专家热切换把 3T 权重切换压到 **10 s 以下**。
6. **M4 的算法配方只用几行**：单领域 Expert RL 用 **CISPO**（对重要性权重单侧裁剪并 stop-gradient，只拿它缩放策略梯度，按组内总 token 数归一化）；MOPD 把 advantage 换成「冻结专家 vs 学生」的 clipped logprob gap；**不做 reward、97%+ token 转成有效梯度**；**Staged Horizon Expansion** 先 32K 再扩长，用 <40% 算力追平或超过全长的专家。
7. **低精度 RL 的坑在「小更新被量化格点吞掉」**：M4 的 FP4（E2M1，含 0 只有 8 个非负档位）下，小学习率的单步更新小于半格 → 用高精度 SFT master weights 起训 + **Stochastic Rounding**；AdamW 的 ε 从 1e-15 调到 ~1e-7，Muon 动量 0.95→0.80，压住 on-policy 的残差漂移与 MOPD 过冲。
8. **训推数值一致是「第一性原理」级问题**：MiniMax 把 **bit-wise 对齐**做成常态配置（训练 / 推理 / 端到端效率 87.50% / 97.25% / 95.64%）；DeepSeek V3.2 用无偏 KL、off-policy sequence masking、**Keep Routing**、**Keep Sampling Mask**；Kimi K2.5 用 token-level log-ratio 掩码；Qwen3.5 用 FP8 端到端 + rollout router replay；2026 年还有 CIS（logit 位移校准的重要性采样）与 IsoExec（跨引擎按位一致的执行系统）。
9. **DeepSeek 走的是另一条路**：V3.2 用 GRPO + 6 个领域专家蒸馏 + 混合 RL，**后训练算力超过预训练的 10%**；V4 把 mixed RL 换成 **OPD**（全词表 on-policy 蒸馏，teacher 权重分片存中央存储、只缓存最后一层 hidden、按 teacher 排序派发、TileLang 算 exact KL），并引入 **FP4 QAT**、**token 粒度的 rollout WAL**、**百万 token 上下文的 RL 数据装载**与 **DSec 沙箱**。
10. **Qwen / Kimi / Seed 的抓手各不相同**：Qwen3 用「大 batch + 每 prompt 多 rollout + off-policy + 熵控制」把 GRPO 稳定在 170 步内（AIME24 70.1→85.1）；Qwen3.5 的异步 RL 框架全解耦（3–5× 端到端提速、支持百万级 agent 脚手架）；Kimi K2.5 把 **100,000 并发 Agent 任务**放进 Rollout Manager（协程 + partial rollout + token-in-token-out）；Seed1.5-Thinking 用 **Streaming Rollout System** 把 on/off-policy 比例参数化并做序列长度负载均衡（KARP）。
11. **大模型公司的共同结论**：大规模 RL 是「吞吐 × 样本效率 × 稳定性 × 正确性」的系统工程 —— MiniMax 的 Forge V1 把它写成 `Effective Agent Training Yield = Throughput(A) × Sample Efficiency(A)`，约束是方差与收敛；M4 博客说「很多看似算法的问题，拆到底往往是数值偏置或长尾噪声」。
12. **对实践者：先买「延迟预算」与「staleness 预算」，再买 GPU**。8 卡可共卡同步；64 卡级要 disaggregate、prefix cache、自适应布局；512 卡级要 hybrid engine + partial rollout；千–万卡级才需要预测式调度、Checkpoint Service、EPLB、FP4/FP8、可抢占备机池与沙箱。

## 1. 先把问题定清楚（Marr L1）

| 问题 | 回答 |
|---|---|
| **① 解决什么问题** | 让「生成 rollout → 打分/验证 → 更新策略 → 同步新权重」这一闭环在 512–10,000+ GPU 上持续、稳定、高利用率地转起来；产物是一个能持续吃算力的 RL 后训练系统，而不是一次性的算法实验 |
| **② 问题的价值** | RL 后训练已成为前沿模型能力的主要增量来源之一：DeepSeek-V3.2 明确把「后训练算力超过预训练成本的 10%」作为 scaling 的成果；MiniMax M4 每天在万卡集群上并行跑几十组 Expert RL / MOPD 实验。RL 算力每放大一档，就要多一档的 infra 来把它变成有效梯度 |
| **③ 为什么能解决** | RL 与 pretraining / online serving 的负载形状完全不同（见 §1.1）：它是**闭环**——并发、每个 session 的轮数、上下文长度、工具剩余耗时都「自己可控、可预测」；轨迹可以**解耦**成生成段与训练段；前缀可**复用**（多轮工具调用 ~96% prefix cache 命中）；数值可以通过同源 kernel / router replay 对齐；失败可以分级处置。这些结构给了系统层巨大的优化空间 |
| **④ 怎么解决** | 参考架构（§2）：把 rollout 引擎、训练引擎、agent harness/沙箱、reward/verifier、数据缓冲、调度器、权重同步服务拆开；沿「共卡/分离」「同步/异步」选折中；用**有界 staleness** 而不是绝对 on-policy 换吞吐；把 train–inference 一致性当硬指标；最后补上容错、可抢占、低精度与长上下文 |

### 1.1 RL rollout 与在线 serving 不是同一个优化问题

NVIDIA 在 MLPerf Training v6.1 的 Qwen3.5 397B GRPO 记录里给了一张很清楚的对照表（原文 Table 1）：

| 维度 | 在线 serving | 大规模 RL rollout |
|---|---|---|
| 目标 | SLA（TTFT/TPOT）下的 tokens/s | **time-to-train**：每个训练步要等 512 条完整轨迹，最慢的拖后腿 |
| 并发 | 随流量变化，大 batch 提吞吐 | **由训练 recipe 设定**，只允许少量训练步的 rollout 在途 |
| 请求形状 | 单轮/多轮，由用户流量驱动 | **Agentic 多轮**：一条轨迹约 30 次依赖调用；上下文从 ~8k 长到 ~30k；每轮只新增 ~1.4k token（~96% prefix cache 命中） |
| 权重 | 固定 | **每个训练步后 in-flight refit**（改权重） |
| 输出 | 生成的 token | 还要返回每个采样 token 的 **logprob**，给训练做 importance ratio / 一致性修正 |
| 环境 | 专机 | 与 trainer、sandbox 争抢 CPU/内存；工具跑在沙箱里 |

所以 RL 的「推理优化」不是单纯把 tokens/s 拉满：推理太快会等训练，太慢会拖训练；真正要优化的是**每步训练时间**，且必须把「数据新鲜度（on-policyness）」和「数值正确性（logprob 一致）」一起算进去。

## 2. 参考架构：一张图看全

```text
  ┌────────────┐    任务/提示/判分器      ┌─────────────────────────────────────────┐
  │ 数据/任务池 │ ───────────────────────▶ │  Agent Harness / Sandbox 集群            │
  │ prompts / rubrics / tools             │  AFlow（MiniMax）· DSec（DeepSeek）      │
  └─────┬──────┘                           │  Kimi Rollout Manager · Seed 沙箱 · GKE  │
        │                                  └───────┬──────────────────▲──────────────┘
        │                                          │ 多轮请求          │ 工具结果/回执
        ▼                                          ▼                  │
  ┌──────────────────────────────────────────────────────────────────┴────────────┐
  │ 推理网关（OpenAI/Anthropic 兼容）  ·  采样预算/轨迹 ID  ·  区分主对话 vs 旁路     │
  └──────────────────────────────┬────────────────────────────────────────────────┘
                                 ▼
  ┌────────────────────────────────────────────────────────────────────────────────┐
  │ Rollout / 推理引擎（vLLM · SGLang · TensorRT-LLM · Fast MegaEngine）            │
  │  EP / DP / TP / CP  ·  prefix cache + L3 KV 池 · 投机解码(MTP/DSpark)            │
  │  P/D 分离或聚合  ·  partial rollout  ·  记录 token logprob + 路由（MoE）         │
  └──────────────────────────────┬────────────────────────────────────────────────┘
                                 │ 轨迹 + token logprob + reward
                                 ▼
  ┌────────────────────────────────────────────────────────────────────────────────┐
  │ 中间层：轨迹数据缓冲 / 回放 / 采样与打包（Data Pool、replay buffer、WAL）         │
  └──────────────────────────────┬────────────────────────────────────────────────┘
                                 ▼
  ┌────────────────────────────────────────────────────────────────────────────────┐
  │ Trainer：Megatron / FSDP / DeepSpeed · TP·PP·EP·CP·DP · 重计算·offload·FP8/FP4 │
  │ 算法：GRPO / CISPO / GAE-PPO / OPD + KL·clip·mask·router replay                   │
  └──────────────────────────────┬────────────────────────────────────────────────┘
                                 │ 新权重
                                 ▼
  ┌────────────────────────────────────────────────────────────────────────────────┐
  │ 权重同步 / Checkpoint Service：3D-HybridEngine reshard · NCCL-RDMA · delta 压缩   │
  │  · 原地 P/D 热切换 · HBM 常驻权重 · 专家时分复用（热切换）                        │
  └────────────────────────────────────────────────────────────────────────────────┘
  横切：RL Scheduler（预测式调度/Windowed FIFO/staleness 上限）· 监控 · 容错 · 可抢占备机池
```

关键组件 → 对应公开方案：

| 组件 | 谁把它做成了「产品」 | 关键点 |
|---|---|---|
| Agent / sandbox 层 | MiniMax **AFlow**、DeepSeek **DSec**、Kimi **Rollout Manager**、NVIDIA **NeMo Gym** / ProRL Agent、Google **GKE Agent Substrate** | 100k 级并发沙箱/任务；标准化交互协议；状态保存与恢复；与训练调度联动 |
| 推理引擎 | vLLM、SGLang、TensorRT-LLM、MiniMax **Fast MegaEngine**、DeepSeek rollout 引擎 | P/D 分离、Prefix cache、投机解码、EP/DP/TP、多轮锁、partial rollout |
| 训练引擎 | Megatron-LM、FSDP、DeepSpeed、NeMo RL、veRL、AReaL | TP/PP/EP/CP、重计算、显存 offload、FP8/FP4、MoE 路由一致 |
| 调度 | MiniMax **Predictive Rollout Scheduling** / **Windowed FIFO**、AReaL rollout controller、Seed1.5 **SRS**、NVIDIA **latency-budget** | staleness、长尾、P/D 配比、on/off-policy 比例、延迟预算 |
| 权重同步 | HybridFlow **3D-HybridEngine**、**Checkpoint Service**、NeMo RL **nccl_reshard**、PipelineRL in-flight updates | reshard、zero-redundancy、RDMA、delta、原地热切换、不中断生成 |
| 数据/缓冲 | Forge **Data Pool**、AReaL replay buffer、DeepSeek WAL | token 级持久化、预抢占恢复、partial rollout 续写 |
| 奖励/验证 | GRM（DeepSeek V4 / Kimi K2.5）、rubric、rule-based、sandbox verifier | 便宜、抗 hack、可迁移、多 rubric |

## 3. MiniMax：从 Forge V1 到 Forge V2 / M4

> 依据：MiniMax 官方博客 [Forge V1](https://www.minimax.cn/blog/forge-scalable-agent-rl)（2026-02-12）、[Forge V2.0](https://www.minimax.cn/blog/forge-v2)（2026-12-04）、[M4 的 RL 与 MOPD](https://www.minimax.cn/blog/m4-rl-mopd)（2026-12-16）、[MiniMax-M1](https://arxiv.org/abs/2506.13585)、[MiniMax-M2 系列](https://arxiv.org/abs/2605.26494)。

### 3.1 演进：从 512 卡到万卡

| 阶段 | 时间 | 规模/模型 | 关键 infra / 算法 |
|---|---|---|---|
| MiniMax-M1 | 2025-06 | 456B MoE（45.9B active）· **512×H800 · 3 周 · 租金 $534,700** | 混合注意力（Lightning Attention）把长 CoT 的 RL 成本压下来；**CISPO** |
| Forge V1（M2.5） | 2026-02 | 10 万+ agent scaffolds · 200k 上下文 · 日处理数百万样本 | 三角色解耦；Windowed FIFO；Prefix-Tree Merging（40×）；hybrid PD + L3 KV Cache；CISPO；复合奖励 |
| M2 系列（M2→M2.7） | 2026-05→07 | 229.9B total / 9.8B active、256 experts、192K context、MTP | Agent-native RL system（Forge）；窗口 FIFO；prefix tree merging；推理 kernel co-design；M2.7 自进化 |
| Forge V2 / M4 | 2026-12 | **3T 参数、1M 上下文、万卡集群**；每天几十组 RL/MOPD 实验 | 预测式调度；Semi-Async + Fast MegaEngine；Checkpoint Service + 专家热切换；bit-wise 训推一致；Tree-MSA；Rollout-Driven EPLB；DSpark + RAR |
| M4 MOPD | 2026-12 | 28 个领域 expert 合入同一 student | CISPO + MOPD + Staged Horizon Expansion + FP4 QAT recipe |

### 3.2 Forge V1：先把「能不能训」跑通（架构与调度）

Forge V1 的三段式结构（原文）：

- **Agent Side**：白盒/黑盒 agent 的循环、上下文管理、多 agent 协作；agent 只是「轨迹生产者」。
- **Middleware**：**Gateway Server**（标准化 completion 网关，把 Agent 请求接到 LLM）+ **Data Pool**（分布式存储，异步收 rollout 轨迹，做生成与训练之间的缓冲）。
- **Training & Inference Side**：**Rollout Engine**（高吞吐生成）与 **Train Engine**（消费 token 序列、更新策略、与 rollout 保持同步）。

**为什么是这三段**：Agent 完成时间从秒级到小时级发散 → 严格 FIFO 会被长尾堵死、贪婪异步又会让训练分布被短而且容易的任务主导 → 把 Agent 与训练解耦、在中间放缓冲池就能用调度策略来控制「吞吐 vs off-policy」的折中。

三条核心调度/工程手段：

1. **Windowed FIFO**：全局生成队列 `Q=[T_0..T_{N−1}]`，当前头为 `i`。调度器只能从 `[T_i, T_{i+W−1}]` 里取已完成轨迹，**窗口内可乱序取（避免队头阻塞），窗口边界严格阻塞**；只有队头 `i` 被消耗后窗口才前移（`i→i+1`）。例子 `W=0.3N`。这既让快任务不白等，又迫使调度器等「复杂、长尾」的任务，防训练分布向「快而容易」的样本漂移。
2. **Prefix-Tree Merging**：多轮 Agent 轨迹共享大量前缀（尤其是上下文管理/改写重分词后）；把多条 completion 的前缀合并成前缀树，配合 Magi Attention 的注意力原语在前向时做树形 mask，**前向后按 metadata 解构、对 loss 完全等价**。**报告 40× 训练加速**并显著降低内存。
3. **推理加速三件**：(a) 基于 **MTP** 的投机解码，用 Top-K KL loss 持续微调 draft 头，跟住漂移的 RL 策略；(b) **异构 PD 解耦**，prefill / decode 各自最优并行策略；(c) **全局 L3 KV Cache Pool**（DFS 组织、cost-aware 调度器，在排队延迟与缓存迁移成本间权衡），把多轮 prefix cache 命中率推到极致。

算法/奖励：**CISPO** 为核心算法，Reasoning / General QA / Agent 三类任务**混在一次 RL 训练**（不是串行多阶段）；复合奖励含任务完成时间奖励、速度奖励、中间行为奖励（语言混用/工具调用错误）等，用 reward-to-go 归一化降方差。

规模声明：接入 **10 万+ 真实 agent 脚手架与环境**，最长 **200k** 上下文，**日处理数百万样本**。

### 3.3 Forge V2（M4）：万卡规模的系统改造

Forge V2 的目标是「**3T 参数、1M 上下文、万卡集群**」下，每天并行几十组 Domain-Expert RL 与 MOPD 实验。原文把要解决的问题归结为三个：**训练稳定性、RL 正确性（recipe + infra）、集群性能（per-rank rollout/train 吞吐）**。

总体范式仍是「**训推共卡 + Partial Rollout**」，但围绕它做了 10 项关键改造：

#### 3.3.1 预测式 Rollout 调度（Predictive Rollout Scheduling）

- **观察**：RL rollout 是「完全封闭、全局受控」的系统 —— 总并发自己设、每个 session 的轮数/正在调的工具/上下文长度都知道。未来一段时间的推理需求**可以预测**，不像在线服务那样被用户流量驱动。
- **做法**：AFlow 维护全局 Session 表 → 模型化预测每个 session 的「剩余工具耗时 + 工具结果长度」→ **每 5 s** 把预测给 Forge；Forge 的全局 RL Scheduler 用运行期采集的 prefill/decode profile table + P/D 切换成本，建模最优 PD 配比；若切换收益超阈值就切（**原地 P/D 热切换 5–10 s**，除权重通信/reshard 基本无额外开销；状态/计算图/元信息启动期预捕获，只映射物理显存）。
- **效果**：Rollout 有效吞吐（Trajectory 完成数）比**固定配比 +51%**、比**滞后式切换 +13%**。

#### 3.3.2 Semi-Async + Fast MegaEngine：削长尾

- **问题**：长程 Agent 轨迹长度/轮数发散；on-policy 时每轮末尾大量 GPU 等；Partial Rollout 时最慢的卡在 FIFO 窗口头，并且跨多轮的超长轨迹 off-policy 偏差越积越大。
- **做法**：不是全异步（算力比例固定、全局 off-policy 难控），而是 **Semi-Async**：绝大部分节点保持共卡切换，**只在训练阶段留少量算力跑 Fast MegaEngine** 让未完成长尾继续「工具调用 + 推理」。每轮开头 Prefill/Reprefill 之后，RL Scheduler 按「AFlow 预测的剩余轮数、输出长度、工具耗时」+「对训练窗口的阻塞程度」动态把轨迹路由到 Fast MegaEngine（例如所在 group 只剩最后一条、或卡在 FIFO 头部阻塞多组已完成轨迹时优先）。
- **Fast MegaEngine**：面向 M4 的多 batch 并发、低延迟 Megakernel + 静态计算图，融合稀疏注意力、MoE、DSpark 投机解码，并去掉小 batch 下跨进程调度同步。DSpark 接受长度 5 时**单请求 >835 tok/s，32 并发 4,550 tok/s**。
- **效果**：长尾轨迹推理耗时 **−60%**，Rollout 端到端 **1.2–1.3×**。

#### 3.3.3 Checkpoint Service 与 MOPD 专家热切换

- **问题**：MOPD 可能同时挂 **40 多个**领域 expert 给 student 的轨迹打分；每个领域请求量极不均匀，如果每个 expert 独占实例会大量 idle；但切权重若每次读盘上百秒，省下的算力又赔回去。
- **做法**：统一 **Checkpoint Service** 管「文件存储 / 内存 / 显存」多级存储 + 权重格式转换/传输。权重预先从文件读到分布式池，切换时实例 **RDMA** 拉分片。进一步做 **Delta-Based Expert Hot-Switching**：同源基座微调出的专家权重差很小，预先算 delta 并压缩（只占完整权重 **1–10%**）；切专家只传 delta + accelerator 解压。调度上通常「候选排队明显更多才切」，但**当下一批只差几个未打分样本就发车**时会阻塞抢占，清空队头。**3T 模型的权重切换 <10 s**。

#### 3.3.4 最小化效率损失的「训推完全一致」（bit-wise alignment）

- 目标：训练前向与推理前向的**输出分布逐位一致**（不是「差不多」），且不能以效率崩掉为代价。
- 两条实现原则：
  1. **批次不变性**：任一批次、chunk、并行切分下结果不变——例如 split-k=1 的 GEMM、TP 归约走固定求和树。
  2. **逐模块对齐**：两侧用同样的 quantizer/量化字节、同样或逻辑等价的 kernel；对齐 router 与 indexer 的 score/top-k 选块逻辑。
- 取舍原则：**耗时大头（推理）优先保留自己的实现**——比如 MoE 让训练侧调用推理侧 MegaMoE 替代原生 MoE；推理占比很小的模块（RMSNorm 等）让推理复刻训练实现，并用手写融合算子补 layout 转换。
- **代价**（对齐后/对齐前）：训练 **87.50%**、推理 **97.25%**、端到端 **95.64%**。

#### 3.3.5 Tree-MSA：多轮 + 上下文改写下压低训练算力

- 与 V1 的 prefix-tree merging 同源，但适配 M4 的稀疏注意力架构（MSA）。
- 把同一轨迹多个分支合并成单棵前缀树，**重链优先**（沿最大子树遍历）展平为一维序列，让每个分支的可见前缀成为少量连续区间、避免树形 mask 碎片化；上下文并行按**真实可见面积**均衡各卡负载、通信与计算重叠；稀疏注意力把树形 mask **预编译为跨层复用的执行计划**。
- 结果：AutomationBench 上 reward 曲线与 baseline 全程重合（等价），训练后段单步加速最高 **1.77×**。

#### 3.3.6 Rollout-Driven EPLB：用 rollout 路由记录驱动专家负载均衡

- 预训练做 EPLB 一般用「历史 step 的 MoE 负载」预测下一步；RL 有 rollout→train 的链路，**rollout 里的逐 token 路由记录就是当前训练步最准的负载分布**，也能预示下一轮 rollout 热点。
- 训练侧：每步前按 mini-batch 的 rollout 路由统计做跨节点 **Expert Shuffle**；step 内每层局部热点再做**节点内 Expert Replication**（流式拷进临时缓冲、用完即还，不增加常驻显存）。
- 推理侧：每次同步新权重时顺手按上一轮路由统计重排跨机专家映射与冗余副本槽位。
- 效果：vs 无 EPLB，训练效率 **+15%**、推理 Decode 吞吐 **+18%**、小 EP prefill 场景 **+6%**。

#### 3.3.7 DSpark 联合训练与 Rollout Anchor Replay（RAR）

- 推理用轻量 draft 模型 DSpark 做投机解码；策略漂移会让冻结 draft 的接受长度（EAL）从 4.42 掉到 4.23（Coding RL 上前后 10 步均值）。直接联合训 DSpark 压不住。
- 发现：**拒绝发生在主模型高熵位置**，这些被拒位置成为下一轮 draft 的起点（anchor）→ 实际 anchor 分布不是均匀的；全序列均匀采样会采到大量「本来接受率就高」的低熵 anchor。
- **RAR**：rollout 时记下真实 anchor 位置，训练时只在这些位置采样 → EAL 全程稳在 **4.4–4.6**。

#### 3.3.8 Shared Vision Encoder：图像/ViT 只算一次

- 冻结 ViT 的 RL 训练里，训练侧可以复用推理侧已经算好的 ViT embedding（只要预处理与 ViT 逐位对齐）；把 Vision Encoder 变成训推共用节点，rollout 算完的 ViT embedding 写进全局存储池，多轮请求的 prefill 与 trainer 共用。
- 效果：多模态 RL 端到端吞吐 **+5–10%**（取决于视觉负载）；原始图像与 ViT 激活从训练显存清掉、避免干扰 PP 流水线。

#### 3.3.9 容错与稳定性（万卡下每天几十组实验）

- **每个 iter 异步快照**：iter 结束把模型+优化器状态异步落盘（与权重同步、rollout 并行，不在关键路径）→ 崩溃最多回退 1 个 iter；落盘确认后释放内存副本，通过动态挂载把**这部分内存给 rollout 当 L3 KV Cache 池**。
- **HBM 常驻权重**：每次同步完权重把「显存物理句柄」交给本机轻量 holder 进程（只持引用、不拷贝）；推理实例崩溃后新实例取回句柄约 **7 s** 原地恢复；跨机则从 Checkpoint Service 内存平面拉。全程最大 <1 分钟；沙箱连接不断，在途请求带前缀迁移续写。
- **按故障类型分级**：偶发故障（进程崩溃）原地重启 worker；ECC/网卡等硬件故障从备机池调新节点替换，任务无需整体重启。
- **可抢占备机池**：备机平时作为低优先级 Rollout 节点干活 + 贡献 DRAM/SSD 扩充全局存储池；被高优任务抢占时把在途请求路由走并保存轨迹；顶替故障机时从 Checkpoint Service 拉最新权重+训练状态，秒级换机。

#### 3.3.10 AFlow：把 Agent 执行从 Forge 拆出去

- Forge V1 阶段只在代码层尽量隔离 Agent；M4 阶段要同时训 Claude Code、Codex、OpenCode、MiniMax Code 等**黑盒/白盒 harness**，还要跑桌面操作、3D 建模、网络攻防靶场等 → 把 Agent 执行/环境管理拆成独立 **AFlow**。
- 通过 OpenAI/Anthropic API 兼容的推理网关接入：**外部 harness 不改代码**，只需把模型地址指到网关；网关注入采样预算和轨迹 ID，自动区分「哪些请求要参与策略更新、哪些是旁路推理（compaction/总结）」，让训练行为与线上一致。
- 三层：**任务表示**（query、harness 配置、沙箱镜像、判分逻辑、预算，兼容 Harbor/Uni-Agent/AFlow 格式）→ **Agent & Service 抽象**（Agent 接黑盒/白盒 harness；Service 把 CPU/GPU 容器沙箱、虚拟桌面、数据库、判分器做成可插拔）→ **运行时**（分布式调度/隔离大规模有状态会话，支持多 worker 共享同一沙箱拓扑）。
- M4 研发期间 AFlow 日常承载 **40+ 的 harness×任务组合和数百万沙盒**。

### 3.4 M4 算法配方：CISPO、MOPD、Staged Horizon 与 FP4

> 依据：[MiniMax-M4 的 RL 与 MOPD](https://www.minimax.cn/blog/m4-rl-mopd)（2026-12-16）。

#### 3.4.1 单领域 Expert RL：CISPO

CISPO 的目标（原文 Eq.）：

`J_CISPO(θ) = E_{x, {y_i}~π_roll}[ 1/(Σ_i |y_i|) · Σ_i Σ_t sg(min(r_{i,t}(θ), c)) · A_{i,t} · log π_θ(y_{i,t} | x, y_{i,<t}) ]`

- `r_{i,t} = π_θ(y_t)/π_roll(y_t)` 是 token 级重要性采样（IS）比；`c` 是单侧 clip 上限；
- `sg[·]` 停梯度：**裁剪后的 IS 权重只用来缩放 policy gradient，不对它回传**（与 PPO 裁剪「loss 项」不同）；
- 外层按组内**总 token 数**归一化（`Σ_i |y_i|`），让同组不同长度轨迹上的每个有效 token 等权；
- M2 版本里裁剪是 `clip(r, 0, 1+ε_high^IS)`；M4 继续沿用 CISPO。

**与 infra 的咬合**：在 3T 规模 + Semi-Async 框架下，CISPO 对「部分轨迹跨 policy 版本」更稳（只裁剪权重、不回传它的梯度），从 MiniMax-M1 起已充分验证。

**Reasoning Effort 五档（low/medium/high/xhigh/max）的联合惩罚**：只罚思考长度 → 模型会截短单轮思考、靠增加工具轮数弥补（轨迹碎片化、总时长没省）。于是对「思考 token 长度 ℓ」与「交互轮数 n」在**同题同档子组**内减去组内低分位基线后联合惩罚：

`r_eff = −min(C_max, k(b)([ℓ−q_ℓ]_+/L_norm + γ·[n−q_n]_+/N_norm))`

`k(b)` 随 effort 升高而衰减；扣分上限 `C_max` 限制在正负样本奖励差以内以保持排序。效果：DeepSWE v1.1 各档 effort 都以约 80% 总输出长度取得更高通过率。

#### 3.4.2 MOPD：多专家 On-Policy Distillation（取代 reward RL 的合入阶段）

- **为什么**：把各领域 expert 的 RL 全混成一次大锅，会因轨迹长度、沙箱环境、reward 尺度不同而互相干扰；而且各方向数据/verifier 成熟度不同步，没法一起迭代。先拆 expert 并行训、再 MOPD 合入能**解耦迭代节奏**，老方向出新 expert 可替换、新方向可中途加入。
- **做法**：学生模型在环境里 **on-policy** 采样轨迹；对应领域**冻结 expert** 对同一前缀做一次 batched prefill 算学生采样 token 的 logprob；把 CISPO 的 `A_{i,t}` 换成裁剪后的「专家 − 学生」logprob 差：
  `A^{(d)}_{i,t} = clip(log π_{E_d}(y_t|x,y_<t) − log π_roll(y_t|x,y_<t), −c_A⁻, c_A⁺)`
- **省什么**：不在全词表上算/传 logits（3T 规模下代价太大）；**只在 sampled token 上算信号**；不做 reward 打分 → **97%+ 的生成 token 都能转成有效梯度**（只要轨迹没触发 error）。
- **实测**：top-k、优势归一化等 OPD 改动收益有限；核心是干净稳定的监督信号 + 稳健的训练 recipe。
- **Staged Horizon Expansion（针对 192K/512K 长上下文 expert）**：直接跑全长 MOPD，学生早期偏差会在多轮交互中累积成 context drift，尾段 OOD 偏差还会稀释前段干净信号。改为先在 **32K（或 64K）** 短窗口训练前缀 → 按需扩到 64K/128K 补齐尾段。因为 OPD 是**逐 token 密集监督**，短前缀已包含足够信号。结果：在 DeepSWE v1.1、ProgramBench、AutomationBench 上，前缀阶段只用全长 **10–15%** 卡时追平 **80%+** 差距；扩长后以 **<40%** 算力追平或略超 expert；全长起训用 **2.5 倍+**（保守估计）算力仍未追平。

#### 3.4.3 FP4 / 低精度 RL 的坑与 recipe

- M4 从 **1M 上下文 mid-training 起开启 QAT**，SFT 与 RL 全程与线上推理同一套量化：MoE 路由专家 + MSA2 indexer 的 Q/K 用 **分块缩放 FP4**（E2M1；每 token 激活 66B、总参数 2.74T、每层 1 个 shared expert + 384 routed experts）；注意力投影、shared expert、MSA2 主分支用 FP8；反向传播用反量化操作数跑 BF16 GEMM；推理/rollout 直接用 native FP4 权重。
- **坑**：小学习率下 FP32 master weights 单步更新常小于 FP4 半格宽；若从已量化权重冷启动，384 个路由专家的 4-bit 码字前几十步几乎不跳格 → 早期涨分慢、entropy/PPL 不动。**两个修正**：(a) 从**高精度 SFT master weights** 起训保留亚格点余量；(b) 同步 FP4 权重时用 **Stochastic Rounding**，让微小更新在期望上无偏地传到 rollout。
- **优化器调整**：二维主干矩阵用 **Muon**，Embedding/Norm/LM Head 用 **AdamW**。on-policy policy gradient 对未采样词表的 softmax 残差极弱，原 AdamW ε≈1e-15 会把残差放大成满额步长 → 词表/Norm 漂移、重复循环；**ε 调到约 1e-7**。Muon 默认动量 β=0.95 在 Semi-Async MOPD 的动态分布下惯性过大 → **β 降到 0.80**（含 Nesterov lookahead 后单步梯度占 74% 方差能量）；稳态专家-学生 logprob gap 从 −0.060 收敛到 −0.048。
- **回退案例**：MOPD 训出死循环模型时，只回退 `lm_head` 里相对起点 L2 位移最大的 **5,000 行 rare token 权重**（不动主干），通用办公/工具交互死循环率与 OOD 掉分几乎恢复——说明「稀疏词表残差放大」是真实的 infra 层数值问题，而非纯算法问题。

## 4. DeepSeek：V3.2 的「稳定 GRPO 配方」与 V4 的「后训练基础设施」

> 依据：[DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)（2025-12）、[DeepSeek-V4](https://arxiv.org/abs/2606.19348)（2026-06）、[DSec](https://arxiv.org/abs/2609.22978)（2026-09）。

### 4.1 V3.2：Scaling GRPO 的稳定化

DeepSeek-V3.2 的 post-training 管线：**specialist distillation + mixed RL** —— 6 个领域（数学、编程、一般逻辑推理、一般 agentic、agentic coding、agentic search）各自有专家模型，均从同一预训练 checkpoint 微调 + **大规模 RL**；然后把专家数据蒸馏回一个模型，再做「推理 + agent + 人类对齐」混合的 RL。原文明确：**后训练计算预算超过预训练的 10%**，并且 RL 持续「thousands of steps」。GRPO 上叠加了四个稳定化技巧：

| 技巧 | 做法 | 为什么 |
|---|---|---|
| **Unbiased KL estimate** | 把 K3 估计器用 `π_θ/π_old` 的重要性比修正，使 KL 的梯度无偏 | 原 K3 在 `π_θ ≪ π_ref` 的 token 上会给巨大无界权重 → 噪声累积破坏后续样本质量 |
| **Off-policy sequence masking** | 只有「负优势且 old/current policy 的 KL 超过阈值 δ」的序列被 mask（`M=0`），其余保留 | 大批 rollout 分多个 mini-batch 做多步梯度 + 推理/训练引擎不一致 → 必然有 off-policy；负样本最伤（「模型从自己的错误里学得最多，但高度 off-policy 的负样本会误导」） |
| **Keep Routing** | 保存采样时（推理框架）的 MoE 专家路由路径，训练时强制同一路径 | 同输入在推理/训练 MoE 路由不一致 → 活跃参数子空间突变；DeepSeek 自 V3-0324 起默认采用 |
| **Keep Sampling Mask** | 保留采样时 top-p / top-k 的截断 mask，在训练时对 π_θ 施加同一 mask | 截断让 old/new policy 的动作空间不同 → 违反 importance sampling；与 top-p 合用还能保语言一致性 |

原文还给出「无偏 KL 估计 + 混合 RL」让推理/agent/对齐三类任务在一个 RL 阶段互相促进、避免多阶段训练的灾难性遗忘。

### 4.2 V4 的 post-training 基础设施（沿用 V3.2 框架 + 五项增强）

> V4 的 §5.2 明确说「post-training infrastructure is built upon the scalable framework developed for DeepSeek-V3.2」；§5.1 说 V4 把 mixed RL 阶段整个换成 **OPD**（On-Policy Distillation），specialist 阶段仍用 GRPO。

1. **FP4 Quantization-Aware Training（QAT）**：MoE 专家权重（GPU 显存大头）+ CSA indexer 的 QK 路用 MXFP4；index score 从 FP32 降到 BF16（top-k selector 2× 加速、保留 99.7% KV 召回）。FP4→FP8 反量化「无损」是因为 E4M3 比 E2M1 多 2 个指数位，子块 scale 比例被 FP8 动态范围吸收；整个 QAT 可复用 FP8 训练框架。训练时用 fp32 master → fp4 → dequant fp8 做前向/反向（STE）；**rollout 阶段直接用 native FP4**（与线上部署一致）。
2. **大规模 Full-Vocabulary OPD 的 teacher 调度**：支持「数量基本无上限、每个可达万亿参数」的 teacher。所有 teacher 权重 offload 到集中式分布式存储，teacher 前向时按需加载 + ZeRO-like 参数分片；**只缓存最后一层 teacher hidden states**，训练时再取回并经各自 prediction head 还原全 logits（避免把 >100k 词表 logits 落盘/驻留显存）；数据派发时**按 teacher index 排序**，每个 mini-batch 每个 teacher head 只加载一次、设备上同时最多一个 teacher head；所有加载/offload 异步后台完成；teacher-student 的 exact KL 用专用 **TileLang kernel**。
3. **可抢占、容错的 Rollout 服务**：给每个生成请求一个**token 粒度的 Write-Ahead Log（WAL）**，每生成一个 token 立即追加；被抢占时暂停引擎并保存未完成请求的 KV cache，恢复时用持久化 WAL + KV 续写；硬件错误时用 WAL 重放 prefill 重建 KV cache。原文强调**从零重生成未完成请求在数学上是错的**（引入 length bias：短响应更可能活过中断，重生成会让模型偏向更短输出）；如果推理栈 batch-invariant 且确定，也可用相同随机种子重生成，但要多跑 decode 更慢。
4. **百万 token 上下文的 RL 数据装载**：把 rollout 数据拆成「**轻量 metadata**」（整条轨迹的 metadata 可一次性加载做全局 shuffle 和 packing 布局）+「**重的 per-token 字段**」（经共享内存 data loader 加载、消除节点内冗余，mini-batch 粒度用完即释放）；设备上 mini-batch 数动态决定，权衡吞吐与 I/O overlap。
5. **DSec 沙箱**（见 4.3）。

### 4.3 DSec：Agentic 训练的沙箱基础设施

- **定位**：DeepSeek 生产级沙箱平台，服务 V3.2 到 V4.1 的 RL 训练与评测（[arXiv:2609.22978](https://arxiv.org/abs/2609.22978)）。
- **三个 Rust 组件**：API gateway（Apiserver）、per-host agent（Edge）、集群监视器（Watcher）；自研 RPC，横向扩展在 **3FS 分布式文件系统**之上；单集群管理**数十万并发沙箱实例**。
- **四种执行底座，一套 SDK（libdsec）**：Function Call（预热容器池，无冷启动）/ Container（Docker 兼容，EROFS 按需加载）/ microVM（Firecracker，VM 级隔离）/ fullVM（QEMU，任意 guest OS）；四者共享同一 API（命令执行、文件传输、TTY），切换只是参数。
- **镜像/存储**：容器 base image 与提交层是 3FS 上的只读 EROFS 层、直接挂进 overlay lowerdir（metadata 本地、数据块按需从 3FS 取）；microVM 用 overlaybd（只读 base 在 3FS，写本地 CoW 层，可链式快照）。
- **密度**：减少虚拟化下重复 page-cache footprint、安全 overcommit 的内存回收、减少容器运行时 spinlock 争用 → 提升单机装箱密度。
- **轨迹日志**：每个沙箱有全局有序的 trajectory log（每条命令调用+结果）——支持三件事：**client fast-forwarding**（训练被抢占、沙箱资源保留，恢复时复用已缓存结果，避免非幂等操作重执行）、细粒度 provenance、确定性重放。
- **与 RL 框架的协同**：agent loop 与 GPU 训练作业解耦（agent 容器挂在 DSec 上）；`pack_diff` 让 agent 可以把一次交互会话 checkpoint 成可复用环境；被抢占时沙箱可暂停/恢复；访问控制防「环境构建者」和「运行时 agent」信息泄漏。

## 5. Qwen：从 Qwen3 的 GRPO 到大模型并行 + 异步 RL 框架

### 5.1 Qwen3（2025）：把 GRPO 的「大 batch + 多 rollout + 熵控制」讲清楚

- 后训练四阶段：Long-CoT Cold Start → **Reasoning RL（3,995 个 query-verifier 对，GRPO）** → Thinking Mode Fusion（SFT 融合 think/no_think）→ General RL（20+ 任务）→ 强到弱蒸馏。
- 原文经验：**大 batch size + 每个 query 高 rollout 数 + off-policy 训练提样本效率**，同时「控制模型熵稳定上升或保持稳定」是稳定训练关键；Qwen3-235B-A22B 的 AIME'24 从 70.1 升到 85.1 共 **170 个 RL step**，单次 RL run 无人工调参。
- General RL 用三类奖励：rule-based（指令遵循、格式遵循）、有参考答案的 model-based、无参考答案的 model-based（用人类偏好数据训练的 reward model）。
- 强到弱蒸馏：把大模型 logits 直接蒸馏到小模型，**仅需四阶段训练 1/10 的 GPU 小时**。

### 5.2 Qwen3.5（2026-02）

- 模型：Qwen3.5-397B-A17B，**397B 总参数 / 17B 激活**，Gated DeltaNet 线性注意力 + 稀疏 MoE 混合架构；原生多模态、201 语言/方言、250k 词表。
- 后训练收益「主要来自把所有能想到的 RL 任务与环境大规模扩展」，重点在**提高 RL 环境的难度与泛化性**而不是在窄类别上刷指标。
- **可扩展异步 RL 框架**（官方博客原话的要点）：
  - **完全解耦的训练-推理架构（fully disaggregated training-inference）** → 更高硬件利用率、动态负载均衡、细粒度故障恢复；
  - 技术：**FP8 端到端训练**、**rollout router replay**、**speculative decoding**、**multi-turn rollout locking**；
  - **系统-算法协同设计**：有效**约束梯度 staleness**、缓解数据偏斜（data skewness）；原生支持 agentic 多轮交互、无框架造成的中断；可容纳 **百万级 agent scaffolds 与环境**；
  - 总体 **3–5× 端到端加速**。
- 同代多模态：异构基础设施解耦视觉/语言并行（混合数据训练吞吐接近纯文本的 100%）；native FP8 管线 + runtime 监测敏感层保留 BF16 → 激活显存降约 50%、提速 >10%。

### 5.3 量化的 infra 范本：MLPerf Training v6.1 Qwen3.5-397B GRPO

NVIDIA / MLCommons 的公开提交给了「大规模 RL 该怎样选 rollout 布局」的完整案例（[NVIDIA 技术博客](https://developer.nvidia.com/blog/nvidia-tensorrt-llm-delivers-fastest-mlperf-v6-1-rl-training-on-nvidia-vera-rubin/)，2026-12-14）：

- **成绩**：56× Vera Rubin: **28.47 min**；64 GPU（Nebius，NeMo RL + TensorRT LLM）: **24.82 min**；另有 1,024 GPU 提交。
- **benchmark 规模**：Qwen3.5-397B（MoE，17B active，Gated DeltaNet 占 3/4 层），GRPO，约 10 个训练步（不含验证）；**global batch 512 trajectories/step**，trainer 收齐 512 条才开下一步。
- **staleness 上限 4 步** → 在途/等待轨迹理论上限 5×512；latency budget = trainer step time ×（可容忍的并发）。
- **64 GPU 下 rollout ~140 s**：decode >50%，工具 ~5%，其余为 prefill/调度/等待；每个 agent 轨迹约 30 次依赖调用（上下文 8k→30k，每轮新 ~1.4k token，**prefix cache 命中 ~96%**）。
- **布局选择**：56/64 GPU 用 **disaggregated DEP**（prefill、decode 各自 DP attention + EP，最小 prefill 服务器 4 GPU；同样 8 GPU 拆成两个 4-GPU prefill 比一个 8-GPU 的 context-path 时间 −35%）；1,024 GPU 用 **aggregated TEP**（TP attention + EP，低延迟但更吃卡）。选型方法：画「per-GPU throughput vs rollout latency」曲线，用延迟预算挑 throughput 最高的点；prefill/decode 利用率都压到 <70%，按边际收益分配 GPU。
- **优化细节**：attention DP 的 host 同步合并成 2 次 → 每步 −16%；TEP 路径 piecewise CUDA graph → 64-GPU aggregated 端到端 −24%，多节点 all-reduce 在 Ray 下 −11%；GDN 算子融合 + mixed batch 专用 decode 路径 → 混合 prefill/decode 的 host 时间 −16–19%；NeMo RL **shard-to-shard refit（nccl_reshard）** 从 trainer 直接把每个 expert 发给存它的 rollout GPU，配合 TRT-LLM 整栈加载 → refit **21 s → 2.5 s（−88%）**，refit 约占训练步 4%。
- **RL rollout 需要 `logprob` 与 in-flight weight update**（TensorRT-LLM 支持 pausing/resuming generation、agentic training API、Ray orchestrator）。

## 6. Kimi：K2.5 的统一 Agentic RL 与硬件 infra

> 依据：[Kimi K2.5: Visual Agentic Intelligence](https://arxiv.org/abs/2602.02276)（2026-02），附录 D「Unified Agentic Reinforcement Learning Environment」、附录 C「Infra」、§4.5。

### 6.1 统一 Agentic RL 环境

- 标准化 **Gym-like 接口**；可插拔组件：**Toolset**（带沙箱的各类工具）、**Judge**（多面奖励信号）、prompt 多样化/指令遵循模块；组件与核心 agent loop 动态组合。
- 执行层：**每个 agent 任务是独立异步协程**；任务可**递归触发 sub-task rollouts** → 天然支持 Parallel-Agent RL、Agent-as-Judge 等多 agent 范式；**Rollout Manager 在 RL 期间编排多达 100,000 个并发 agent 任务**，细粒度控制支持 **partial rollout**；每个任务激活时从池里取带沙箱和专用工具的环境实例。
- **Token-in-Token-out**：保留推理引擎输出**所有 token 的 logprob** 做 train–inference mismatch correction；**为 RL 定制推理引擎 API**；为只能走标准 LLM API 的黑盒环境提供 **LLM Gateway** 代理（记录请求/响应细节）。
- 监控/调试：性能 profiling、数据可视化与验证工具（高并发异步系统要同时保 correctness 与 performance）。

### 6.2 训练 infra（K2.5 继承 K2）

- 集群：**NVIDIA H800**，节点间 **8×400 Gbps RoCE**。
- 并行：**16-way Pipeline Parallel（含 virtual stages）+ 16-way Expert Parallel + ZeRO-1 Data Parallel**；训练节点数可为任意 32 的倍数；EP all-to-all 与计算在 **interleaved 1F1B** 下 overlap；**selective recomputation**（LayerNorm/SwiGLU/MLA up-projection）、不敏感激活压到 FP8-E4M3、其余激活 offload 到 CPU 并流式 overlap。
- **DEP（Decoupled Encoder Process）**：多模态训练中把 vision encoder 在所有 GPU 上复制；每步三段——① Balanced Vision Forward（按图像/patch 数均匀分到所有 GPU，丢弃中间激活只留最终输出，再 gather 回 PP Stage-0）→ ② Backbone Training（纯文本并行策略直接复用）→ ③ Vision Recomputation & Backward。结果：**多模态训练效率达到纯文本的 90%**，解耦了视觉与主干的并行策略。
- 算法要点：**token-level log-ratio 裁剪**（`clip(ratio, α, β)`；不管优势正负，只按 log-ratio 越界就置零梯度）→ 抗 off-policy drift；optimizer **MuonClip**；**Toggle** 交替「预算受限 phase」与「标准 scaling phase」兼顾 token 效率与推理时 scaling；reward 含 rule-based outcome、budget control、**Generative Reward Models（多 rubric，防 reward hacking）**、视觉任务专用 F1/IoU/edit-distance/计数 reward。

## 7. ByteDance Seed：Streaming Rollout、DAPO、VAPO 与 veRL

> 依据：[Seed1.5-Thinking](https://arxiv.org/abs/2504.13914)、[DAPO](https://arxiv.org/abs/2503.14476)、[VAPO](https://arxiv.org/abs/2504.05118)、[HybridFlow](https://arxiv.org/abs/2409.19256)。

### 7.1 Seed1.5-Thinking 的 Infra 章

- **框架**：Ray 集群 + **HybridFlow** 编程抽象；dataloader 与 RL 算法放在**单进程 Ray Actor（single controller）**；训练与生成放在 **Ray Worker Group**（暴露 `generate_response / train_batch` 等 API，内部 SPMD 跑重活）。
- **混合引擎（hybrid engine）**：所有模型 co-locate，训练/生成切换时 GPU 不空闲。
- **Streaming Rollout System（SRS）**：观察到 Long-CoT 生成因不同 prompt 响应长度差异巨大 → straggler 严重。SRS 部署独立的 streaming 计算单元，用参数 **α∈[0,1]** 定义「用最新模型版本 on-policy 生成的比例」，剩余 `(1−α)` 由旧版本快照**异步续写 partial generations**；动态调整 on/off-policy 样本比例；环境交互阶段用 **FP8 策略网络**（PTQ + 误差补偿 range scaling）。
- **三层并行**：TP（层内）+ EP（动态专家分配）+ SP（上下文 chunking）；kernel auto-tuner 按实时负载选 CUDA kernel。
- **训练系统**：TP/EP/CP 组合 FSDP（attention 用 TP/CP，MoE 用 EP）；**KARP** 算法把 mini-batch 内序列按长度重排，均衡各微批的计算；layer-wise recomputation、activation/optimizer offload；**AutoTuner** 用 profile-based 内存模型估计并搜索最优并行配置；**ByteCheckpoint** 支持跨不同分布式配置恢复（弹性训练）。

### 7.2 DAPO（2025-03）

verl 上训练、Qwen2.5-32B base，**AIME 2024 从近 0% → 50%**，只用 DeepSeek-R1-Zero-Qwen-32B 一半训练步。四个算法改动：

- **Clip-Higher**：`ε_low=0.2, ε_high=0.28`（解耦上下界），给低概率 token 更大的上界 → 保持熵/探索；
- **Dynamic Sampling**：过滤掉「全对或全错」的 zero-gradient 组，保持有效梯度 batch 大小；
- **Token-Level Policy Gradient Loss**：不再 sample-level 平均，改为按总 token 归一化，使长 CoT 中每个 token 等权；
- **Overlong Reward Shaping**：预期最大长度 16,384、软惩罚 cache 4,096（最大生成 20,480），对超长截断做软的 reward reshape。
- 训练配置：prompt batch 512 × 16 responses → mini-batch 512 → 每 rollout 16 次梯度更新；lr 1e-6（20 rollout steps warm-up）。

### 7.3 VAPO（2025-04）

actor-critic（PPO 家族）针对 long-CoT 的改造，Qwen-32B AIME'24 **60.4**（DAPO 50；VAPO 用 60% 的 DAPO steps）。要点：value model 用 reward model 初始化并 **50 步 warmup**；**decoupled GAE**（value 用 λ=1 的 return 学，policy 用单独的 λ）；**长度自适应 λ_policy=1−1/(α·l)，α=0.05**；clip-higher 0.2/0.28；token-level loss；**positive-example LM loss（权重 0.1）**；512 prompts × 16 采样、mini-batch 512。消融显示去 Value-Pre-training 掉到 11，去 Decoupled-GAE 掉到 33 → 说明 critic 的大小与稳定性同样是 infra 议题（critic 要跟上 policy）。

### 7.4 HybridFlow / veRL（开源底座）

- 编程模型：**single controller + SPMD workers** 的层次化 API；算子是 RL 算法与具体分布式实现的解耦。
- **3D-HybridEngine**：同一批 GPU 上顺序做「actor 训练 → actor 生成」；训练用 `p-t-d` 并行组、生成用 `pg-tg-dg-d` 微 DP 组，`d_g = p·t/(p_g·t_g)`；**zero redundancy model resharding**（训练权重在生成阶段直接复用，无冗余副本）+ 生成结果 all-gather + 权重按训练并行重新切分。
- **Auto Device Mapping**：自动搜索模型放置/并行配置（均衡 worker 负载、减少内存碎片）。
- 实测：**1.53×–20.57×** 吞吐提升（相对 SOTA RLHF 系统）；70B 模型平均 **9.64×**；transition overhead 相比 DeepSpeed-Chat / OpenRLHF 最多降 **71.2% / 89.1%**。
- veRL 是 DAPO/Seed1.5 等算法实验的底座，也是当前最流行的开源 LLM RL 框架之一。

## 8. 开源 infra 生态：AReaL、PipelineRL、OpenRLHF、NeMo RL/TRT-LLM、ProRL Agent

- **AReaL（异步 RL）**：把生成与训练**完全解耦到不同 GPU 集群**；四个组件：**Interruptible Rollout Worker**（`generate` 请求之外还有 `update_weights`，新权重到就中断生成、丢弃旧 KV、用新权重重算 KV 后继续 decode 未完成序列）、**Reward Service**、**Trainer Workers**（从 replay buffer 连续采样、攒够 batch 做 PPO；数据只用一次）、**Rollout Controller**（把数据集→rollout→reward→replay→训练串起来；权重更新后调用 `update_weights`）。**staleness-enhanced PPO** 与解耦 PPO 目标应对混合版本轨迹；**最多 2.77× 训练加速**，同 GPU 下最终性能匹配或更好。其核心挑战是**每条轨迹的 token 来自不同 policy 版本**。
- **PipelineRL**：并发异步生成 + 训练；关键创新是 **in-flight weight updates** —— 生成过程中不停止序列生成就接收新权重（不打断 KV），大幅提升 GPU 利用率；在 128×H100 长序列推理任务上**训练快约 2×**，同时保持 highly on-policy（有 stale 上限配置）。
- **OpenRLHF**：较早把 Ray + vLLM/SGLang rollout + DeepSpeed/ZeRO + ring-attention 组合起来的开源 RLHF 框架，强调可扩展与易用；本文只作生态位参考。
- **NVIDIA NeMo RL + TensorRT-LLM / NeMo Gym**：in-flight weight updates、pause/resume generation、agentic training API、Ray orchestrator（见 §5.3）；支持把 refit 从全量广播改为 shard-to-shard（`nccl_reshard`）；NeMo Gym 提供环境与 reward。**ProRL Agent**（arXiv 2603.18815）提出 **Rollout-as-a-Service**：把多轮 agent rollout 生命周期做成独立 API 服务（rootless HPC 沙箱、三种 rollout pipeline、token-in/token-out、LLM backend 管理、job cancellation），已并入 NVIDIA NeMo Gym。
- **SGLang / vLLM**：两大开源推理引擎（RadixAttention 前缀缓存、continuous batching、speculative decoding 等）是绝大多数 RL rollout 的默认选择。
- **Slime**（THUDM）等：单控制器 + 训练/推理混合引擎的另一种轻量实现（MiniMax 的 Forge 也借鉴了 slime 风格的「把训练/rollout 流程写成显式控制逻辑」思想；见前一篇 VLA/WM 调研里 Rehearsal 的引用）。

### 8.1 2026 年的新前沿：让「训练-推理一致性」变成可量化工程

- **CIS（Calibrated Importance Sampling，arXiv:2609.32444）**：把 RLVR 的 train–inference mismatch 刻画成 logit 的加性位移 ε（log-odds 上），该分布对 token 置信度近似不变 → 采用**置信度感知截断**（大正位移在单一常数阈值截断，映射到随置信度收紧的 importance ratio 上限）。理论上把 exact IS 的无界二阶矩换成常数界（代价是截断偏差），在三个 MoE 模型、五个数学基准上均取得最高五基准均值。
- **IsoExec（arXiv:2612.27534）**：把模型的数值要求表达成**调度约束**（region + dtype/axis contracts：输出对 batching/sharding 等执行选择按位不变；显存 placement/pipelining 等「numerics-neutral」选择留给 runtime）；在 SkyRL、veRL、Slime 里集成，实现训练/推理**按位一致**，还带端到端延迟结果。
- **COPC（arXiv:2610.09597）**：异步 RL 中不止有「token 级策略失配」，**advantage 也会 stale**（来自 behavior-policy 续写）。给出双通道（policy weight + advantage estimation）偏差/方差分解，提出**联合参数化**（token-level ratio masking + advantage-side correction）→ 两通道强度要协调选，不能各自独立调。
- **Rollout Efficiency 综述（arXiv:2609.25463）**：把 rollout 效率按「system lever（训练框架 / pipeline 解耦 / 资源感知执行 / 调度与负载均衡 / partial & early-stop rollout / speculative decoding）」与「algorithmic lever（rollout selection / prompt filtering / 估计量正确性）」两类做 taxonomy，并指出当前工作大多只测一个 lever、五种不可比来源、缺跨 lever 指标。
- **Google 的相关公开动作**：Google Cloud 博客称在 GKE 上做了 Agent Substrate（标题为「1M RL sandboxes in 28s」，628 VMs / 11,800 vCPU / 55 TB 按需流式加载 36,840 个 SWE-RL 镜像）；Google Developers Blog（2026-11-16）介绍 TPU 上「bitwise-zero train–inference mismatch」的 on-policy RL。两篇都指向同一趋势：**沙箱与数值一致性正在变成一等公民**。

## 9. 横向对比：五家 + 开源

| 维度 | MiniMax（Forge V2 / M4） | DeepSeek（V3.2 / V4 / DSec） | Qwen（Qwen3.5 异步 RL） | Kimi（K2.5） | ByteDance Seed（Seed1.5 / veRL） |
|---|---|---|---|---|---|
| 公开规模 | 3T 参数 / 1M 上下文 / 万卡集群 / 日跑几十组 RL | V3.2 后训练 >10% 预训练算力；DSec 单集群数十万沙箱 | Qwen3.5-397B-A17B；MLPerf 56/64/1024 GPU 提交 | 100k 并发 agent 任务；H800 集群 | Seed-150B-MoE 消融；512 prompts×16 |
| RL 算法 | CISPO；MOPD；长度+轮数联合惩罚；FP4 recipe | GRPO（V3.2 稳定四件套）；V4 specialist GRPO + OPD | GRPO 族（Qwen3: 3,995 query-verifier 对）；Qwen3.5 异步 RL | token-level log-ratio 裁剪；MuonClip；Toggle；GRM | DAPO / VAPO / GRPO；Seed1.5 SRS |
| 训推布局 | 训推共卡 + Partial Rollout + Semi-Async（少量 Fast MegaEngine） | V3.2 同框架；V4 可抢占 rollout + OPD | 完全解耦训练-推理；自适应布局 DEP/TEP | 统一 agentic RL 环境；H800 16 PP + 16 EP + ZeRO-1 | 混合引擎 co-locate；SRS streaming；Ray single controller |
| Rollout 加速 | 预测式 P/D 调度；Fast MegaEngine（835/4550 tok/s）；Tree-MSA；前缀树 40× | WAL / OPD teacher 调度 / FP4 native | FP8 e2e、router replay、spec decode、multi-turn rollout locking | 100k 并发协程；partial rollout；MTP；prefix cache | SRS streaming、FP8 推理、TP/EP/SP + 自动 tuner |
| 训推一致性 | **bit-wise**（87.5/97.25/95.64） | 无偏 KL、Keep Routing、Keep Sampling Mask、off-policy seq mask | FP8 端到端 + router replay + 约束 staleness/skew | 保留全部 token logprob + mismatch correction | FP8 推理 + error-compensated range scaling |
| 权重同步 | Checkpoint Service + RDMA + delta 专家热切换（<10s） | V3.2 框架；3D-HybridEngine 系 | 全解耦 async，动态负载均衡 | in-flight / partial rollout | HybridFlow 3D-HybridEngine；ByteCheckpoint |
| 容错/可抢占 | iter 异步快照 + HBM holder 7s 恢复 + 备机池 + 备机贡献存储 | token 级 WAL + KV 恢复 + 沙箱快照 | 细粒度故障恢复 | 监控/调试工具（部分） | ByteCheckpoint 弹性训练 |
| 长上下文 | Tree-MSA + prefix tree + 1M 上下文 | 百万 token packing、metadata/per-token 拆分、DSec | 256k/397B 模型；CP | 256k；partial rollout | KARP + SP |
| 低精度 | FP4 QAT（E2M1）+ FP8 + stochastic rounding | MXFP4（MoE 专家 + indexer QK）、FP8 | FP8 端到端、FP4?（模型侧） | FP8-E4M3 激活压缩 | FP8 推理 |
| 沙箱/Agent | AFlow（40+ harness×任务、数百万沙箱） | DSec（FnCall/Container/microVM/fullVM） | 百万级 scaffolds + 环境 | Rollout Manager + 可插拔 Toolset/Judge；LLM Gateway | 环境+工具在 SRS 中 |

## 10. 关键点是什么（十条）

1. **先算「延迟预算」与「staleness 预算」，再谈吞吐**。rollout 不比 serving：目标是最小化 time-to-train。NVIDIA 的做法可复用：测 trainer step time + 单条 rollout 延迟 + 最大并发 → 反推 rollout 最晚何时完成；再画「per-GPU throughput vs rollout latency」曲线，在预算内选吞吐最高的布局（DEP vs TEP）。
2. **on-policy 不是 0/1，是一个有预算的连续量**。Windowed FIFO（W）、max staleness（NVIDIA 4 步）、SRS 的 α、AReaL/PipelineRL 的异步、Kimi 的 partial rollout 都是在「吞吐 vs 分布新鲜度」上显式选点；算法侧再配 TIS / token 级 clip / 离群 mask / 无偏 KL。
3. **训推一致性是独立的基础设施问题**，不要期待算法能兜住。可选项从强到弱：bit-wise（MiniMax / IsoExec）、router replay / keep routing / keep sampling mask（Qwen / DeepSeek）、mismatch-aware 重要性采样（CIS、COPC）、统计化 clip（Kimi）。
4. **权重同步与 reshard 是大头**。3D-HybridEngine 的 zero-redundancy reshard、NVIDIA `nccl_reshard`（21→2.5 s）、Checkpoint Service + RDMA + delta 压缩（<10 s 切 3T 专家）、HBM holder（7 s 恢复）、PipelineRL in-flight updates 都是把「同步」从关键路径上拿掉。
5. **前缀复用是「免费的」数量级加速**。MiniMax Prefix-Tree Merging 40×、Tree-MSA 1.77×、全局 L3 KV Cache Pool、96% prefix cache 命中的 agentic 多轮……实现要点：prefix tree + 稀疏注意力 mask 预编译 + 上下文并行按真实可见面积均衡 + 全局 KV 池 cost-aware 调度。
6. **MoE 是放大器也是放大器的问题**：训练/推理 EP 规模不同、路由不一致、专家负载偏斜。用 Keep Routing、Rollout-Driven EPLB（rollout 的逐 token 路由是最准的负载统计）、按需专家复制/热切换、EP all-to-all 与 1F1B overlap、FP4/FP8 专家量化。
7. **低精度训练要重新调优化器**。FP4/FP8 的量化格点会吞掉小更新 → 高精度 master 起训 + stochastic rounding；on-policy 下未采样词表的残差被 AdamW ε 过小放大 → 调大 ε；Muon 动量在异步/OPD 动态分布下要调小。MiniMax 的「5,000 行 lm_head 回退」案例说明这是**数值问题**，不是玄学。
8. **容错与可抢占必须当核心功能，不是加餐**。RL 比预训练更复杂：Trainer 与 rollout 对故障的容忍不同；长程轨迹已在沙箱里跑很久，重跑代价大。要：异步快照（回退 ≤1 iter）、HBM 常驻权重（7 s 恢复）、备机池不空转、token 级 WAL、沙箱暂停/恢复、按故障分级（偶发重启 vs 硬件换机）。
9. **Agentic RL 把 Infra 边界推到 CPU/沙箱侧**。100k 并发 agent 任务、30 步依赖调用、工具耗时预测、上下文 8k→30k、沙箱秒级创建与复用——需要一个生产级沙箱平台（DSec 的四种执行底座、AFlow 的 harness/gateway/服务抽象、GKE 的百万沙箱、ProRL Agent 的 Rollout-as-a-Service）与统一的 agent 网关（区分策略更新请求 vs 旁路请求、注入采样预算与轨迹 ID）。
10. **Algorithm–Infra 协同设计**：CISPO 的 sg 裁剪是为了 Semi-Async 下更稳；DAPO 的 clip-higher/dynamic sampling/token-level loss 都在优化「有效梯度/token」；VAPO 的 decoupled GAE、价值预训练是 critic 侧的 infra；MOPD 的 sampled-token 优势 + Staged Horizon Expansion 是大规模蒸馏的 infra 化；M4 的 FP4 低精度 recipe 与 CISPO 咬合。**没有普适算法，只有和系统约束对齐的算法**。

## 11. 如何做到大规模并行训练 RL：一份实施蓝图

### 11.1 四步扩容路线（按「先买什么」排序）

| 阶段 | 规模 | 关键改动 | 对应公开参照 |
|---|---|---|---|
| **P0 单机/共卡** | ≤8 GPU | trainer 与 rollout 共卡同一批 GPU；用 vLLM/SGLang 离线 rollout；简单 FSDP/DeepSpeed；同步 GRPO/PPO；先跑通正确性 | HybridFlow 3D-HybridEngine 原语；Seed1.5 hybrid engine |
| **P1 多机解耦** | 8–64 GPU | prefill/decode 拆分（disaggregated DEP）；prefix cache、spec decode；staleness 上限（≤ 数步）；windowed FIFO / partial rollout；异步 refit | NVIDIA Qwen3.5-397B 64 GPU recipe；Qwen3.5 全解耦；AReaL |
| **P2 百卡–千卡** | 64–1,024 | 训推混合（hybrid engine / 共卡+少量专用 rollout pool）；3D 并行（TP/PP/EP/CP）+ FSDP；zero-redundancy reshard；上下文并行；Rollout 调度器（预测式、P/D 热切换）；MoE EPLB；FP8/FP4；异步 + 有界 staleness | MiniMax Forge V1/V2；Qwen3.5; Kimi K2.5 infra；veRL；AReaL/PipelineRL |
| **P3 万卡** | 1,000–10,000+ | Semi-Async + Fast MegaEngine；Predictive Scheduling；Checkpoint Service + delta 专家热切换；bit-wise 训推一致；Tree-MSA/prefix tree；Rollout-Driven EPLB；可抢占备机池 + HBM holder + WAL；生产级沙箱平台（DSec/AFlow/GKE） | MiniMax Forge V2（万卡、3T、1M）；DeepSeek V4+DSec；Qwen3.5 百万级 scaffold |

### 11.2 一个可落地的 30/60/90 天计划（团队版）

**0–30 天（先量，再改）**
- 把 RL 循环的每个阶段打点：rollout 时间分布（p50/p90/p99）、prefill vs decode vs tool vs 调度、trainer step time、GPU 利用率、等待时间、prefix cache 命中率、refit 时间、每条轨迹 staleness、logprob mismatch 的均值/最大值、clip fraction、KL。
- 复刻 NVIDIA 的「延迟预算」：算 `max_inflight = (1 + max_staleness) × global_batch`，画吞吐-延迟曲线，决定一个可用的并发布局。
- 做法：用 verl / OpenRLHF / NeMo RL 之一，先把同步 GRPO 跑稳；用 DAPO 的 clip-higher、dynamic sampling、token-level loss、overlong shaping。

**30–60 天（解耦与状态管理）**
- 把 rollout 改为异步/部分 rollout：要么 HybridFlow 的 hybrid engine，要么 AReaL 式 interruptible rollout + staleness-aware PPO，要么 PipelineRL 的 in-flight weight update。
- 接入 prefix tree / prefix cache（多轮场景优先）；建立全局 KV 池或 L3 缓存；对 long context 用 CP + 序列打包 + mask 预编译。
- 搭「可抢占」容错：iter 级异步 checkpoint；rollout 侧 WAL / KV 保存；小规模沙箱化（用现成的 DSec/AFlow 思路）。

**60–90 天（上规模与一致性）**
- 训推一致性工程：先测（同权重、同 prefix、同采样参数下的 logprob 差），再选路——bit-wise（iSoExec/自研调度约束）或 router replay + keep sampling mask 或 CIS 类重要性修正。
- MoE：EPLB（用 rollout 路由）、keep routing、专家热切换（delta + RDMA）。
- 低精度：FP8 优先（成熟）、FP4 试（QAT、stochastic rounding、master 起训、优化器 ε/动量重调）。
- 把 Agent/沙箱层产品化：网关 + session 表 + 预测器 + 并发限流；按「策略更新请求 vs 旁路请求」分类；把 rollout 与训练生命周期解耦（抢占时只杀 GPU 作业，不杀沙箱）。

### 11.3 算力与并发的心算（基于公开数字）

- M1（456B MoE）一整轮 RL：**512×H800 × 3 周**（$534,700 租金）。
- Qwen3.5-397B GRPO / MLPerf：**56 GPU 28.47 min；64 GPU 24.82 min；1024 GPU 有另一个点**；**512 条轨迹/步**；staleness ≤4 步 → 在途 ≤2,560 条；64 GPU rollout ~140 s，refit 2.5 s（~4% step）。
- M4：**万卡级、3T 参数、1M 上下文**；MOPD 可能同时 **40+ expert** 打分；**3T 权重切换 <10 s**；MOPD 的专家-学生 logprob gap 收敛到 −0.048；Staged Horizon expansion 以 **<40%** 算力接近/超过全长老师。
- 「能省多少」的公开收益：Prefix-Tree Merging **40×**；Tree-MSA 1.77×；预测式调度 +51%/+13%；Semi-Async 长尾 −60% / 端到端 1.2–1.3×；EPLB +15% train / +18% decode / +6% prefill；refit −88%；SRS & async AReaL up to 2.77×；PipelineRL ~2×；HybridFlow 1.53–20.57×；Qwen3.5 async 3–5×；DAPO 50% training steps；VAPO 60% DAPO steps；MOPD 97% tokens→grad；SHE <40% compute。**这些收益不可叠加**（共享瓶颈），要像 Rollout Efficiency 综述说的那样做 cross-lever 测量。

### 11.4 常见坑（按代价排序）

1. **只盯 tokens/s 不看 time-to-train**：decode 快但 trainer 等轨迹 → 白买卡（NVIDIA 指出 decode 占 rollout 一半以上）。
2. **训练/推理 logprob 不一致**：小差异累积成策略漂移/熵崩；DeepSeek 的无偏 KL 与 Sampling Mask、Kimi 的 log-ratio 截断、MiniMax 的 bit-wise alignment 都是血泪。
3. **MoE 路由漂移**：同权重同 token 路由不同 → 活跃参数子空间突变。
4. **低精度 RL 的「小更新死区」**：FP4 格点 + 小 lr；AdamW ε 太小放大未采样词残差；Muon 动量过大过冲。
5. **长尾阻塞**：同步 rollout 的末尾空转；partial rollout 的 FIFO 头阻塞；跨多轮轨迹 off-policy 累积。
6. **前缀重复计算**：多轮 agent 的 96% prefix cache 命中是「如果不做 prefix cache 就白算」的量级。
7. **抢占把长程轨迹杀掉**：没有 WAL/沙箱快照/权重 holder，重启代价极大；**重生成未完成请求还会引入 length bias**（DeepSeek 明确警告）。
8. **存储/显存层级没打通**：Checkpoint、权重、KV、优化器状态、沙箱镜像 四套存储各自为政 → 切换/恢复慢；要像 MiniMax 那样「多级存储 + 格式转换统一到 Checkpoint Service」。
9. **没有 per-request 预算/会话表** → 无法做预测式调度；只做「被动在线服务式」P/D 切换。
10. **奖励不可验证 / 被 hack**：大模型公司都在往 GRM + rubric + 多 judge + 可执行 verifier 走，并用 RL 训练 reward 模型本身（Reward-R1、DeepSeek V4 的 generative reward model）。

## 12. 2026 的新趋势与未解决问题

- **从「训模型」到「训系统」**：MiniMax M2.7 让模型自主 triage 失败的训练 run、改自己的 scaffold（self-evolution）；M4 的 MOPD 已经是「多 expert 合入」这一新 infra 问题；未来 infra 与算法的边界更模糊。
- **Agentic 环境的「规模化」**：DSec 数十万沙箱、AFlow 数百万沙箱、Kimi 100k 并发任务、Google GKE 1M 沙箱 28 s —— 环境供给正在成为 RL scaling 的独立支柱；环境质量/任务真实性开始比「prompt 数量」更决定上限（Qwen3.5 明确说要提高 RL 环境的难度与泛化性）。
- **一致性从「修」到「约束」**：IsoExec 把 bit-wise 做成 region contract + 调度约束；CIS/COPC 在概率层面修正；未来的 RL 框架可能默认带「数值契约」。
- **异步与 staleness 理论化**：COPC 指出 advantage 也会 stale；Rollout Efficiency 综述指出评测不可比 → 需要跨 lever 指标与最小报告清单。
- **低精度 RL Scaling**：M4 的 FP4 recipe、DeepSeek V4 的 MXFP4 QAT —— 4-bit 训练/rollout 会成为默认选项，但需要重调优化器与数学修正。
- **仍缺公开答案**：OpenAI、Anthropic 等闭源前沿实验室基本不公开 RL infra 细节（只能看到算力投入 / 安全评估 / 硬件采购等外围信息）；「1M 上下文 + 100k 并发 agent + 万卡 + FP4」的很多具体读数仍是厂商自报，缺乏第三方复现；staged horizon、MOPD 等的 scaling law 还需更多公开数据。

## 13. 四问总表（系统/方法/参考）

> 同 §0 的读法：每条给出 **① 解决什么问题 → ② 问题的价值 → ③ 为什么能解决 → ④ 怎么解决**。

**CISPO** · [arXiv:2506.13585](https://arxiv.org/abs/2506.13585)：① 解决什么问题：GRPO/PPO 类重要性比裁剪在大规模、异步、长轨迹的 RL 中易不稳定且效率不高。② 问题的价值：如果裁剪更稳，就能用它把 3T/万卡规模的 RL 跑起来（M1、M4 的 Default 算法）。③ 为什么能解决：只对 IS 权重做单侧裁剪并截断梯度，让它只缩放策略梯度而不改变梯度方向；按组总 token 归一化使长轨迹等权——这两点降低了「离群重要性权重」对更新的污染。④ 怎么解决：`J = E[1/Σ|y_i| Σ_i Σ_t sg(min(r_{i,t}, c)) A_{i,t} log π_θ]`；M2 版 `clip(r, 0, 1+ε_high^IS)`。

**Forge V1（MiniMax 的 Agent RL 框架）** · [官方博客](https://www.minimax.cn/blog/forge-scalable-agent-rl)：① 解决什么问题：Agent RL 的「系统吞吐 / 训练稳定性 / Agent 灵活性」三角拉扯（100k 脚手架、200k 上下文、长短轨迹极端发散）。② 问题的价值：让任意黑盒/白盒 Agent 不改代码就能被大规模 RL 训练，是 M2.5 能力的基础。③ 为什么能解决：把 Agent 与训练解耦到 Gateway+Data Pool 的中间层；Windowed FIFO 折中吞吐与分布一致性；前缀树合并消除多轮冗余。④ 怎么解决：三段式（Agent / Middleware / Training-Inference）；Windowed FIFO `W=0.3N`；Prefix-Tree Merging + Magi Attention（40×）；全局 L3 KV Cache；MTP 投机解码；CISPO。

**Forge V2（M4 的 Agent RL 系统）** · [官方博客](https://www.minimax.cn/blog/forge-v2)：① 解决什么问题：3T 参数、1M 上下文、万卡集群下每天几十组 RL/MOPD 实验的稳定性/正确性/吞吐。② 问题的价值：把「万卡 RL」从 demo 做成常态化产能。③ 为什么能解决：RL rollout 是封闭可预测系统 → 预测式调度；共卡+部分异步；训推同源 kernel 做 bit-wise 对齐；统一的存储/权重服务与容错。④ 怎么解决：Predictive Rollout Scheduling（+51%/+13%，5–10s P/D 热切换）；Semi-Async + Fast MegaEngine（−60% 长尾）；Checkpoint Service + delta 专家热切换（<10s）；bit-wise alignment（87.5/97.25/95.64）；Tree-MSA（1.77×）；Rollout-Driven EPLB；DSpark+RAR；Shared Vision Encoder；AFlow。

**MiniMax-M1** · [arXiv:2506.13585](https://arxiv.org/abs/2506.13585)：① 解决什么问题：长思考（40K/80K token）的 RL 训练成本和长上下文推理成本太高。② 问题的价值：以 512×H800、3 周、$534,700 完成一轮大规模 RL，证明「长思考 RL」可负担。③ 为什么能解决：Lightning Attention 混合架构在长序列上 FLOPs 大降（100K 生成时约为 R1 的 25% FLOPs），CISPO 再省 RL 侧；对训练/推理 kernel 的精度失配做了针对性修复。④ 怎么解决： Lightning Attention 混合注意力；CISPO；多样数据（含 SWE 沙箱、SynLogic 41 类逻辑题、GRM 评分）；40K→80K budget 训练。

**MiniMax-M2 系列** · [arXiv:2605.26494](https://arxiv.org/abs/2605.26494)：① 解决什么问题：Agentic 部署需要「小激活、长上下文、能干活」的模型。② 问题的价值：229.9B total/9.8B active、192K 上下文、256 experts，把 agentic coding / search / office 做到前沿附近。③ 为什么能解决：agent 驱动的数据管线（可执行工作区+artifact 对齐奖励）+ Forge agent-native RL 系统（windowed FIFO、prefix-tree、推理 co-design）+ 自进化 scaffold。④ 怎么解决：Forge + CISPO + 多 rubric GRM + 长上下文推理优化；M2.7 自主调试训练 run、改 scaffold。

**MOPD（Multi-Teacher On-Policy Distillation）** · [官方博客](https://www.minimax.cn/blog/m4-rl-mopd)：① 解决什么问题：多个领域 expert 的 RL 混训会互相干扰、迭代节奏难同步，怎么合回一个模型？② 问题的价值：让「专家并行训 + 滚动合入」成为可持续的 post-training 生产线（28 个 expert 合入 M4）。③ 为什么能解决：student on-policy rollout + 冻结 expert 在相同前缀上给逐 token 稠密监督；不必算全词表 logits、不必 reward；staged horizon 避免长上下文 context drift。④ 怎么解决：CISPO 目标 + advantage 换成 clipped 的 `logπ_E − logπ_roll`；只在 sampled token 上算；按 teacher index 批处理；32K→64K/128K 扩窗（<40% 算力追平专家）。

**Reasoning Effort 的长度+轮数联合惩罚** · [官方博客](https://www.minimax.cn/blog/m4-rl-mopd)：① 解决什么问题：只惩罚思考 token 会让模型把单轮思考截碎、靠多轮 tool call 补，轨迹碎片化、总时长没降。② 问题的价值：让模型在 low→max 五档间真正按 cost/quality 调节。③ 为什么能解决：把「思考长度 ℓ」与「交互轮数 n」在同题同档子组内相对低分位基线联合惩罚，扣分上限不超过正负样本奖励差 → 不破坏排序。④ 怎么解决：`r_eff = −min(C_max, k(b)·([ℓ−q_ℓ]_+/L_norm + γ[n−q_n]_+/N_norm))`；DeepSWE v1.1 以约 80% 总输出长度取得更高通过率。

**Staged Horizon Expansion（MOPD 长上下文扩窗）** · [官方博客](https://www.minimax.cn/blog/m4-rl-mopd)：① 解决什么问题：192K/512K 长上下文 expert 直接全长 MOPD 慢、且早期偏差在长轨迹中累积成 context drift。② 问题的价值：把长上下文合入的算力降到 <40% 而性能不降。③ 为什么能解决：OPD 每 token 都有稠密监督，短前缀足以对齐主要条件分布；前段对齐后，扩窗尾段不易跑偏。④ 怎么解决：32K 前缀 → 64K/128K 扩窗；10–15% 卡时追平 >80% 差距、<40% 算力追平/超过全长专家。

**M4 的 FP4/低精度 RL recipe** · [官方博客](https://www.minimax.cn/blog/m4-rl-mopd)：① 解决什么问题：3T 模型 FP4 训练/rollout 时，小学习率下的单步更新会被 FP4 量化格点吞掉（前几十步不涨分）。② 问题的价值：与线上 FP4 推理一致、吃满硬件，同时保住 RL 收敛。③ 为什么能解决：用高精度 SFT master 保留亚格点余量；stochastic rounding 把微小更新在期望上无偏地同步给 rollout；修正 AdamW ε 与 Muon 动量避免 on-policy 残差放大/过冲。④ 怎么解决：FP4 专家权重 + FP8 其他、MXFP4/FP8 QAT、FP32 master→FP4→反量化 FP8 计算（STE）；ε 1e-15→1e-7；Muon β 0.95→0.80；5,000 行 lm_head 回退案例。

**DeepSeek-V3.2 的 GRPO 稳定四件套** · [arXiv:2512.02556](https://arxiv.org/abs/2512.02556)：① 解决什么问题：RL 规模化计算预算（>10% 预训练）时，off-policy 与训练-推理差异造成的训练失稳。② 问题的价值：让 GRPO 在长时、大 batch、混合域下「thousands of steps」稳定运行。③ 为什么能解决：无偏 KL 消掉系统估计误差；只 mask 高分歧负序列保住「从错误中学习」；Keep Routing 消掉 MoE 路由不一致；Keep Sampling Mask 让 argmax/动作空间一致。④ 怎么解决：上述四个 mask/estimator 作用于 GRPO loss；mixed RL（reasoning+agent+alignment）+ 6 个领域 specialist 蒸馏。

**DeepSeek-V4 后训练基础设施** · [arXiv:2606.19348](https://arxiv.org/abs/2606.19348)：① 解决什么问题：V4 的 FP4、1M 上下文、>10 teacher 的 full-vocab OPD、多百万 token 的 RL 数据与可抢占集群。② 问题的价值：让「超大模型 + 百万上下文 + 多 teacher 蒸馏」的 RL 迭代可行。③ 为什么能解决：FP4/FP8 QAT 与 native FP4 rollout 统一精度；teacher hidden 缓存+按 teacher 排序避免全词表 logits；token 级 WAL 可恢复且避免 length bias；metadata/per-token 拆分让 1M 序列可 shuffle/packing。④ 怎么解决：FP4 QAT、OPD teacher scheduling+TileLang KL、WAL rollout、百万上下文 RL 数据装载、DSec 沙箱（见下）。

**DSec（DeepSeek Elastic Compute）** · [arXiv:2609.22978](https://arxiv.org/abs/2609.22978)：① 解决什么问题：Agentic RL 需要数十万「瞬态、有状态、异构、大镜像」的沙箱，普通容器/虚机服务不够。② 问题的价值：让 V3.2→V4.1 的 agentic RL/评测有生产级环境底座（单集群数十万实例）。③ 为什么能解决：统一 SDK 屏蔽 FnCall/Container/microVM/fullVM；3FS+EROFS/overlaybd 按需分层加载；内存/CPU 的密度优化；全局有序轨迹日志支持抢占恢复与确定性重放。④ 怎么解决：三 Rust 组件（Apiserver/Edge/Watcher）+ libdsec；四种底座；3FS-backed EROFS layers；overlaybd；trajectory log + `pack_diff`；与 RL 框架协同（agent loop 与 GPU 训练作业解耦、沙箱暂停/恢复）。

**Qwen3 的 Reasoning RL 配方** · [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)：① 解决什么问题：Long-CoT 的 RL 不稳定 / 步数多；怎么把 reasoning 能力稳定拉起来。② 问题的价值：Qwen3-235B-A22B 在 170 个 RL step 内 AIME'24 70.1→85.1，无人工调参。③ 为什么能解决：3,995 条经过四准则筛选的 query-verifier 对 + GRPO；大 batch、高 rollout 数、off-policy 提样本效率，熵稳定控制保探索。④ 怎么解决：Long-CoT 冷启动 → Reasoning RL（GRPO）→ Thinking Mode Fusion → General RL（20+ 任务，三类 reward）→ 强到弱蒸馏（1/10 GPU 小时）。

**Qwen3.5 的完全解耦异步 RL 框架** · [官方博客](https://www.alibabacloud.com/blog/qwen3-5-towards-native-multimodal-agents_602894)：① 解决什么问题：多模态、多轮 agent、百万级 scaffold 的 RL 中，训练-推理耦合导致利用率低、负载不均、故障恢复难、梯度 staleness 与数据偏斜。② 问题的价值：把端到端训练速度提升 3–5×，支撑 Qwen3.5 的「环境规模 scaling」。③ 为什么能解决：训练与推理完全解耦 → 可独立扩缩、动态负载均衡、细粒度容错；FP8 端到端 + router replay + spec decode + multi-turn rollout locking 保吞吐与一致性；系统-算法协同约束 staleness/skew。④ 怎么解决：fully disaggregated training-inference、FP8 e2e、rollout router replay、speculative decoding、multi-turn rollout locking、百万级 agent scaffold 支持。

**Kimi K2.5 Unified Agentic RL Environment** · [arXiv:2602.02276](https://arxiv.org/abs/2602.02276)：① 解决什么问题：多轮、多工具、多模态的 Agent RL 缺统一环境接口与可扩展的采样编排。② 问题的价值：让 100,000 并发 agent 任务在 RL 中稳定运行（含 PARL、Agent-as-Judge）。③ 为什么能解决：Gym-like 接口 + 可插拔 Toolset/Judge；任务=异步协程、可递归触发子任务；Rollout Manager 做 partial rollout、池化沙箱与工具；token-in/token-out + 全量 logprob 做 mismatch correction。④ 怎么解决：上述环境层 + LLM Gateway + 监控/调试工具 + H800 16 PP / 16 EP / ZeRO-1 + interleaved 1F1B + MuonClip + token-level log-ratio 裁剪 + Toggle。

**Seed1.5-Thinking 的 Streaming Rollout System（SRS）** · [arXiv:2504.13914](https://arxiv.org/abs/2504.13914)：① 解决什么问题：Long-CoT 生成长度差异巨大导致 straggler、GPU 空闲。② 问题的价值：保持高利用率和「可控的 on/off-policy 比例」；支撑 Seed1.5-Thinking 的大规模 RL。③ 为什么能解决：把模型演进与运行时执行解耦（版本快照异步续写 partial generation）；参数 α 显式控制 on-policy 比例；FP8 推理+三层并行+自动 tuner。④ 怎么解决：SRS streaming rollout（α）+ FP8 policy（误差补偿 range scaling）+ TP/EP/SP + kernel auto-tuner + KARP/FSDP/AutoTuner/ByteCheckpoint。

**DAPO** · [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)：① 解决什么问题：GRPO/PPO 在长 CoT 上熵塌缩、样本效率低、长度偏置、zero-gradient 浪费。② 问题的价值：用 Qwen2.5-32B 在 AIME24 上从近 0→50，只用 R1-Zero-Qwen-32B 一半训练步；开源了训练配方/数据。③ 为什么能解决：clip-higher 保探索；dynamic sampling 滤掉全对/全错组保有效梯度；token-level loss 让长 CoT 每 token 等权；overlong reward shaping 抑制超长。④ 怎么解决：verl 框架上四项修改；batch 512×16、mini-batch 512、lr 1e-6。

**VAPO** · [arXiv:2504.05118](https://arxiv.org/abs/2504.05118)：① 解决什么问题：Long-CoT 的 PPO 价值模型偏差大、序列长度异质、verifier 奖励稀疏。② 问题的价值：Qwen-32B AIME'24 60.4，只用了 DAPO 60% 步数。③ 为什么能解决：价值预训练 + decoupled GAE + 长度自适应 λ + clip-higher + token-level loss + 正样本 LM loss 分别对症。④ 怎么解决：RM 初始化 value 网络 50 步 warmup；value 用 λ=1，policy 用长度自适应 λ；ε_high=0.28；positive LM loss 权重 0.1；512×16 采样。

**HybridFlow / veRL** · [arXiv:2409.19256](https://arxiv.org/abs/2409.19256)：① 解决什么问题：RLHF/RLVR 的多样算法 × 多样并行（TP/PP/DP/ZeRO）导致系统难写、难复用、吞吐低。② 问题的价值：单一控制器 + SPMD 的编程模型，成为 DAPO/Seed1.5 等实验的底座。③ 为什么能解决：3D-HybridEngine 让训练与生成在同一批 GPU 上零冗余地 reshard；Auto Device Mapping 自动找放置；层次化 API 把算法与并行解耦。④ 怎么解决：single controller + worker group；3D 并行组重排（`d_g = pt/(p_g t_g)`）；all-gather + repartition；实测 1.53–20.57×，70B 平均 9.64×。

**AReaL** · [arXiv:2505.24298](https://arxiv.org/abs/2505.24298)：① 解决什么问题：同步 RL 中生成与训练串行、GPU 利用率低；异步又引入 staleness。② 问题的价值：同 GPU 数最多 2.77× 训练加速，性能不降。③ 为什么能解决：完全解耦的四个组件 + interruptible rollout workers + staleness-enhanced PPO/decoupled PPO；按 workload 平衡 rollout/trainer 控制数据 staleness。④ 怎么解决：Rollout Worker（generate/update_weights，中断后重算 KV 再续 decode）+ Reward Service + Trainer + Rollout Controller；replay buffer 数据只用一次。

**PipelineRL** · [arXiv:2509.19128](https://arxiv.org/abs/2509.19128)：① 解决什么问题：长序列生成时，同步 RL 的末尾等待与 batch 中短样本的空闲。② 问题的价值：128×H100 上约 2× 更快，同时数据高度 on-policy。③ 为什么能解决：并发异步数据生成 + 新颖的 **in-flight weight update**（不打断正在生成的序列就能换权重）+ 有界 staleness 配置。④ 怎么解决：pipeline 化生产/训练；在生成过程中把新权重送入引擎并保持 KV；用吞吐模型（固定 max lag）估算加速。

**OpenRLHF** · [arXiv:2405.11143](https://arxiv.org/abs/2405.11143)：① 解决什么问题：开源 RLHF 复现难、框架对多种并行与推理后端耦合。② 问题的价值：把 Ray + vLLM/SGLang + DeepSpeed/ZeRO + ring-attention 组合成可用的开源 RLHF 框架，降低复现门槛。③ 为什么能解决：调度/生成/训练分区和可插拔推理引擎；远端 reward 与经验回放。④ 怎么解决：Ray 调度 actor、critic、reward、reference 与 vLLM/SGLang workers；DeepSpeed ZeRO-3 训练；ring-attention 做长序列。

**NVIDIA NeMo RL + TensorRT-LLM（含 MLPerf v6.1 Qwen3.5-397B GRPO）** · [NVIDIA 技术博客](https://developer.nvidia.com/blog/nvidia-tensorrt-llm-delivers-fastest-mlperf-v6-1-rl-training-on-nvidia-vera-rubin/)：① 解决什么问题：大规模 GRPO 的 rollout 延迟/吞吐瓶颈、trainer 与 rollout 权重 refit 开销、长上下文 GDN 层 host 瓶颈。② 问题的价值：Vera Rubin 上 56 GPU 28.47 min / 64 GPU 24.82 min / 1024 GPU 提交；把 RL rollout 当作「不同于在线 serving」的优化问题。③ 为什么能解决：latency-budget 选布局（DEP/TEP）；in-flight weight update；nccl_reshard 只传自己负责的专家；piecewise CUDA graph；GDN kernel 融合；attention DP host 同步合并。④ 怎么解决：512 轨迹/步、staleness ≤4、prefill/decode 独立 sizing、refit 21→2.5 s（−88%）、各项 kernel 优化（16–24%）。

**ProRL Agent（Rollout-as-a-Service）** · [arXiv:2603.18815](https://arxiv.org/abs/2603.18815)：① 解决什么问题：agentic RL 的 rollout 编排与训练循环耦合，环境/任务切换工程开销大。② 问题的价值：把 rollout 生命周期做成独立 API 服务（已在 NVIDIA NeMo Gym 集成），支持 SWE/数学/STEM/编码等多域 RL。③ 为什么能解决：标准化沙箱环境（rootless HPC 容器）、三阶段 rollout pipeline、token-in/token-out、可中断 job、LLM backend 管理。④ 怎么解决：ProRL Agent Server + 可扩展沙箱 + 与 RL trainer 解耦连接。

**CIS（Calibrated Importance Sampling）** · [arXiv:2609.32444](https://arxiv.org/abs/2609.32444)：① 解决什么问题：RLVR 的 rollout 引擎与训练引擎对同一 token 概率不同（train–inference mismatch）。② 问题的价值：不靠「让两套引擎一模一样」，而是用校正的重要性采样提高稳定性/性能（三个 MoE 模型、五个数学基准最高均值）。③ 为什么能解决：把 mismatch 刻画为 log-odds 上的加性位移，其分布对 token 置信度近似不变 → 置信度感知截断（大正位移单阈值截断 → importance ratio 上限随置信度收紧）；理论把无界二阶矩换成常数界。④ 怎么解决：logit perturbation → log-odds displacement → CIS 校正（算法式）+ 偏差由截断超额控制的证明。

**IsoExec** · [arXiv:2612.27534](https://arxiv.org/abs/2612.27534)：① 解决什么问题：即便同权重/同前缀/同采样，训练与推理 runtime 仍算出不同 log-prob（batching/sharding/量化/reduction 顺序）。② 问题的价值：把「按位一致」从口号变成可执行的系统属性，可集成 SkyRL/veRL/Slime。③ 为什么能解决：把数值要求表达为 region 的 dtype/axis contracts，让任何满足 contract 的 compute schedule 输出 bit 相同；placement/pipeline 等 numerics-neutral 的选择留给 runtime。④ 怎么解决：region 划分 + contract 检查/调度选择 + kernel lowering/PTX 检查；两个 stage 的 realization & verification；跨硬件内核。

**COPC** · [arXiv:2610.09597](https://arxiv.org/abs/2610.09597)：① 解决什么问题：异步 RL 里不只有 token-level policy mismatch，advantage 估计也继承自 behavior policy 的续写（advantage staleness）；只修正 policy 侧不够。② 问题的价值：让 asynchrony 的收益不被偏差/方差吃掉；给出两通道偏差/方差分解。③ 为什么能解决：policy-weight 与 advantage-estimation 两通道的误差**非可分离耦合**（交互产生乘性偏差、平方权放大 uncertainty）→ 需联合参数化。④ 怎么解决：COPC = token-level ratio masking + advantage-side correction（两通道联合调参）的 actor-critic 方法。

**Rollout Efficiency 综述** · [arXiv:2609.25463](https://arxiv.org/abs/2609.25463)：① 解决什么问题：RL rollout 成为推理模型的主要成本，但相关方法分散、指标不可比。② 问题的价值：提供系统化 taxonomy（6 类 system lever + 3 类 algorithmic lever）与「最小报告清单/跨 lever 指标」，避免各自只测一个 lever。③ 为什么能解决：按瓶颈/机制归类能在统一框架里看互补与冲突。④ 怎么解决：综述 200+ 文献并给 taxonomy、跨 lever composability 分析、五类不可比来源、诊断协议。

**Google TPU bitwise-zero mismatch / GKE Agent Substrate**（两条 L1 记录，未取得正文）：① 解决什么问题：TPU 上 RL 的 train–inference 数值零差异；以及大规模 RL 沙箱的供给。② 问题的价值：官方（2026-11-16）称实现 bitwise-zero mismatch 的 on-policy RL；GKE 博客称「1M RL sandboxes in 28s」。③ 为什么能解决：前者靠「同策略生成与评估」的确定性约束；后者靠 GKE + microVM/gVisor 的持久状态与按需镜像流。④ 怎么解决：未取得全文，细节待补（只作趋势引用）。

**DeepSeek-R1 / Qwen3 / V3.2 / V4 的谱系**：（背景）R1 证明纯 RL 可以激发推理能力（GRPO + 规则奖励）；Qwen3 把 thinking / non-thinking 融合进 RL 后训练；V3.2 把 GRPO 规模化到 >10% 预训练算力并给出稳定四件套；V4 则用 OPD 替代 mixed RL 并叠加 FP4/百万上下文/DSec。四者共享同一条 L1 逻辑：**只要 reward 可验证、且系统能把 rollout→训练闭环的无偏性与吞吐顶住，RL 就能持续把算力换成能力**。

## 14. 参考与材料

- **MiniMax**：[Forge V1（2026-02-12）](https://www.minimax.cn/blog/forge-scalable-agent-rl) · [Forge V2.0（2026-12-04）](https://www.minimax.cn/blog/forge-v2) · [M4 的 RL 与 MOPD（2026-12-16）](https://www.minimax.cn/blog/m4-rl-mopd) · [MiniMax-M1, arXiv:2506.13585](https://arxiv.org/abs/2506.13585) · [MiniMax-M2 Series, arXiv:2605.26494](https://arxiv.org/abs/2605.26494)
- **DeepSeek**：[DeepSeek-V3.2, arXiv:2512.02556](https://arxiv.org/abs/2512.02556) · [DeepSeek-V4, arXiv:2606.19348](https://arxiv.org/abs/2606.19348) · [DSec, arXiv:2609.22978](https://arxiv.org/abs/2609.22978)
- **Qwen**：[Qwen3, arXiv:2505.09388](https://arxiv.org/abs/2505.09388) · [Qwen3.5: Towards Native Multimodal Agents](https://www.alibabacloud.com/blog/qwen3-5-towards-native-multimodal-agents_602894) · [NVIDIA: TensorRT LLM for RL — MLPerf v6.1 Qwen3.5 397B GRPO](https://developer.nvidia.com/blog/nvidia-tensorrt-llm-delivers-fastest-mlperf-v6-1-rl-training-on-nvidia-vera-rubin/)
- **Kimi**：[Kimi K2.5, arXiv:2602.02276](https://arxiv.org/abs/2602.02276) · [Kimi K2, arXiv:2507.20534](https://arxiv.org/abs/2507.20534)
- **ByteDance Seed**：[Seed1.5-Thinking, arXiv:2504.13914](https://arxiv.org/abs/2504.13914) · [DAPO, arXiv:2503.14476](https://arxiv.org/abs/2503.14476) · [VAPO, arXiv:2504.05118](https://arxiv.org/abs/2504.05118) · [HybridFlow, arXiv:2409.19256](https://arxiv.org/abs/2409.19256) · [Seed1.8 model card, arXiv:2603.20633](https://arxiv.org/abs/2603.20633) · Seed2.0 model card, arXiv:2607.00248
- **开源/系统**：[AReaL, arXiv:2505.24298](https://arxiv.org/abs/2505.24298) · [PipelineRL, arXiv:2509.19128](https://arxiv.org/abs/2509.19128) · [OpenRLHF, arXiv:2405.11143](https://arxiv.org/abs/2405.11143) · [ProRL Agent, arXiv:2603.18815](https://arxiv.org/abs/2603.18815)
- **2026 新论文**：[CIS, arXiv:2609.32444](https://arxiv.org/abs/2609.32444) · [IsoExec, arXiv:2612.27534](https://arxiv.org/abs/2612.27534) · [COPC, arXiv:2610.09597](https://arxiv.org/abs/2610.09597) · [Rollout Efficiency 综述, arXiv:2609.25463](https://arxiv.org/abs/2609.25463)
- **Google（L1，只取标题/摘要）**：[TPU bitwise-zero train–inference mismatch](https://developers.googleblog.com/en/unlocking-stable-on-policy-rl-on-tpu-with-bitwise-zero-traininference-mismatch) · [Scaling Agent Substrate on GKE: 1M RL sandboxes in 28s](https://cloud.google.com/blog/topics/ai-infrastructure/scaling-agent-substrate-on-gke-1m-rl-sandboxes-in-28s)
- **本地底稿**：`G:\ticket\auto_docs\rl_infra_2026_12\`（sources/ 下为本次抓取的 HTML/TXT 原文；`README.md` 记录来源与数字核对）。
