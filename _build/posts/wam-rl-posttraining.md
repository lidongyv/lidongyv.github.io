---
title: "从 LLM 到 VLA/WAM：大规模 RL 的 Infra、后训练与世界模型闭环"
title_en: "From LLM to VLA/WAM: Large-Scale RL Infrastructure, Post-Training, and World-Model Closed Loops"
date: "2026-12-28"
summary: "RL 博客全文：Part I 是 VLA/WAM 的 RL 后训练与闭环（GigaBrain RAMP、VAMPO、EVA、CreFlow、WorldVLN、六类闭环、2026-12 的 9 篇精读）；Part II 是大模型公司的大规模 RL 与 Infra（MiniMax、DeepSeek、Qwen、Kimi、Seed、OpenAI、xAI、开源框架），以关键里程碑替代实施路线；§24 深挖 VLA/WAM × 世界模型的闭环 RL 与 Infra（RLinf、RLinf-VLA、WoVR、World-VLA-Loop、Scaling WM-RL），§25 为四问总表。"
summary_en: "The full RL blog: Part I covers RL post-training and closed loops for VLA/WAM; Part II covers large-scale LLM RL and infrastructure at MiniMax, DeepSeek, Qwen, Kimi, Seed, OpenAI, xAI, and open-source frameworks, with key milestones instead of a roadmap; section 24 is a deep dive into VLA/WAM x world-model closed-loop RL and infrastructure (RLinf, RLinf-VLA, WoVR, World-VLA-Loop, Scaling WM-RL), and section 25 is the four-question table."
tags: ["RL", "Infra", "后训练", "Agent", "VLA", "WAM", "世界模型", "闭环训练", "OpenAI", "xAI", "MiniMax", "DeepSeek", "Qwen", "Kimi"]
tags_en: ["RL", "Infrastructure", "Post-training", "Agent", "VLA", "WAM", "World Model", "Closed-loop", "OpenAI", "xAI", "MiniMax", "DeepSeek", "Qwen", "Kimi"]
toc: "true"
---

> 阅读约定：每段代码前有 **输入/输出（物理意义）** 与 **变量表**；代码内用 `① ② ③` 标步骤，每步带「物理：…」注释；用到公式时给出公式 + 公式的物理意义。`[论文 §X]`=小节，`[代码 path]`=官方仓库文件；无源码的标「依论文重建」。

> **2026-12-28 合稿**：本页现在是一篇完整的 RL（Reinforcement Learning，强化学习）博客，不再有单独的 Infra（Infrastructure，基础设施）文章。**Part I（§§0–8）** 是 VLA（Vision-Language-Action，视觉-语言-动作）/WAM（World-Action Model，世界-动作模型）的 RL 后训练与闭环；**Part II（§§9–23）** 是 LLM（Large Language Model，大语言模型）公司的大规模 RL 与 Infra——MiniMax、DeepSeek、Qwen、Kimi、Seed、**OpenAI、xAI** 与开源框架；**§24** 深挖 VLA/WAM × 世界模型的闭环 RL 与 Infra；**§25** 是全文四问总表，**§26** 是参考。原「如何做大规模并行 RL」的实施路线已移除，改为 **§22 的关键里程碑**。

---

> **2026-12-27 更新**：新增 §8「最新 RL 训练在 VLA / Robotics」，并新增 9 篇 2026-12 的 wiki 精读：[RL Token 家族](/blog/method-wiki/rl-token.html)、[GigaBrain-R0](/blog/method-wiki/gigabrain-r0.html)、[PIVOT / TRFO](/blog/method-wiki/pivot.html)、[DAPC](/blog/method-wiki/dapc.html)、[Rehearsal](/blog/method-wiki/rehearsal.html)、[Scaling WM-RL](/blog/method-wiki/scale-wm-rl.html)、[Robotic Reward-R1](/blog/method-wiki/reward-r1.html)、[WEVO](/blog/method-wiki/wevo.html)、[Native-RUA](/blog/method-wiki/native-rua.html)。 本页已启用**侧边目录**（窄屏折叠在文首）；每篇 wiki 新增「30 秒速览」与「实现规格（复现清单）」表格。
> **四问读法（2026-12-28 起）**：本文每个方法 / 系统 / 参考文献先回答四问——**① 解决什么问题 → ② 问题的价值 → ③ 为什么能解决 → ④ 怎么解决**；**Part I 的 64 条在 §25.1–25.4，Part II 的公司实践、OpenAI/xAI 与具身 Infra 在 §25.5–25.6**。每个 wiki 页首同样有四问卡（详细的「为什么能解决 / 怎么解决」在 §3 公式、§4 代码、§5 实现规格）。
> **精读页**：[精读 · 论文与方法精读合集](/blog/tag/精读/)（独立标签页；当前 238 条：11 个阅读站/入口 + 227 个精读子页；新增精读页会自动汇总）。

## 0. TL;DR

**Part II（LLM RL 与 Infra）先看这五句：**

- 规模化 RL 的第一瓶颈是 **rollout 的吞吐、长尾和训练步时**，不是单 step 的梯度吞吐；infra 的核心组合是「训推同源/解耦 + 有界异步 + 预测式调度 + 高速权重同步 + 容错」。
- **MiniMax Forge V2** 是目前公开材料里最完整的万卡 Agent RL 样本：3T 参数、1M 上下文、动态 P/D（Prefill/Decode，预填充/解码）配比（比固定 +51%）、长尾专用引擎（长尾推理 −60%）、Checkpoint Service（3T 权重热切换 <10 s）、bit-wise 训推一致（87.50/97.25/95.64%）。
- **OpenAI** 公开的重点是「RL on CoT / agentic RL + 离线训练世界」：o1/GPT-5/GPT-6 用 RL 训练推理与 computer use；所有前沿 RL run 都在 offline world 里，配 microVM、网络隔离、Control Room 和 safety case。**xAI** 的重点是「预训练规模的 RL」：Colossus 200k GPU、Grok 4 的 6× 算力效率、Grok 4.5 数万 GB300 上跑数小时异步 agentic rollout。两者的训练器细节公开程度都低于 MiniMax。
- **环境、reward、数据飞轮就是 infra**：10 万级 agent scaffolds、10 万并发 agent 任务、单集群数十万沙箱、LLM-as-judge/GRM（Generative Reward Model，生成式奖励模型）/rubric、前代模型再生 SFT（Supervised Fine-Tuning，监督微调）数据——这些与 GPU 同样决定 RL 的有效产能。
- **具身是世界模型当环境，不是「另一个 LLM RL」**：WoVR / World-VLA-Loop / Scaling WM-RL 把 VLA 放进想象 rollout 里，用 KIR/PACE、SANS、任务×场景扩展来解决 WM 幻觉与分布漂移；§24 给出方案分类与 RLinf/RLinf-VLA 的 infra 数字。LLM RL 的调度/异步/环境/奖励经验可以迁移，但 **WM 的保真度本身就是模型的一部分**，不能拿「想象成功率」当真机能力。

**Part I（VLA/WAM 后训练）先看这五句：**

- VLA/WAM 的 SFT（Supervised Fine-Tuning，监督微调）有四个硬伤：**分布漂移**、**长程复合误差**、**执行性 gap**、**指令接地差**。RL 后训练针对它们，而不是「再多采点数据」。
- 奖励几乎不直接来自真机执行，而是五种代理：**世界模型价值 / IDM（Inverse Dynamics Model，逆动力学模型）动作平滑 / LTL（Linear Temporal Logic，线性时序逻辑）逻辑验证 / 专家潜距离 / 稀疏 episode 成功**。
- 算法两大族：**GRPO**（Group Relative Policy Optimization，组相对策略优化；组归一化优势、无 critic）与 **KL（Kullback–Leibler divergence，KL 散度）-RL 闭式解 → 加权 NLL（Negative Log-Likelihood，负对数似然）**（advantage-conditioned）。
- 闭环训练六类，其中三类有官方代码：FACT、DreamAvoid、τ0-WM。
- **2026-12 更新**：在线 RL 转向「冻结 VLA + 小 actor-critic」（GigaBrain-R0 5 任务均值 98.0% vs RL Token 90.0%）；flow VLA 的 RL 开始处理去噪步信用（DAPC）与无似然比的信任域（PIVOT/TRFO）；world-model RL 规模化（Rehearsal 62.3→87.4%；Scaling WM-RL 41.58→70.70%）；奖励模型可跨套件迁移（Robotic Reward-R1）；agentic 路线把动作写成可执行代码（Native-RUA）。详见 §8。

---

## 1. 为什么后训练

| 失败模式 | 现象 | 介入点 |
|---|---|---|
| 分布漂移 | 偏离演示后误差累积 | 用策略自己的状态采数据（DAgger/HILR） |
| 长程复合 | 单步像、多步崩 | 段级/子任务级奖励，或世界模型长程评分 |
| 执行性 gap | 未来像、动作抖/越限 | IDM 解码后按运动学约束给奖励（EVA） |
| 指令接地差 | 靠画面捷径 | 语言教练/视觉目标重标注（CoachSI） |

### 1.1 四个失败模式具体指什么（例子）

| 失败模式 | 核心 | 典型例子 | 常见后果 |
|---|---|---|---|
| **分布漂移** | 策略自己走出来的状态分布，和训练数据里的状态分布不一样 | 训练数据里杯子总在桌面中央、夹爪一开始就对准；部署时杯子偏了 2 cm、夹爪闭合晚了一点，机器人进入「杯子歪、快掉」这种演示数据里没出现过的状态，下一步动作更差 | 小偏差进入 OOD（Out-of-Distribution，分布外）状态；误差越滚越大 |
| **长程复合误差** | 单步误差小，但沿时间累积；长任务里最终成败又很难归因到前面某一步 | 任务分「抓杯 → 搬运 → 放到盘子」三段，每段 90% 成功，整体只有 0.9³≈73%；单看每一步都像专家，最后杯子却滑落或放偏 | 长任务成功率下降；稀疏终点奖励难做 credit assignment |
| **执行性 gap** | 预测/决策语义上对，但动作层执行不出来，或动作不满足运动学/动力学约束 | 模型预测「夹爪夹住杯子并稳稳放到盘子上」，画面也像对的；但动作块出现大幅度手腕翻转、关节速度超限或高频抖动，实际会把杯子碰倒或到不了目标 | 「未来像、动作抖、越限」：预测和可执行动作之间有 gap |
| **指令接地差** | 语言没有真正绑定到对象、属性或空间关系，策略靠画面捷径得分 | 训练集里「把红杯子放到左边盘子」总是红杯子在左、蓝杯子在右；模型学到「抓左边那个」。测试时红杯子放右边，模型抓了左边的蓝杯子 | 换对象、颜色、位置、顺序或说法就失败；看起来会做任务，其实没理解指令 |

用同一个任务把四者串起来：任务是「把红杯子放到左边盘子里」。

- **指令接地差**：任务还没开始就错了——模型抓到蓝杯子，因为它学的是「抓左边那个」；
- **执行性 gap**：它确实知道要抓红杯子，但预测的动作序列抖动或超出关节限位，手没有真正执行出想要的动作；
- **分布漂移**：动作大体正确，但初始位姿有一点偏移，夹爪错过了训练数据中的标准状态，之后越走越偏；
- **长程复合误差**：每一步都「差不多对」，但抓取、搬运、放置每个阶段都积累一点误差，到放置时杯子滑落或位置偏了。

对应到后训练方法：分布漂移用策略自己的状态采数据（[DAgger](/blog/method-wiki/dagger.html) / [HILR](/blog/method-wiki/hilr.html)）；长程复合用段级奖励、价值函数或世界模型长程评分（如 [Rehearsal](/blog/method-wiki/rehearsal.html)）；执行性 gap 用 IDM 解码加运动学约束奖励（[EVA](/blog/method-wiki/eva.html)）；指令接地差用语言教练/视觉目标重标注（[CoachSI](/blog/method-wiki/coachsi.html)）。

一句话记法：**分布漂移 = 没见过的状态；长程复合 = 一步错一点、多步崩；执行性 gap = 想对了但动作做不到；指令接地差 = 没听懂/没看对，做错对象或目标。**

---

## 2. 五个 RL 后训练方法

### 2.1 GigaBrain RAMP：KL-RL 闭式解 → 加权 NLL

> 精读（流程图 / 公式 / 代码 / 物理意义）：[方法精读 Wiki · GigaBrain RAMP](/blog/method-wiki/giga-brain.html)

**输入 / 输出（物理）**：输入=真机 episode（观测、本体、动作、指令、成功标签）+ 预训练 VLA + Wan2.2 世界模型；输出=会「看价值信号做动作」的策略，以及同步续训的世界模型。

**代码解读**

| 项 | 内容 |
|---|---|
| 物理意义 | 世界模型学「动作作用后世界怎么变」；价值头学「还剩多少步能成功」；策略学「在 I=1（这步更好）的条件下更像专家」。 |
| 为什么 | 真机奖励极稀疏，策略梯度方差大；KL-RL 闭式解可改写成两项 NLL，变成「带优势条件的模仿」，稳定且无需 critic。 |
| 出处 | 论文 §3.2.1–3.2.2（Eq.2/3/5/6/7/8）；**无官方代码，依论文重建**；谱系：RLHF（Reinforcement Learning from Human Feedback，基于人类反馈的强化学习）/DPO（Direct Preference Optimization，直接偏好优化） → RECAP（特例）。 |
| 优势与代价 | 优势：离线日志可用、无 critic；代价：依赖价值精度，β/γ/n/ε/α 未给。 |

**变量表**

| 变量 | 形状 | 物理意义 |
|---|---|---|
| `o_t` | `[3,H,W]` | t 时刻主视角 RGB |
| `p_t` | `[d]` | 本体（关节角/夹爪） |
| `a_t` | `[H_a,d_a]` | 动作块（H_a 步，d_a 维） |
| `l` | token ids | 语言指令 |
| `success` | bool | episode 是否成功（遥操作日志） |
| `z_t` | `[H′,W′,C′]` | 当前帧 VAE（Variational Autoencoder，变分自编码器）时空潜 |
| `z_future` | `[H′,W′,C′]` | 未来帧潜（`t+12/24/36/48`，仅训练） |
| `v_t` | 标量 | 价值≈负期望剩余步数 |
| `Ψ(·)` | 广播投影 | 把标量/低维向量复制到空间维（spatial tiling） |
| `s_t` | `[H′,W′,C′+1+d]` | 增强状态 `[z_t;Ψ(v_t);Ψ(p_t)]`（Eq.6） |
| `r_t` | 标量 | 稀疏奖励（Eq.5） |
| `A_t` | 标量 | n 步 TD 优势（Eq.8） |
| `I_t` | {0,1} | `1[A_t>ε]` 改进指示 |

**公式与物理意义**

- Eq.(5) `r_t = 0(成功终步) / −C_fail(失败终步) / −1(其余)`：**成功不罚、失败重罚、每多一步扣一分**——价值函数因此等价于「负的期望剩余步数」。
- Eq.(6) `s_t=[z_t;Ψ(v_t);Ψ(p_t)]`：**把「价值」和「本体」画成图**，与视觉潜拼在一起，让世界模型一次前向同时看到画面、进度与关节。
- Eq.(7) `L_WM=E‖W(s_future^τ,ε)−(s_future−ε)‖²`：流匹配学「从噪声到未来潜的速度场」。
- Eq.(8) `A_t=Σ_{k<n}γ^k r_{t+k}+γ^n v_{t+n}−v_t`：**这一步实得回报 + 未来价值 − 当前价值基线**；>0 表示比预期好。
- Eq.(3) `L=−logπ(a|o,z,l)−αlogπ(a|I,o,z,l)`：**正常模仿 + 在「更好」条件下的模仿**。

**代码（逐步物理注释）**

```python
# ── 输入：episode 字典；输出：一条 episode 的字段 ─────────────────
def sample_episode(D):
    """o [T,3,H,W]；p [T,d]；a [T,H_a,d_a]；l；success: bool。"""
    return {"o": o, "p": p, "a": a, "l": l, "success": success}   # ① 采样一条 episode

# ── 编码：图像 → 潜；② 把像素压成时空潜，下游只在潜空间算 ──────────
def encode(vae, img):                       # img [3,H,W] → [H′,W′,C′]
    return vae.encode(img).latent_dist.mode()             # 取分布众数，确定性

# ── 构造增强状态 s_t（Eq.6）────────────────────────────────────
def build_state(z_t, v_t, p_t, psi_v, psi_p):
    """z_t：画面；Ψ(v_t)：进度图；Ψ(p_t)：本体图。
    ③ 三者通道拼接，世界模型一次前向同时看到『看到什么、走到哪、关节在哪』。"""
    v_map = psi_v(v_t).view(1, h, w)     # 标量 → 单通道（spatial tiling）
    p_map = psi_p(p_t).view(d, h, w)     # 低维向量 → d 通道
    return cat([z_t, v_map, p_map], dim=0)               # [C′+1+d,H′,W′]

# ── 世界模型一步（Eq.7）────────────────────────────────────────
def world_model_step(W, vae, ep, tau):
    """④ 取当前帧与未来帧的潜；⑤ 加噪插值；⑥ 预测速度并回归到 z_future−ε。"""
    z_t = encode(vae, ep["o"][t])                        # 当前帧潜
    s_t = build_state(z_t, W.value(z_t), ep["p"][t], W.psi_v, W.psi_p)
    z_fut = encode(vae, ep["o"][t+i])                    # 未来帧潜（目标）
    eps = randn_like(z_fut)                              # 噪声 ε
    u = (1 - tau) * eps + tau * z_fut                    # 插值潜 u_τ
    return mse(W.flow(u, tau, s_t, ep["a"][t]), z_fut - eps)   # Eq.7

# ── 稀疏奖励（Eq.5）───────────────────────────────────────────
def sparse_reward(ep, C_fail):
    """⑦ 成功=0；失败=−C_fail；其余=−1（时间成本）。"""
    T = len(ep["a"]); r = [-1.0] * T
    r[T-1] = 0.0 if ep["success"] else -C_fail
    return r

# ── 优势（Eq.8）与二值化 ────────────────────────────────────────
def n_step_advantage(r, v, gamma, n):
    """⑧ 用 r 与价值 v 算优势：实得回报 + 未来价值 − 当前价值。"""
    T = len(r); A = [0.0] * T
    for t in range(T):
        k = min(n, T-1-t)
        A[t] = sum(gamma**i * r[t+i] for i in range(k)) \
               + gamma**k * v[min(t+k, T-1)] - v[t]
    return A

# ── 策略损失（Eq.3）───────────────────────────────────────────
def policy_loss(pi, ep, s_t, A, eps_thr, alpha):
    """⑨ 第一项无条件模仿；第二项在 I=1（更好）条件下模仿。
    I 是优势的二值化，作为额外条件 token。"""
    I = [1.0 if a > eps_thr else 0.0 for a in A]         # I_t
    loss = 0.0
    for t in range(len(A)):
        loss += -logp(pi, ep["a"][t], cond=(ep["o"][t], s_t[t], ep["l"])) \
                - alpha * logp(pi, ep["a"][t], cond=(ep["o"][t], s_t[t], ep["l"], I[t]))
    return loss
```

**HILR（Human-in-the-Loop Rollout）**：不是公式，是数据采集——策略跑、人接管、记录 `(obs, a, 是否干预)`、剔除切换边界伪影，然后用它做 Stage 4 联合续训（防优势坍缩）。

### 2.2 VAMPO：GRPO 训练视频去噪器（**官方代码**）

> 精读（流程图 / 公式 / 代码 / 物理意义）：[方法精读 Wiki · VAMPO](/blog/method-wiki/vampo.html)

**输入 / 输出（物理）**：输入=专家视频（SVD VAE 潜 `[B,F,C,H,W]`）+ SFT 后的视频预测器 VPM（Video Prediction Model，视频预测模型）；输出=后训练 VPM（动作侧冻结）。

**变量表**

| 变量 | 形状 | 物理意义 |
|---|---|---|
| `z0` | `[B,F,C,H,W]` | 初始噪声（F 帧未来） |
| `traj` | `[G,B,F,C,H,W]` | G 条「想象出的未来」 |
| `logp` | `[B,C]` | 首步 SDE（Stochastic Differential Equation，随机微分方程）的对数概率（策略梯度用） |
| `r` | `[B,G,F]` | 逐帧奖励：−L1+cosine |
| `adv` | `[B,G,F]` | 组归一化优势 |

**公式与物理意义**

- 采样（ancestral）：`x_{k+1}=x_k+derivative·dt+noise·σ_up`——**确定漂移 + 随机注入**；σ 大时多注入（探索），σ 小时收敛。
- 奖励：`r=−L1(pred,expert)+cos(pred,expert)`——**结构像 + 方向像**。
- GRPO：`A=(r−mean_G)/std_G`——**同组比较**；`loss=min(ρA, clip(ρ)A)`——**悲观截断**。

**代码（逐步物理注释）**

```python
# ── ① 采样：G 条未来；只有首步 SDE 有随机性与 log-prob ─────────────
def rollout_group(vpm, z0, cond, G=8, steps=20):
    trajs, logps = [], []
    for g in range(G):
        z, logp = z0.clone(), 0.0
        for i, t in enumerate(scheduler.timesteps(steps)):
            if i == 0:                                   # 首步：真采样噪声（SDE）
                z, logp = eas_step_with_logprob(vpm, z, t, cond)
            else:                                        # 其余：确定性 Euler（ODE）
                z = euler_step(vpm, z, t, cond)
        trajs.append(z); logps.append(logp)
    return trajs, logps

# ── ② 奖励：潜空间一致性（不解码像素）──────────────────────────
def latent_reward(pred_latents, expert_latents):
    """L1 管结构（物体在哪、多大）；cosine 管方向（整体变化趋势）。"""
    mae    = l1(pred_latents, expert_latents).mean(dim=[2,3,4])   # [B,F]
    cosine = cosine_sim(pred_latents.flatten(2), expert_latents.flatten(2))
    return -mae + cosine                              # 逐帧奖励

# ── ③ 更新：组优势 + 截断代理 ──────────────────────────────────
def grpo_update(vpm, trajs, logps, expert_latents, clip=0.2):
    r   = [latent_reward(z, expert_latents) for z in trajs]        # [G,B,F]
    adv = (r - mean(r)) / (std(r) + 1e-8)                          # 组归一化
    loss = 0
    for z, lp, a in zip(trajs, logps, adv):
        ratio = exp(new_logprob(vpm, z) - lp)                      # π_new/π_old
        loss += min(-a*ratio, -a*clip(ratio, 1-clip, 1+clip))      # 悲观截断
    vpm.update(loss)                                  # 只更新 VPM
```

### 2.3 EVA：IDM 动作平滑度奖励 + Flow-GRPO

> 精读（流程图 / 公式 / 代码 / 物理意义）：[方法精读 Wiki · EVA](/blog/method-wiki/eva.html)

**输入 / 输出（物理）**：输入=生成视频 + 冻结 IDM；输出=生成器 LoRA（Low-Rank Adaptation，低秩适配）的梯度。

**变量表**

| 变量 | 形状 | 物理意义 |
|---|---|---|
| `q` | `[T,D]` | IDM 解码的关节序列（T 帧，D 关节） |
| `v,a,j` | `[T−1,D]` 等 | 速度/加速度/jerk |
| `R` | 标量 | 动作质量奖励 |

**公式与物理意义**：`R=−(λj·Huber(j)+λα·Huber(a)+λv·max(|v|−vmax,0)²+λa·max(|a|−amax,0)²)`——**惩罚抖动、急加速、越限**；限幅项专门堵「不动骗奖励」。

**代码（逐步物理注释）**

```python
def eva_reward(video, idm, vmax, amax, lam):
    """① 解码成关节序列；② 差分出速度/加速度/jerk；③ 加权惩罚。"""
    q = idm.decode(video)                     # [T,D]
    v = diff(q); a = diff(v); j = diff(a)     # 运动学量
    return -(lam.j*huber(j) + lam.a*huber(a)
             + lam.v*relu(abs(v)-vmax).pow(2)
             + lam.a2*relu(abs(a)-amax).pow(2))   # 标量奖励

def flow_grpo_step(gen, videos, prompts):
    """④ 组内比较；⑤ KL 防止丢掉预训练画面先验。"""
    rs  = [eva_reward(v, idm) for v in videos]
    adv = (rs - mean(rs)) / (std(rs) + 1e-8)
    gen.update(clipped_surrogate(adv, ratio) - beta * KL(gen, gen_ref))  # 仅 LoRA
```

### 2.4 CreFlow：LTL 稀疏奖励 + DiffusionNFT + corrective reflow

> 精读（流程图 / 公式 / 代码 / 物理意义）：[方法精读 Wiki · CreFlow](/blog/method-wiki/creflow.html)

**输入 / 输出（物理）**：输入=rollout 视频 + 离线 LTLf 规格 + 冻结参考 Vidar；输出=生成器梯度。

**公式逐条与物理意义**

| 公式 | 内容 | 物理意义 |
|---|---|---|
| Eq.(5) | `(r,𝒱,𝒮)=ℳ_c(x0;y)` | 哪一帧违反了哪条时序约束、涉及哪个物体 |
| Eq.(6) | `M = M_T ⊗ M_S` | 只在「出错的帧 × 相关物体」上加梯度；整组成功则 M≡0 |
| Eq.(7) | `L_CA-NFT = E[r‖M⊙(v⁺−v̂)‖²+(1−r)‖M⊙(v⁻−v̂)‖²]` | 好样本拉向数据速度；坏样本**反射**推开；`v⁺=(1−β)v_old+βv_θ`、`v⁻=(1+β)v_old−βv_θ` |
| Eq.(8) | `x̄₀⁺ = mean_{j∈P} x₀^(j)` | 同条件下成功样本的「平均结局」，给失败样本一个具体靠拢点 |
| Eq.(9) | `L_CR = E_{i∈N}‖M⊙(x̂₀^(i)−x̄₀⁺)‖²` | 失败样本单步反推 x0 → 拉向成功均值；只对失败集 |

**代码（逐步物理注释）**

```python
def ltl_monitor(video, spec):
    """① 把视频提升成「实体状态轨迹」，逐子句验证。"""
    return spec.check(frames(video))          # (r, witness, entity_masks)（Eq.5）

def group_mask(witnesses, entity_masks):
    """② 时间掩码 ∪ 实体掩码 → 组共享 mask（Eq.6）。"""
    M_T = union_frames(witnesses)             # [T]
    M_S = union_entities(entity_masks)        # [T,H,W]
    return M_T.view(-1, 1, 1) * M_S

def ca_nft_loss(vpm, x_t, v_hat, r, M, beta):
    """③ 正分支强化好样本；负分支反射坏样本；只在 mask 区梯度。"""
    v_plus  = (1 - beta) * v_old + beta * v_theta
    v_minus = (1 + beta) * v_old - beta * v_theta
    loss_pos = r       * (M.unsqueeze(0) * (v_plus  - v_hat)).pow(2)
    loss_neg = (1 - r) * (M.unsqueeze(0) * (v_minus - v_hat)).pow(2)
    return (loss_pos + loss_neg).mean()

def corrective_reflow(vpm, rollouts, rewards, M, t):
    """④ 成功均值；⑤ 失败样本单步 x0 向均值靠拢（Eq.8/9）。"""
    x0_pos = [r.x0 for r in rollouts if r.reward == 1]
    x_bar_pos = mean(x0_pos)
    loss = 0.0
    for r in rollouts:
        if r.reward != 0: continue
        x0_hat = r.x_t - t * vpm(r.x_t, t, r.cond)
        loss = loss + (M.unsqueeze(0) * (x0_hat - x_bar_pos)).pow(2).mean()
    return loss
```

### 2.5 WorldVLN：自回归 WAM 的段级 GRPO

> 精读（流程图 / 公式 / 代码 / 物理意义）：[方法精读 Wiki · WorldVLN](/blog/method-wiki/worldvln.html)

**输入 / 输出（物理）**：输入=在线模拟器、真实观测流、目标；输出=整段动作的策略梯度。

**变量表 / 公式**

| 变量 | 形状 | 物理意义 |
|---|---|---|
| `seg` | `[H_a,d_a]` | 一个段的动作块 |
| `r_traj` | 标量 | 与专家轨迹相似度 `1/(1+‖a−a*‖)` |
| `r_task` | 标量 | 终点离目标 `1/(1+d)` |
| `r_ref` | 标量 | 参考策略对数概率 `log π_ref` |
| `r_j` | 标量 | `γ^{j−1}(λ_traj r_traj+λ_task r_task+λ_ref r_ref)` |
| `A_j` | 标量 | 组相对优势 `(r_j−mean)/std` |

**代码（逐步物理注释）**

```python
def worldvln_step(model, segs, goal, gamma, lam):
    """① 逐段算三项奖励；② 段间时间衰减；③ 组归一化优势；④ 截断代理。"""
    R = []
    for j, seg in enumerate(segs, start=1):
        r_traj = 1/(1 + dist(seg.a, seg.a_star))     # 像专家
        r_task = 1/(1 + dist(seg.end, goal))         # 到目标
        r_ref  = logp_ref(seg.a, seg.s)              # 别漂
        R.append(gamma**(j-1) * (lam.traj*r_traj + lam.task*r_task + lam.ref*r_ref))
    R = tensor(R)
    A = (R - R.mean()) / (R.std() + 1e-8)            # 组相对优势
    loss = -min(ratio*A, clip(ratio, .8, 1.2)*A).mean()
    model.update(loss)
```

---

## 3. 六类闭环训练

> 总览：闭环 = 让策略执行自己的动作，并把执行后果（失败、干预、恢复、模拟器反馈）纳入训练。

![RL 后训练总流程](/assets/blog/rl-loop.svg)

### 3.1 HILR（Human-in-the-Loop Rollout，人机接力）

> 精读（流程图 / 公式 / 代码 / 物理意义）：[方法精读 Wiki · HILR](/blog/method-wiki/hilr.html)

**输入 / 输出（物理）**：输入=当前策略、环境、人类接管判断；输出=一条带「是否人接管」标记的轨迹（已剔除切换抖动）。

| 变量 | 形状 | 物理意义 |
|---|---|---|
| `obs` | `[3,H,W]` | 当前相机画面 |
| `a` | `[d_a]` | 这一步的动作（策略或人给的） |
| `flag` | {0,1} | 1=这一步由人接管 |
| `traj` | `T×{obs,a,flag}` | 整条轨迹 |

```python
def hilr_episode(policy, env, human):
    """① 策略自主跑；② 人判断快失败就接管；③ 记录标记；④ 去切换伪影。"""
    traj, obs, done = [], env.reset(), False
    while not done:
        a = policy.act(obs)                       # 策略动作
        flag = 0
        if human.wants_control(obs):              # 人判断：这一步会失败
            a, flag = human.act(obs), 1           # 人给纠正动作
        traj.append((obs, a, flag))               # 记录「状态-动作-是否干预」
        obs, done = env.step(a)                   # 环境推进
    return scrub(traj)                            # 剔除切换瞬间的动作突变
```

**为什么**：遥操作数据都在专家分布上；HILR 采的是「策略快失败」的边界样本，对策略最有信息量。
**物理**：`flag=1` 的那几步就是「机器人不会、人会」的地方；`scrub` 去掉切换瞬时的速度/位置跳变，否则策略学到不连续动作。

### 3.2 DAgger（Dataset Aggregation）与 XPACE 恢复数据

> 精读（流程图 / 公式 / 代码 / 物理意义）：[方法精读 Wiki · DAgger](/blog/method-wiki/dagger.html) ／ [XPACE 恢复数据](/blog/method-wiki/xpace.html)

**输入 / 输出（物理）**：输入=专家策略、初始演示、迭代轮数；输出=在「学生自己会走到的状态」上也能正确动作的策略。

| 变量 | 形状 | 物理意义 |
|---|---|---|
| `D` | 数据集 | 初始只有专家演示；后追加「学生状态 + 专家动作」 |
| `states` | 状态列表 | 学生策略实际访问到的状态（关键） |
| `labels` | 动作列表 | 专家在这些状态上的动作 |
| `pi` | 策略 | 每轮在聚合数据上重训 |

```python
def dagger(expert, D, N):
    """① 先克隆；② 学生跑、收它自己的状态；③ 问专家要标签；④ 聚合；⑤ 重训。"""
    pi = train_bc(D)                              # ① 行为克隆初始化
    for i in range(N):
        states = rollout_states(pi)               # ② 学生状态分布（不是专家的）
        labels = [expert.act(s) for s in states]  # ③ 专家标签
        D = D + list(zip(states, labels))         # ④ Dataset Aggregation
        pi = train_bc(D)                          # ⑤ 重训
    return pi
```

**公式**：训练目标就是行为克隆的负对数似然 `L=−E_{(s,a*)∼D}[log π(a*|s)]`——**物理**：在聚合后的状态分布上，让策略对专家动作的似然最大。

**XPACE 的工程映射**：注入偏差=学生状态；模拟器推演恢复=专家标签；恢复数据 ~8% 与专家混合；额外加一致性过滤。恢复消融 61.7→86.7（异套件）。

### 3.3 FACT：失败数据闭环（**官方代码**）

> 精读（流程图 / 公式 / 代码 / 物理意义）：[方法精读 Wiki · FACT](/blog/method-wiki/fact.html)

**输入 / 输出（物理）**：输入=成功演示 + 失败 rollout（带结果与失败起点）；输出=同时会出动作、预测未来、估进度的因果 WAM。

![FACT 训练与推理](/assets/blog/fact-train-infer.svg)

| 变量 | 形状 | 物理意义 |
|---|---|---|
| `o, l` | 图像 / token | 当前观测与指令 |
| `a_gt` | `[H,d_a]` | 演示里的真实动作块（teacher forcing 用） |
| `a_pred` | `[H,d_a]` | 模型预测的动作块 |
| `value_target` | 标量 ∈[0,1] | 进度目标（Eq.6：成功 p_{t+H}，失败下调） |
| `mask` | {0,1} | 1=成功可模仿，0=失败 |
| `L_a, L_v, L_I` | 标量 | 动作/价值/未来三路损失 |

**公式与物理意义**

| 公式 | 内容 | 物理意义 |
|---|---|---|
| Eq.(2) | `p(o',v ∣ o,l,a)` | 给动作，预测它会带来的画面与进度 |
| Eq.(3) | `p_t=G_t/G_T`（均匀奖励 `t/T`） | 把「离完成还有多远」归一化到 0–1 |
| Eq.(4) | 世界分支用干净 `a_gt` | 后果预测不被「还没学会的动作」污染 |
| Eq.(6) | 成功 `p_{t+H}`；失败 `clip(p−λ_fail,0,1)` | 失败动作的进度应更低（λ_fail=1） |
| Eq.(8) | `L_s=w_aL_a+w_vL_v+w_IL_I` | 成功：行为与后果都学 |
| Eq.(9) | `L_f=w_vL_v+w_IL_I` | 失败：只学后果（动作项被剔除） |
| Eq.(10) | `a*=argmax V(o,l,a^(k))` | 推理时用价值给候选打分 |

```python
action_loss_mask = batch['action_loss_mask']        # 1=成功, 0=失败

def _masked_mean(loss, mask):
    """① 失败样本动作项置零——失败教『后果』，不教『动作』（Eq.9）。"""
    m = mask.reshape(-1)
    return (loss * m).sum() / m.sum().clamp_min(1e-8)

def fact_train_step(batch, model):
    """② 三路损失：动作（掩码）、价值（全样本）、未来（全样本）。"""
    pred_action, pred_value, pred_future = model(batch)          # 共享 DiT，动作 adapter
    L_act = _masked_mean(action_loss(pred_action, batch.a), action_loss_mask)
    L_val = mse(pred_value, batch.value_target)                  # Eq.6 目标
    L_fut = flow_mse(pred_future, batch.future_latents)
    return 20.0*L_act + 1.0*L_val + 1.0*L_fut                    # w_a=20, w_v=w_I=1

def fact_infer(obs, instruction, N=1):
    """③ Stage 1 出动作；④ 需要时 Stage 2 用干净动作条件化价值；⑤ 选最高价值。"""
    a = denoise_action(obs, instruction, steps=20)               # Stage 1
    if N == 1: return a                                          # 动作单用
    cands = [denoise_action(obs, instruction) for _ in range(N)]
    scores = [value_head(obs, instruction, c) for c in cands]    # Stage 2
    return cands[argmax(scores)]                                 # Eq.10
```

**实现细节**：Wan2.2-5B 初始化；动作 FFN（Feed-Forward Network，前馈网络） `2e-4`、骨干 `2e-5`；`H=48`；未来帧偏移 `[0,H/4,H/2,3H/4,H]`；20 步 flow-Euler。

### 3.4 DreamAvoid：混合数据价值模型 + 触发式 dreaming（**官方代码**）

> 精读（流程图 / 公式 / 代码 / 物理意义）：[方法精读 Wiki · DreamAvoid](/blog/method-wiki/dreamavoid.html)

**输入 / 输出（物理）**：输入=当前画面、候选动作块、该动作预测出的未来帧、任务、状态；输出=标量价值（越高越不会失败）。

| 变量 | 形状 | 物理意义 |
|---|---|---|
| `obs` | `[3,H,W]` | 当前画面 |
| `future` | `[L,3,H,W]` | 候选动作导致的未来帧 |
| `action` | `[H_a,d_a]` | 候选动作块 |
| `state` | `[d]` | 本体 |
| `V` | 标量 | 价值（安全/进度） |

```python
class ValueModel(nn.Module):
    """① DINOv2 逐帧编码；② value token 汇总时序；③ 与动作/任务/状态拼接出价值。"""
    def forward(self, obs, future, action, state, task_id):
        obs_tok = encoder(obs) + frame_emb[0]                  # 当前帧 token
        fut_tok = encoder(future) + frame_emb[1] + time_emb[:L]  # 未来帧 token
        seq = transformer([value_token] + obs_tok + fut_tok)   # 时序注意力
        x = cat([seq[:, 0], proj(action), task_emb(task_id), proj(state)])
        return head(x).squeeze(-1)                             # 标量价值

def dream_avoid_step(policy, value_model, obs, state, task):
    """④ 未到关键阶段直接执行；⑤ 关键阶段才采候选、梦未来、选最高价值。"""
    if not trigger(obs): return policy.act(obs)                # 省算力
    cands = [policy.sample_action(obs) for _ in range(8)]      # 8 个候选
    return max(cands, key=lambda a: value_model.score(
        obs, rollout_future(policy, obs, a), a, state, task))
```

**公式**：`V=f(obs,future,a,state,task)`——**物理**：价值不是「动作本身好不好」，而是「这个动作导致的未来看起来会不会失败」。

### 3.5 τ0-WM：propose → RCS 排序 → 模拟器精炼（**官方代码**）

> 精读（流程图 / 公式 / 代码 / 物理意义）：[方法精读 Wiki · τ0-WM](/blog/method-wiki/tau0-wm.html)

**输入 / 输出（物理）**：输入=观测、状态、候选数 N；输出=选中动作块（可截短执行步数）。

| 变量 | 形状 | 物理意义 |
|---|---|---|
| `cands` | `[N,H_a,d_a]` | N 个候选动作块 |
| `rcs` | `[N]` | 重去噪一致性分数（可信度） |
| `sim_rewards` | `[N,T]` | 模拟器给出的逐步回报 |
| `step` | int | 实际执行几步（取回报峰值前） |

```python
def play(obs, state, N_proposals=8):
    """① 生成 N 候选；② RCS 选最可信；③ 模拟器回报决定执行步数。"""
    pred = pipeline.infer(obs, state, N_proposals=N_proposals, get_RCS=True)
    cands, rcs = pred['action'], pred['rcs']           # 候选 + 可信度
    best = cands[rcs.max(dim=0).indices]               # RCS 最高者
    if sim_refine:
        sim_rewards = sim_pipeline.infer(actions=cands, return_reward=True)
        if sim_rewards.max() < 0:
            best = re_predict_with_sim_latent(...)     # 全差 → 用模拟器潜重生成
        else:
            best = cands[best_idx, :argmax(sim_rewards)+1]  # 只执行峰值前
    return best
```

**公式**：`RCS = −E_{K 个随机时间步}[‖ε−ε̂(z_t,t)‖²]`（重去噪误差的负值）——**物理**：一条候选如果「重新加噪再加噪不回去」，说明它是偶然采样，不可信。

### 3.6 CoachSI：语言教练 relabel

> 精读（流程图 / 公式 / 代码 / 物理意义）：[方法精读 Wiki · CoachSI](/blog/method-wiki/coachsi.html)

**输入 / 输出（物理）**：输入=冻结 VLM（Vision-Language Model，视觉-语言模型）、成功轨迹、原任务指令；输出=带「下一步该做什么」标签的轨迹。

| 变量 | 形状 | 物理意义 |
|---|---|---|
| `seg` | 帧窗口 | 轨迹切出的一段 |
| `steps` | 文本 | VLM 命名的「下一步」 |
| `traj'` | `T×{obs,a,step}` | 新监督：动作 + 语义意图 |

```python
def coach_relabel(traj, vlm, task):
    """① 切段；② VLM 命名下一步；③ 用命名做新监督（动作骨干冻结）。"""
    steps = [vlm.describe(seg.frames, task, "next step?") for seg in segment(traj)]
    return [(seg.obs, seg.action, s) for seg, s in zip(segment(traj), steps)]
```

**物理**：机器人失败常是「不知道该干哪一步」；VLM 把成功轨迹命名成子任务，等于补上语义监督，且不改动作模型。

---

## 4. 六类闭环对照

| 类 | 数据从哪来 | 信号 | 更新什么 | 代码 |
|---|---|---|---|---|
| HILR | 人接管边界 | 无（模仿） | 策略 | 无公开 |
| DAgger | 学生访问状态 + 专家标签 | 专家动作 | 策略 | 无公开 |
| 失败数据（FACT） | 真机失败 rollouts | 掩码 + 价值 | 策略+价值 | [Bariona/FACT](https://github.com/Bariona/FACT) |
| 混合价值（DreamAvoid） | 成功/失败/边界 | 学出的价值 | 价值+推理选优 | [XianzheFan/DreamAvoid](https://github.com/XianzheFan/DreamAvoid) |
| 模拟器精炼（τ0-WM） | 候选 + 模拟器 | RCS + 模拟回报 | 不更新（推理选优） | [sii-research/tau-0-wm](https://github.com/sii-research/tau-0-wm) |
| 语言教练（CoachSI） | 成功轨迹 | VLM 命名 | 指令跟随 | 项目页 |

---

## 5. 工程清单

1. 奖励能否离线算？能 → 离线 GRPO；不能 → 在线 rollout。
2. 有无失败数据？有 → FACT 式掩码；无 → 先补采。
3. 防退化三件套：KL/参考锚定、优势裁剪、混合 SFT 损失。
4. 评测：成功率 + 完成时间 + 进度；报告相对 SFT 的增量。
5. 算力：在线 RL ≈ 单次推理 × G（G=8、20 步 ≈ 160×）。

---

## 6. 坑

- 伪代码必须能落地：函数签名、输入输出、数据流、变量物理意义，缺一不可。
- 公式要映射代码行；论文没给的超参写「未给」。
- 自评数字：跨论文比较先看协议。
- 奖励 hacking：平滑度可被「不动」骗过（EVA 用限幅堵）。
- 闭环≠更好：世界模型偏差会被放大。

---

## 7. 术语附录

### 7.1 `q` 的 shape（EVA）

`q ∈ R^{T×D}`：`T` 动作帧、`D` 关节维（双臂 14、单臂 7）；`v/a/j` 逐阶差分。`T/D` 论文未给。

### 7.2 LoRA（Low-Rank Adaptation）

冻结 `W0 ∈ R^{d×k}`，学 `ΔW=BA`（`B∈R^{d×r}`、`A∈R^{r×k}`）：`h=W0x+(α/r)BAx`；`A~小方差`、`B=0` 初始化；推理可合并 `W'=W0+(α/r)BA`。

```python
class LoRALinear(nn.Module):
    """物理：给冻结层加低秩旁路，只学任务增量。"""
    def __init__(self, base, r=16, alpha=16):
        self.base, self.scale = base, alpha/r
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        for p in base.parameters(): p.requires_grad_(False)
    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)
```

### 7.3 GRPO（Group Relative Policy Optimization）

组内标准化优势 + 截断代理，无 critic：
`Â=(r−mean_G)/std_G`；`J=E[min(ρÂ, clip(ρ,1−c,1+c)Â)] − βD_KL`。

```python
adv = (r - r.mean()) / (r.std() + 1e-8)      # 组内基线
ratio = torch.exp(logp - logp_old)
loss = -torch.min(ratio*adv, torch.clamp(ratio, 1-c, 1+c)*adv).mean()
```

---

## 8. 2026-12 更新：最新 RL 训练在 VLA / Robotics

> **怎么读**：**2 分钟** → §8.1 结论表；**查单篇** → §8.2 速查表；**要复现** → §8.3 实现规格对照，再点进对应 wiki（每篇有 `30 秒速览`、变量表、伪代码、超参与「论文未给」清单）；**选方法** → §8.9。覆盖 **2026-11-18 → 2026-12-23**，从 60 篇（arXiv API，标题+摘要底稿在本机）中精读 9 篇。所有数字为作者自报，评估协议不同，**不要跨论文直接比较**。

### 8.1 30 秒结论：六条主线

| # | 主线 | 一句话结论 | 关键证据（原文数字） |
|---|---|---|---|
| 1 | 冻结 VLA + 小 actor/critic | 在线 RL 不再全量更新 VLA，改学「残差小脑」：VLA 的紧凑 readout 当状态，VLA 参考动作当锚 | GigaBrain-R0 5 任务均值 **98.0%**（RL Token 90.0%）；Sight-RLT 相对 RLT +22.3%（seen）/ +26.7%（unseen） |
| 2 | flow VLA 的 RL 目标 | 两个正面回答：没有似然比 → 用流匹配损失比做信任域；一个 chunk 一个优势 → 分给 K 个去噪步 | PIVOT 4 个双臂任务 3 轮单调升（Zip Tie 49→86%）；DAPC Object 98.2–99.0% vs Static 77.8% |
| 3 | world-model RL 规模化 | 短分支 + 关键起点 + 可信奖励；任务/场景规模就是泛化 | Rehearsal 2,000h → 200 真机任务 **62.3→87.4%**；Scaling WM-RL **41.58→70.70%**（228 未见任务）；WEVO **23.3→75.0%** |
| 4 | 奖励模型独立一层 | 从「套件内分类器」换成可迁移的 VLM 裁判；怎么喂帧比怎么推理更关键 | Reward-R1 零样本成功检测 87.5 / 93.8 / 71.9%；未构造 clip 时只召回 9% 成功 |
| 5 | RL 教师 → on-policy 蒸馏（OPD，On-Policy Distillation，在策略蒸馏） | 稀疏奖励的 RL 与稠密的教师信号动态混合；小模型反超教师 | ReOPD 1B 学生超 4B 教师、推理快 2.1×；MF-OPD +19.3%（仿真）/ +36.7%（真机） |
| 6 | Agentic / 偏好 / 探索 | 动作从 action chunk 变成「可执行代码 + 执行回执」；偏好树与结构化探索补数据效率 | Native-RUA RoboDojo 51.3%；ADAPT 分支成功率造偏好；PACE-GRPO 三轴扰动 |

### 8.2 精读 9 篇：速查表

| 工作（点名字进 wiki） | 一句话做法 | 关键数字 |
|---|---|---|
| [**RL Token**（04-24 / 2604.23073；12 月家族 Sight-RLT 2612.07033、ARISE 2612.05720）](https://lidongyv.github.io/blog/method-wiki/rl-token.html) | 冻结 π0.6；encoder-decoder 重建瓶颈学 `[rl]` token；小 actor-critic 在 C=10 chunk 上局部修 VLA 动作 | 关键段速度最高 3×；全任务成功率 +40%（screw）/ +60%（zip tie）；去 token → 吞吐 −50% |
| [**GigaBrain-R0**（12-16 / 2612.26856）](https://lidongyv.github.io/blog/method-wiki/gigabrain-r0.html) | 冻结 VLA + 进度分支；进度特征 z_t 喂 actor/critic；冻结 gate 选残差块；HIL（Human-in-the-Loop，人在回路）或固定 GPT-6 Astra 的 AIL（AI-in-the-Loop，模型在回路） | 5 任务均值 98.0%（N=10）；首次 10 连成功 27–49 episodes；RTC（Real-Time Chunking，实时分块）消融 80→98% |
| [**PIVOT / TRFO**（12-08 / 2612.13002）](https://lidongyv.github.io/blog/method-wiki/pivot.html) | 示教 + 纠正 + 自主 rollout → 512-bin 分布式价值 → 带符号优势流匹配：正优势加权模仿，负优势信任域拒斥 | Zip Tie 49→86%、Paper Box 60→82%、Sachet 32→76%、Laundry 56.2→70.9 items/h |
| [**DAPC**（12-18 / 2612.30083）](https://lidongyv.github.io/blog/method-wiki/dapc.html) | 一个 chunk 优势分给 K 个去噪步：Static `(τ+1)/K`；Learned 用去噪 critic 的 τ-Bellman 残差 | π0 / LIBERO；Object 上 Learned 98.2–99.0% vs Static 77.8%；Long 82.2% vs 74.6% |
| [**Rehearsal / Saros / RIMPO**（12-21 / 2612.34257）](https://lidongyv.github.io/blog/method-wiki/rehearsal.html) | 5,000h 多本体视频世界模型；rubric 给短想象分支打分；critic 只当起点 baseline，做 clipped PPO（Proximal Policy Optimization，近端策略优化） | RoboCasa 39.4→59.7；RoboDojo 9.3→14.1；2,000h 经验 62.3→87.4%（200 任务）；94.2% 扩展效率 |
| [**Scaling RL in World Models**（12-21 / 2612.35592 v2 12-23）](https://lidongyv.github.io/blog/method-wiki/scale-wm-rl.html) | Omni 世界模型 + agent 自动造 1,024 任务 / 16,384 场景 + 自回归 MoE（Mixture-of-Experts，混合专家）VLA 的 PPO | 228 未见真机任务 41.58→70.70%；WM 与真机 r=0.99；insertion r=−0.651 |
| [**Robotic Reward-R1**（12-11 / 2612.19314 v2 12-16）](https://lidongyv.github.io/blog/method-wiki/reward-r1.html) | Qwen3-VL 8B：SFT 预热 + GRPO（G=8）→ 先 CoT 再 5 级进度分 | RoboArena MAE .992→.694；零样本成功检测 87.5/93.8/71.9%；clip 33 帧@512px 召回 83% |
| [**WEVO**（11-18 / 2611.25251）](https://lidongyv.github.io/blog/method-wiki/wevo.html) | 人形全身 VLA：GR00T N1.7 + SONIC–MuJoCo WBC（Whole-Body Control，全身控制） + DreamDojo 视频 WM；SARM 进度增量奖励；DICE-RL | 真机 23.3→75.0%；Real RL 48.3%；Sim RL 10.0%；DICE-RL vs AWR 75.0 vs 71.7 |
| [**Native-RUA**（12-17 / 2612.28879）](https://lidongyv.github.io/blog/method-wiki/native-rua.html) | Qwen3.5-9B 写可执行 Python 子目标（2D→标定 3D 锚→原语→回执）；CPT（Continual Pre-Training，持续预训练）→SFT→多轮在线 GRPO + 巩固 SFT | RoboDojo 51.3%；RoboTwin 2.0 随机化 55.6%；LIBERO 三套平均 84.4%；官方仓库 |

### 8.3 实现规格对照：复现先看这张表

| 方法 | 基座 / 训练对象 | 数据（论文给的） | 核心损失 / 优化 | 关键超参（论文给的） | 代码 |
|---|---|---|---|---|---|
| RL Token | π0.6 冻结；只训小 actor-critic（+ 离线 `[rl]` token） | 每任务 1–10h 示教；400–1,000 episodes / 15min–5h 在线 | TD3 式 off-policy actor-critic：`−Q+β‖a−ã‖²`；50% reference dropout；2 个 Q 集成 | C=10；UTD（Update-To-Data ratio，更新/数据比）=5；2 critic/actor 更新；stride 2（≈25 样本/秒）；2 层 MLP（Multi-Layer Perceptron，多层感知机）256 / 3 层 512 | 未公开 |
| GigaBrain-R0 | GigaBrain-0.7 冻结 + 冻结进度头；只训残差 actor + twin critics | 成功示教（量未给）；在线 warmup | RTC 流匹配离线；在线 TD3 风格：多步回报 + 用基础 VLA 命令窗 bootstrap；gate=0 不回传 actor | 256 进度 bin；门控 c_t∈{0,1}；H_a、γ、n、λ 未给；N=10/任务 | 仓库 404 |
| PIVOT / TRFO | π0.5；value = 共享 prefix KV（Key-Value cache，键值缓存）的 Gemma decoder + e_V；只训 value + action expert | 每任务 353–842 episodes / 5.2–8.6h | 502-bin 类别 CE + 两 bin 投影；TRFO：`sg(w)·ℓ_θ`，正 `w=Â`，负 `w=Â·max(0,1−ℓ_θ/(ηℓ_ref+ε))` | H=40；γ=.998；η=1.1；α=.2；b∈[−5,5]；K=512；Polyak .005；UTD≈1@30Hz；σ=15；lr 2.5e-5；约 40k 步/轮 | 无 |
| DAPC | π0（SFT）；去噪 critic + temporal value head | LIBERO（32 env；固定 reset 池） | 逐步 PPO：`ρ_τ=exp(ℓ_θ,τ−ℓ_p,τ)`，`β_τ=exp(ℓ_p,τ−ℓ_b,τ)`；信用 `c_τ=w_τA` 或 `αA+(1−α)(y_τ−V_τ)` | K=4；chunk 5；batch 2048（micro 64）；2 rollout epochs × 4 PPO epochs × 400 更新；lr 5e-6/1e-4；PPO ε=.2；γ=.99；λ=.95 | 无 |
| Rehearsal / RIMPO | Wan2.2-TI2V-5B → Saros；VLM rubric 判官；VLA 策略 | CPT 5,000h；评测 RoboCasa 2,500 / RoboDojo 4,200 轨迹；规模化 2,000h / 200 真机任务 | rubric 适用掩码加权平均当分支 return；A_σ=R_σ−V_ψ(x_{σ,0})；branch 内共享 A；Flow-GRPO 似然比的 clipped PPO | 短分支长度、ε、lr、batch、critic 结构**未给**；SGLang 服务 WM+reward | 无 |
| Scaling WM-RL | Omni 统一多模态 WM（冻结）；MoE VLM → 自回归 VLA | WM：Mecka 2,613h + UMI 4,417h（成功+失败）+ 真机 2,525h；RL：1,024 任务 / 16,384 场景 | 离散 return bins 的 CE + 标量读出；GAE（Generalized Advantage Estimation，广义优势估计）(γ=.994, λ=.95)；token 级 PPO：`min(ρÂ, clip(ρ)Â)`，只在实际执行动作 token | rollout 256→16,384 轨迹/轮；horizon 16 交互×4 动作；policy lr 2e-6，value 1e-5；ε=.2；WM 17,000 步 + DMD（Distribution Matching Distillation，分布匹配蒸馏）25→4 步 | 无 |
| Robotic Reward-R1 | Qwen3-VL 8B；SFT 预热 → GRPO | 45,072 episode–score 对（OXE + RoboArena）；Bench 2,831 episode | 奖励=answer 分是否正确；组内标准化优势；KL β=.04；终端奖励 `r_T=(r̂−1)/4` | G=8；128 episodes/步；lr 1e-6 cosine；ε=.2；clip 33 帧@512px、2fps；下游 20 步 GRPO ×2 seeds | 权重 HF，无训练代码 |
| WEVO | GR00T N1.7（视觉语言冻结，flow action head）；DreamDojo 2B_G1_post-train + SARM；DICE-RL 等 | 200 合成示教/任务；20 真机（10 成 10 败）/任务；play data 11h；2,000h 未用于 WEVO | DICE-RL：残差 actor + 20 成员 critic 集成；`y=r^D+γmin Q_j⁻+.5R^mc`；ReinFlow/AWR 对照 | VLA H=40 执行 24@20Hz；WBC 50Hz，q∈R^43；WM 10fps、12 帧、ρ=2；SARM d=768；15 轮×32 eps×10³ 更新；8×H100≈12h/任务 | 无 |
| Native-RUA | Qwen3.5-9B（9.0B 可训）+ 415.9M ViT 冻结；动作=Python 子目标 | CPT 1 epoch + 127k CoT VQA；SFT 1,620/10,203/6,410 eps（三基准） | SFT：恢复保真掩码 + 数字级 W1；RL：多轮 GRPO，guarded turn advantage，非对称 clip (.20,.28)，KL 锚，巩固 SFT | R=2/4/14；G=8/6/8；batch 128/64/48；lr 1e-6/1.2e-6；IS cap 2.0、dual-clip 3.0（仅 RoboDojo） | **官方仓库 WZDTHU/NativeRUA** |

> 更细的「模块-输入输出-形状-训练/冻结-出处」在每篇 wiki 的 **§5 实现规格（复现清单）**：9 篇各自新增了 1–3 张表 + 缺失项清单。

### 8.4 主线 A：冻结 VLA + 小 actor-critic（在线 RL 的「小脑」路线）

- **接口比网络更关键**。[RL Token](/blog/method-wiki/rl-token.html) 用重建瓶颈把 VLA 末层嵌入压成 `z_rl`；[GigaBrain-R0](/blog/method-wiki/gigabrain-r0.html) 直接用进度头的 attention-pool 特征 `z_t=Pool_ψ(H_t,M_t)`；[Sight-RLT](/blog/method-wiki/rl-token.html) 说不需要训练 readout——hidden mean-pooling + 用演示动作学 token-wise attention（Action-Q）+ context-conditioned late fusion 就够（相对 RLT：seen +22.3%、unseen +26.7%）。
- **动作以参考块为锚**。RLT：`L_π=−Q+β‖a−ã‖²`、50% reference dropout、高斯 actor 输出 C=10 chunk；GigaBrain-R0：在归一化动作空间加残差、只改「已提交前缀之后」的窗口、二值 gate 决定是否启用，训练时 gate 同时屏蔽 actor 梯度。
- **稳定性是工程活**。[ARISE](/blog/method-wiki/rl-token.html) 指出现成 RLInf-RLT 会 critic hacking / 能力继承失败；五个修补（Split-Path Clipping、Critic LayerNorm、Residual Actor、Success Anchors、Chunk-Level gSDE）让 Letter Ensemble 78% 只用 560 episode（RLT 要 1,200），Build Tower 74% 而 RLT actor 0%（冻结 VLA 60%）。GigaBrain-R0 用 twin critics + 延迟 actor 更新 + 冻结 gate；AIL 下 GPT-6 Astra 判奖 p95 延迟 12–16 s、复位 225–429 s。
- **省参数 / 省交互**：`2611.37735` 发现在线 RL 只更新 π0.5 的单个 action-expert 层即可媲美全量微调（真机 3 任务 30/30）；`2611.39685` PE-RL 只看 <0.5% 参数；`2612.05206` DC-HIL + VRA 把人的接管同时用于 residual actor、critic 和残差幅度；`2612.01035` RRL-AC 用保守 critic + 集成悲观 + 自适应锚定处理 264/528 维大 chunk（真机 580 维双臂水壶装配 33.3→80.0%）；`2612.34118` HATSUNE 只在抓取片段学 temporally-local residual（4 次人工 reset 内提升；5 个 LIBERO-Plus 任务比 DSRL/EXPO-FT 高 14–63 分）。

**什么时候选它**：你有现成 VLA + 真机、每次练习以「小时」计、只要求把精密接触/节拍改进而不是学新技能。代价是每个任务要有演示/微调、要设计 readout、要人工或监督者做关键段段界与成功标签。

### 8.5 主线 B：flow-matching VLA 的 RL 目标——去噪步的信用，与「没有似然比」的信任域

- **PIVOT / TRFO（拒斥式流匹配）**：对异质数据统一到一个损失 `sg(w)·ℓ_θ`：`w=Â` 若正；`w=Â·max(0,1−ℓ_θ/(ηℓ_ref+ε))` 若负；示教/纠正的 `Â≡1`。价值专家是共享 VLM 前缀 KV 的 Gemma decoder（聚合 token `e_V`、512 bins、hidden 1024 / 2 个残差块、Polyak 0.005）。作者明确说这只是「局部损失差的启发式」，不是 KL 信任域定理（Appendix 6.10）；UTD 必须压到 ~1@30Hz，3–5× 会价值高估。部署还加了 **temporal alignment relaxation**：在 `c∈[−5,5]` 搜索偏移（`M=3`）、截断新 chunk、再用带加速度惩罚的 QP（SLSQP）混合。
- **DAPC（去噪步信用）**：每个去噪步有概率比 `ρ_τ=exp(ℓ_θ,τ−ℓ_p,τ)` 与行为修正 `β_τ=exp(ℓ_p,τ−ℓ_b,τ)`；信用 `c_τ=w_τA+r_τ`。Static 固定 ramp；Learned 的 `c_τ=αA+(1−α)(y_τ−V_τ)` 可精确分解为「解析 schedule + 基线差 + 链内 critic 差」——所以不是无偏优势。标准化后固定权重会变号（K=4、A=1 时 Static 归一化约 `[−1.34,−0.45,0.45,1.34]`，Uniform 为 0）。实现细节：50×32 latent；只对前 5 个动作位置×7 个环境坐标的 log-density 求和；learned blend 15 步 warmup、35 步退火到 α=.5，γ_d 50 步升到 .95；dual-clip 系数 3；平均行为权重 >5 的样本被过滤。
- **JKO-GRPO（2611.29646）**：把采样组当经验分布，用 soft discrete c-transform 从组相对优势造传输目标，再把共享噪声的确定性流采样回归到目标 + 裁剪 Flow-GRPO，无 KL；并做 random-time branching 扩展到序列决策。
- **OVOGO（2611.30477）**：离线价值学习与 on-policy 生成分离——Return-Anchored Ranking Critic 只在 in-sample 分布上学值，冻结 critic 给新采样动作提供组相对信号。
- **Flow-GRO（2612.30686）**：不是 RL——围绕预测源均值的成对候选，用终端动作误差的组相对权重更新源均值（Eq.11），推理单条确定性路径；路径状态匹配下 LIBERO-Long 98.0%。放这里是因为它与 DAPC 共享「组相对比较」的数学语言，但**没有环境奖励/策略梯度**。
- **Trust Region Q-Adjoint Matching（2612.38580）**：把信任域 Q-adjoint matching 推广到旋转群乘积流形（SO(3) 的 Lie bracket 修正），理论为主。
- 对比谱系：Flow-GRPO（逐 step 似然比，KL）、π_RL/FlowNoise（学步标准差、pooled 似然）、VAMPO（视频去噪器的 GRPO）；旧页：[VAMPO](/blog/method-wiki/vampo.html)、[EVA](/blog/method-wiki/eva.html)、[CreFlow](/blog/method-wiki/creflow.html)。

**什么时候选它**：你有 flow VLA、要做离线或真实 rollout 的后训练。只有离线日志 → PIVOT（价值 + 重新标注，不需要在线）；要在线 PPO 方差小 → DAPC；要理论保证/旋转动作 → 2612.38580，但别把 PIVOT 的启发式当定理。

### 8.6 主线 C：world-model RL 规模化

- **Rehearsal / RIMPO**：先「短」再「多」——从关键决策帧出发、只滚少量 chunk、整条分支用 rubric 打一个分（不是任务成功），critic 只预测起点分数；没有末端 bootstrap。Saros 把 Wan2.2-TI2V-5B 扩成多视角 + 状态 + 相对 EEF 动作条件的统一世界模型（CPT 5,000h：RoboMIND / RoboTwin / Galaxea / DROID / RoboChallenge / RoboDojo + 自采）；全局 cross-attn + 时间局部调制两路注入动作、零初始化门；每视角独立 VAE 潜 + 同一 3D RoPE + 各自 prompt；4→256 GPU 扩展效率 94.2%。
- **Scaling RL in WM**：把任务定义成结构化五元组 `(d_obj, d_act, d_con, d_rubric, S)`，用 VLM agent 扩场景/筛 rollout（16 帧巡检 + 前后 4 帧；4 类编辑各 4 候选；head-to-wrist 合成 1280×360 画布）；1,024 任务 × 16,384 场景；SFT 41.58 → 70.70（228 个未见真机任务，5 次/任务）。注意 **per-skill r：insertion −0.651、straighten 0.342、fold 0.364**；16 个初始场景是拐点（1→16 大升、16→256 平）。
- **WEVO**：把状态演化交给 SONIC–MuJoCo WBC、视觉留给 10fps 的 DreamDojo WM；以「达成的 q」为条件、ρ=2 对齐帧间位移；SARM 进度增量做稠密奖励；DICE-RL 残差 actor + 20 critic 集成 + 0.5 MC 成功回报。真机 23.3（BC）→ 75.0，Real RL 48.3，Sim RL 反而 10.0（sim-to-real gap）。
- **其它值得知道**：ReCal-VLA（2611.41252，混合 WM/环境 GRPO 的独立优势归一 + 用回归定权重与比例；环境轨迹少 43%、真机叠衣少 45% episode）、LS-MBPO（2611.27645，latent 残差世界模型 + 子块 rollout）、GroundedDream（2611.36926，用可微 predictive-latent critic 对齐物理动力学，真机 +20pp）、WoVR（2602.13977，可靠性校正 + keyframe-init rollout）、World-VLA-Loop（2602.06508，WM 与策略互迭代）。

**共同陷阱**：WM 会被策略「钻空子」（insertion / 接触类预测不准），所以短分支 + 关键起点 + 多视角/真机校准几乎是标配；评估必须回到真机，不能只看「在想象里成功率涨了」。

**更系统的闭环分类（四类）与 RLinf / WoVR / World-VLA-Loop 的 infra 细节，见 §24。**

### 8.7 主线 D：奖励与信用——从「套件内分类器」到「可迁移裁判」

- **Robotic Reward-R1**：GRPO 的奖励只是「answer 分是否等于标注」（Eq.2），组内全对/全错无梯度；CoT 消融：512px/33 帧下关 CoT 准确率 87.5→75.0、recall 不变。接进 WoVR（RLinf，Wan2.2 视频 WM + OpenVLA-OFT）做策略优化：20 步 ×2 seeds，最终 60.0% vs 套件内分类器 60.3%（base 58.8%）——**持平，且想象成功率比仿真涨得多**，再次说明「优化奖励 ≠ 优化任务」。
- **Rehearsal rubric**：任务准则（sub-skill 进展/效果）+ 质量准则（对齐、稳定、平滑）；准则「是否适用」由上下文条件决定，不适用不罚；权重跨分支固定；生成有 rubric agent + 验证 agent + 人审。
- **VLM judge 防 reward hacking（2612.33811）**：oracle judge 下小惩罚就能压制 hacking；让 VLM 输出分数（非二值）+ 给上下文和工具；用 frontier judge 的判决训小任务专用 judge，成本 <1/100。
- **ESC（2612.09598）**：把可验证的中间里程碑在完成时刻给奖励，对失败轨迹的「部分成功」也给信用；LIBERO-Long π0.5 +6.8%、RoboTwin 2.0 平均 +6.0%。
- **ReFocus（2611.32639）**：把任务拆成 DAG（Directed Acyclic Graph，有向无环图）的子任务、用 DAG progress reward 诊断瓶颈；在瓶颈段开「自适应练习窗」做局部 RL；LIBERO-Long 97.8%、RoboCasa365 51.3%（π0.5: 90.6 / 39.3）；真机 BreadBaker 95% vs 30%。
- **ForceSteer（2612.37085）**：接触密集任务的力反馈——力/力矩历史 + 自回归噪声分块 + 力自适应柔顺控制 + 惩罚过力/力波动/急动的奖励。

### 8.8 主线 E/F：蒸馏、agentic RL、偏好与探索

- **on-policy 蒸馏**：ReOPD（2612.26675）——动态把权重从教师指引转向环境反馈，只在教师信号与领先信号方向一致时保留次级 credit；离散 OFT 与 flow 两种实例；LIBERO/RoboTwin 学生（1B）超过 4B 教师，真机 4 任务 + 2.1× 推理加速。MF-OPD（2612.41128）——把 Flow VLA 的确定性采样改成随机（ReinFlow），推出 per-step OPD 目标；Offline Observation Buffer 保存学生 rollout 观测；Teacher Confidence Weighting 压低 OOD 教师；平均 +19.3%（仿真）/ +36.7%（真机）。GeoMerge-OPD（2611.30632）——响应空间正则 + 参数合并 + OPD 做多技能整合。
- **agentic RL**：[Native-RUA](/blog/method-wiki/native-rua.html)（见 §8.2）；RoboHarness-RL（2611.32016，Qwen3.5-9B 通过工具调用的多轮 RL：31.2→44.0 RoboTwin 2.0、57.8→73.3 LIBERO-Pro）；Fast-RUA（2612.06021，工具 harness + 简洁推理 SFT + 仿真 RL；LIBERO 30 次 RL 更新 88.76%、<1s/tool call）；PyRUA-Coder（2612.17172，27B 代码动作 + Residual Contextual Reasoning，仅仿真训练，RoboTwin 2.0 57.1%）。
- **偏好树 ADAPT（2612.13296）**：在已验证示教轨迹上分支（sibling = 策略采样 + 最远点采样；corrective = 向参考动作插值；偏离轨的 corrective 还加回轨偏移）；先 probe m1 次、再用独立 m2 次新 rollout 定偏好，避免选择偏差；偏好只对前 h 个已执行动作算 DPO（Eq.15，按同状态配对数加权）；没有候选成功时用运动规划造「桥」回主干，流时间 τ* 重绘候选并按 likelihood ratio ρ 选最像策略的已成功桥，第二阶段用桥数据做 SFT（Eq.16）。
- **探索**：PACE-GRPO（2612.17766）三轴——输出空间扰动（去噪仍确定性，噪声注入最终动作）、时间一致（一个 chunk 共用偏移并带到下一 chunk）、窗口化（只在回合内短窗扰动）；RoboCasa / LIBERO-Plus / DexSuite + 真机。**其它**：DEPO（2612.15351，用已有 SFT 示教先学 dynamics + value 来导引 OOD 真机 RL：75 分钟 96.7%、54 分钟 73.3%）；GrowMoE（2612.08445）；StriPE（2612.05221，相位感知的两阶段）；PlanSpan（2612.36206，用 RL 学「执行几个动作再重规划」的 horizon policy，VLA 调用少 71–74%）；EXPLORE（2612.12304，测试时 RL）；RAEM（2612.12668，关键帧写/删的 RL）；VTLA-RL（2611.28752，视触觉）。

### 8.9 选型：从约束到方法（2026-12 版）

| 你的约束 | 首选 | 为什么 |
|---|---|---|
| 有 VLA + 真机、每任务只愿意练几小时 | RL Token / GigaBrain-R0 / PIVOT | 冻结大模型只学小残差或价值；GigaBrain-R0 5 任务均值 98%、PIVOT 4 任务单调升 |
| 只有离线日志（示教/失败/干预） | PIVOT（离线价值 + relabel）；Rehearsal（有 WM 时） | PIVOT 的 TRFO 可在异质离线数据上做；Rehearsal 用离线经验训 WM 再训策略 |
| 有高质量视频世界模型 / 可以训一个 | Rehearsal、Scaling WM-RL、WEVO | 短分支 / 关键起点 / rubric 奖励；WEVO 给了 WBC-WM 接口的完整参考 |
| 要做 flow VLA 的 online PPO | DAPC（先 Static，再 Learned） | 改动小、有 K=4 的证据；注意 Static 在 Goal/Spatial 反而更好 |
| 世界模型奖励不成、想换通用奖励 | Robotic Reward-R1（clip 构造别省） | 零样本跨套件，33 帧@512px；但下游收益尚未证实 |
| 想让 VLM 做多轮规划、失败能重试 | Native-RUA / RoboHarness-RL | 动作是代码/工具调用；有 rollback 与记忆；9B 可部署 |
| 数据是成对好坏、不想做 reward 工程 | ADAPT | 分支 rollout 给动作级偏好，冻结参考 DPO，无部署开销 |
| 参数/算力很紧 | PE-RL、单层 RL、LoRA/残差 | 单层更新媲美全量；PE-RL <0.5% 参数；GigaBrain-R0 只训小 actor-critic |

### 8.10 还没解决的事（读这些论文时要带着）

- **可复现性仍差**：本轮 9 篇深读里，只有 Native-RUA 有官方仓库（`scripts/train_rl.sh` 默认 LR 1.2e-6、batch 64；`projects/rl/rl_loss.py` 里能直接对到 eps_low=.2、eps_high=.28、dual_clip=3.0、tis_cap=2.0）、Reward-R1 有 HF 权重；GigaBrain-R0 的 github 仓库链接 **404**（论文写 “will be released”）、PIVOT 只有项目页、Rehearsal / Scaling WM-RL / WEVO / DAPC / RL Token 都没找到代码。很多数字是在私有数据/自研 WM 上取得。
- **协议不统一**：GigaBrain-R0 每任务 N=10 评估；WEVO 20 次/任务、单次运行；Reward-R1 20 步策略优化 ×2 seeds；Scaling WM-RL 228 任务 ×5；别把 98.0% / 75.0% / 70.70% / 59.7% 放同一个榜里。
- **WM 误差**：Scaling WM-RL 的 insertion 相关性 −0.651；Reward-R1 的想象成功率涨、仿真没涨；Rehearsal Table 3 的「预测保真度 vs 下游收益」也不总一致。**总要用真机闭环验证**。
- **目标函数未收敛**：TRFO 的信任域只是启发式；DAPC 的 learned credit 非无偏；Flow-GRO 的 GRO 不是 RL；很多「RL」其实是 advantage-conditioned imitation（π*0.6 谱系）或蒸馏（ReOPD）。分清 **policy gradient / weighted NLL / 蒸馏 / 偏好 / 纯筛选** 五种东西。
- **超参披露不均**：GigaBrain-R0 几乎不给 λ_p、γ、n、actor/critic 宽度；PIVOT 给得很全（但不给 b 的采样分布）；Native-RUA 按 benchmark 给了完整表 7。复现时先看「哪些数没给」——每篇 wiki 的 §5 末尾有缺失项清单。

### 8.11 本轮新增参考（arXiv）

- RL Token — 2604.23073（v2 2026-04-30）；Sight-RLT — 2612.07033；ARISE — 2612.05720
- GigaBrain-R0 — 2612.26856
- PIVOT / TRFO — 2612.13002；JKO-GRPO — 2611.29646；OVOGO — 2611.30477；Flow-GRO — 2612.30686；Trust Region Q-Adjoint Matching — 2612.38580
- DAPC — 2612.30083
- Rehearsal / Saros / RIMPO — 2612.34257；Scaling RL in World Models — 2612.35592；WEVO — 2611.25251；WoVR — 2602.13977；World-VLA-Loop — 2602.06508；ReCal-VLA — 2611.41252；LS-MBPO — 2611.27645；GroundedDream — 2611.36926
- Robotic Reward-R1 — 2612.19314；Vision-Language Judges Prevent Reward Hacking — 2612.33811；ESC — 2612.09598；ReFocus — 2611.32639；ForceSteer — 2612.37085
- ReOPD — 2612.26675；MF-OPD — 2612.41128；GeoMerge-OPD — 2611.30632
- Native-RUA — 2612.28879；RoboHarness-RL — 2611.32016；Fast-RUA — 2612.06021；PyRUA-Coder — 2612.17172
- ADAPT — 2612.13296；PACE-GRPO — 2612.17766；DEPO — 2612.15351；HATSUNE — 2612.34118；DC-HIL + VRA — 2612.05206；RRL-AC — 2612.01035；PE-RL — 2611.39685；Single-layer RL — 2611.37735；GrowMoE — 2612.08445；StriPE — 2612.05221；PlanSpan — 2612.36206；EXPLORE — 2612.12304；RAEM — 2612.12668；VTLA-RL — 2611.28752
- 调查底稿（arXiv API 原始列表，60 篇标题+摘要）：`G:\ticket\auto_docs\rl_2026_12\arxiv_vla_rl_abstracts.md`（本机）

---

> **Part II 开始（§9 起）**：从这一节起，文章从 VLA/WAM 后训练转入 LLM 公司的大规模 RL 与 Infra；§24 再把视角拉回具身，回答「VLA/WAM 搭配世界模型做闭环 RL」的系统与 infra 问题。

## 9. TL;DR：十二句话

1. **瓶颈在 rollout，不在梯度**。大规模 RL 里 GPU 时间主要花在「生成轨迹」：NVIDIA 的 Qwen3.5-397B GRPO 记录里，64 GPU 配置下一条 rollout 约 140 s，其中 decode 占一半以上，工具调用只占 ~5%。训练步在等最慢的轨迹。
2. **训练步长决定 rollout 的延迟预算**。不是「推理越快越好」，而是「让 trainer 不等」：NVIDIA 用 trainer step time 反推每条 rollout 的 latency budget，并把 staleness 限制在 **最多 4 个训练步**（最多 5×512 条在途），据此选 prefill/decode 布局。
3. **大模型公司的共同结构 = 训推解耦（或共卡混合）+ 异步 + 有界 off-policy + 预测式调度 + 权重高速同步 + 容错**。不同公司只是在「共卡 vs 分离」「同步 vs 异步」这条轴上选不同的折中点。
4. **MiniMax 的 Forge V1（M2.5 时代，2026-02）**：把 Agent 与训练解耦成「Agent Side / Middleware（Gateway + Data Pool）/ Training & Inference Side」；**Windowed FIFO（First-In-First-Out，先进先出）**（只看队列前 W=0.3N，窗口内乱序取、窗口边界严格阻塞）平衡吞吐与分布一致性；**Prefix-Tree Merging** 报告 **40× 训练加速**；混合 PD + 全局 L3 KV Cache；CISPO（Clipped Importance Sampling Policy Optimization，裁剪重要性采样策略优化）算法；接入 **10 万+** 真实 Agent 脚手架、最长 200k 上下文、日处理数百万样本。
5. **MiniMax 的 Forge V2（M4，2026-12）**：**3T 参数、1M 上下文、万卡集群**、每天几十组 Domain-Expert RL / MOPD（Multi-Teacher On-Policy Distillation，多教师在策略蒸馏）实验；**Predictive Rollout Scheduling**（每 5 s 用 AFlow 的 session 表预测剩余工具耗时/输出长度 → 预测式 P/D 配比）比固定配比 +51%、比滞后式 +13%；**Semi-Async** 只留少量节点跑 **Fast MegaEngine** 处理长尾（长尾推理耗时 −60%，rollout 端到端 1.2–1.3×）；**Checkpoint Service** + 专家热切换把 3T 权重切换压到 **10 s 以下**。
6. **M4 的算法配方只用几行**：单领域 Expert RL 用 **CISPO**（对重要性权重单侧裁剪并 stop-gradient，只拿它缩放策略梯度，按组内总 token 数归一化）；MOPD 把 advantage 换成「冻结专家 vs 学生」的 clipped logprob gap；**不做 reward、97%+ token 转成有效梯度**；**Staged Horizon Expansion** 先 32K 再扩长，用 <40% 算力追平或超过全长的专家。
7. **低精度 RL 的坑在「小更新被量化格点吞掉」**：M4 的 FP4（4-bit floating point，4 位浮点；E2M1，含 0 只有 8 个非负档位）下，小学习率的单步更新小于半格 → 用高精度 SFT master weights 起训 + **Stochastic Rounding**；AdamW 的 ε 从 1e-15 调到 ~1e-7，Muon 动量 0.95→0.80，压住 on-policy 的残差漂移与 MOPD 过冲。
8. **训推数值一致是「第一性原理」级问题**：MiniMax 把 **bit-wise 对齐**做成常态配置（训练 / 推理 / 端到端效率 87.50% / 97.25% / 95.64%）；DeepSeek V3.2 用无偏 KL、off-policy sequence masking、**Keep Routing**、**Keep Sampling Mask**；Kimi K2.5 用 token-level log-ratio 掩码；Qwen3.5 用 FP8（8-bit floating point，8 位浮点）端到端 + rollout router replay；2026 年还有 CIS（logit 位移校准的重要性采样）与 IsoExec（跨引擎按位一致的执行系统）。
9. **DeepSeek 走的是另一条路**：V3.2 用 GRPO + 6 个领域专家蒸馏 + 混合 RL，**后训练算力超过预训练的 10%**；V4 把 mixed RL 换成 **OPD（On-Policy Distillation，在策略蒸馏）**（全词表 on-policy 蒸馏，teacher 权重分片存中央存储、只缓存最后一层 hidden、按 teacher 排序派发、TileLang 算 exact KL），并引入 **FP4 QAT（Quantization-Aware Training，量化感知训练）**、**token 粒度的 rollout WAL（Write-Ahead Log，预写日志）**、**百万 token 上下文的 RL 数据装载**与 **DSec（DeepSeek Elastic Compute，DeepSeek 弹性计算）沙箱**。
10. **Qwen / Kimi / Seed 的抓手各不相同**：Qwen3 用「大 batch + 每 prompt 多 rollout + off-policy + 熵控制」把 GRPO 稳定在 170 步内（AIME24 70.1→85.1）；Qwen3.5 的异步 RL 框架全解耦（3–5× 端到端提速、支持百万级 agent 脚手架）；Kimi K2.5 把 **100,000 并发 Agent 任务**放进 Rollout Manager（协程 + partial rollout + token-in-token-out）；Seed1.5-Thinking 用 **Streaming Rollout System** 把 on/off-policy 比例参数化并做序列长度负载均衡（KARP）。
11. **大模型公司的共同结论**：大规模 RL 是「吞吐 × 样本效率 × 稳定性 × 正确性」的系统工程 —— MiniMax 的 Forge V1 把它写成 `Effective Agent Training Yield = Throughput(A) × Sample Efficiency(A)`，约束是方差与收敛；M4 博客说「很多看似算法的问题，拆到底往往是数值偏置或长尾噪声」。
12. **扩展时先变的是「延迟预算」与「staleness 预算」。**8 卡可共卡同步；64 卡级通常会遇到 rollout/训练比例与 prefix cache 的问题；512 卡级以上会遇到长尾、partial rollout 与调度问题；千–万卡级才真正需要预测式调度、Checkpoint Service、EPLB（Expert Parallelism Load Balancing，专家并行负载均衡）、FP4/FP8、可抢占备机池与沙箱。

## 10. 先把问题定清楚（Marr L1）

| 问题 | 回答 |
|---|---|
| **① 解决什么问题** | 让「生成 rollout → 打分/验证 → 更新策略 → 同步新权重」这一闭环在 512–10,000+ GPU 上持续、稳定、高利用率地转起来；产物是一个能持续吃算力的 RL 后训练系统，而不是一次性的算法实验 |
| **② 问题的价值** | RL 后训练已成为前沿模型能力的主要增量来源之一：DeepSeek-V3.2 明确把「后训练算力超过预训练成本的 10%」作为 scaling 的成果；MiniMax M4 每天在万卡集群上并行跑几十组 Expert RL / MOPD 实验。RL 算力每放大一档，就要多一档的 infra 来把它变成有效梯度 |
| **③ 为什么能解决** | RL 与 pretraining / online serving 的负载形状完全不同：它是**闭环**——并发、每个 session 的轮数、上下文长度、工具剩余耗时都「自己可控、可预测」；轨迹可以**解耦**成生成段与训练段；前缀可**复用**（多轮工具调用 ~96% prefix cache 命中）；数值可以通过同源 kernel / router replay 对齐；失败可以分级处置。这些结构给了系统层巨大的优化空间 |
| **④ 怎么解决** | 参考架构（§11）：把 rollout 引擎、训练引擎、agent harness/沙箱、reward/verifier、数据缓冲、调度器、权重同步服务拆开；沿「共卡/分离」「同步/异步」选折中；用**有界 staleness** 而不是绝对 on-policy 换吞吐；把 train–inference 一致性当硬指标；最后补上容错、可抢占、低精度与长上下文 |

### 10.1 RL rollout 与在线 serving 不是同一个优化问题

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

## 11. 参考架构：一张图看全

> 图中 **TP/PP/EP/CP/DP** 分别指 Tensor / Pipeline / Expert / Context / Data Parallelism（张量 / 流水线 / 专家 / 上下文 / 数据并行）。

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
| 训练引擎 | Megatron-LM、FSDP（Fully Sharded Data Parallel，全分片数据并行）、DeepSpeed、NeMo RL、veRL、AReaL | TP/PP/EP/CP、重计算、显存 offload、FP8/FP4、MoE 路由一致 |
| 调度 | MiniMax **Predictive Rollout Scheduling** / **Windowed FIFO**、AReaL rollout controller、Seed1.5 **SRS（Streaming Rollout System，流式 rollout 系统）**、NVIDIA **latency-budget** | staleness、长尾、P/D 配比、on/off-policy 比例、延迟预算 |
| 权重同步 | HybridFlow **3D-HybridEngine**、**Checkpoint Service**、NeMo RL **nccl_reshard**、PipelineRL in-flight updates | reshard、zero-redundancy、RDMA（Remote Direct Memory Access，远程直接内存访问）、delta、原地热切换、不中断生成 |
| 数据/缓冲 | Forge **Data Pool**、AReaL replay buffer、DeepSeek WAL | token 级持久化、预抢占恢复、partial rollout 续写 |
| 奖励/验证 | GRM（DeepSeek V4 / Kimi K2.5）、rubric、rule-based、sandbox verifier | 便宜、抗 hack、可迁移、多 rubric |

## 12. MiniMax：从 Forge V1 到 Forge V2 / M4

> 依据：MiniMax 官方博客 [Forge V1](https://www.minimax.cn/blog/forge-scalable-agent-rl)（2026-02-12）、[Forge V2.0](https://www.minimax.cn/blog/forge-v2)（2026-12-04）、[M4 的 RL 与 MOPD](https://www.minimax.cn/blog/m4-rl-mopd)（2026-12-16）、[MiniMax-M1](https://arxiv.org/abs/2506.13585)、[MiniMax-M2 系列](https://arxiv.org/abs/2605.26494)。

### 12.1 演进：从 512 卡到万卡

| 阶段 | 时间 | 规模/模型 | 关键 infra / 算法 |
|---|---|---|---|
| MiniMax-M1 | 2025-06 | 456B MoE（45.9B active）· **512×H800 · 3 周 · 租金 $534,700** | 混合注意力（Lightning Attention）把长 CoT 的 RL 成本压下来；**CISPO** |
| Forge V1（M2.5） | 2026-02 | 10 万+ agent scaffolds · 200k 上下文 · 日处理数百万样本 | 三角色解耦；Windowed FIFO；Prefix-Tree Merging（40×）；hybrid PD + L3 KV Cache；CISPO；复合奖励 |
| M2 系列（M2→M2.7） | 2026-05→07 | 229.9B total / 9.8B active、256 experts、192K context、MTP（Multi-Token Prediction，多 token 预测） | Agent-native RL system（Forge）；窗口 FIFO；prefix tree merging；推理 kernel co-design；M2.7 自进化 |
| Forge V2 / M4 | 2026-12 | **3T 参数、1M 上下文、万卡集群**；每天几十组 RL/MOPD 实验 | 预测式调度；Semi-Async + Fast MegaEngine；Checkpoint Service + 专家热切换；bit-wise 训推一致；Tree-MSA；Rollout-Driven EPLB；DSpark + RAR（Rollout Anchor Replay，rollout 锚点回放） |
| M4 MOPD | 2026-12 | 28 个领域 expert 合入同一 student | CISPO + MOPD + Staged Horizon Expansion + FP4 QAT recipe |

### 12.2 Forge V1：先把「能不能训」跑通（架构与调度）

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

### 12.3 Forge V2（M4）：万卡规模的系统改造

Forge V2 的目标是「**3T 参数、1M 上下文、万卡集群**」下，每天并行几十组 Domain-Expert RL 与 MOPD 实验。原文把要解决的问题归结为三个：**训练稳定性、RL 正确性（recipe + infra）、集群性能（per-rank rollout/train 吞吐）**。

总体范式仍是「**训推共卡 + Partial Rollout**」，但围绕它做了 10 项关键改造：

#### 12.3.1 预测式 Rollout 调度（Predictive Rollout Scheduling）

- **观察**：RL rollout 是「完全封闭、全局受控」的系统 —— 总并发自己设、每个 session 的轮数/正在调的工具/上下文长度都知道。未来一段时间的推理需求**可以预测**，不像在线服务那样被用户流量驱动。
- **做法**：AFlow 维护全局 Session 表 → 模型化预测每个 session 的「剩余工具耗时 + 工具结果长度」→ **每 5 s** 把预测给 Forge；Forge 的全局 RL Scheduler 用运行期采集的 prefill/decode profile table + P/D 切换成本，建模最优 PD 配比；若切换收益超阈值就切（**原地 P/D 热切换 5–10 s**，除权重通信/reshard 基本无额外开销；状态/计算图/元信息启动期预捕获，只映射物理显存）。
- **效果**：Rollout 有效吞吐（Trajectory 完成数）比**固定配比 +51%**、比**滞后式切换 +13%**。

#### 12.3.2 Semi-Async + Fast MegaEngine：削长尾

- **问题**：长程 Agent 轨迹长度/轮数发散；on-policy 时每轮末尾大量 GPU 等；Partial Rollout 时最慢的卡在 FIFO 窗口头，并且跨多轮的超长轨迹 off-policy 偏差越积越大。
- **做法**：不是全异步（算力比例固定、全局 off-policy 难控），而是 **Semi-Async**：绝大部分节点保持共卡切换，**只在训练阶段留少量算力跑 Fast MegaEngine** 让未完成长尾继续「工具调用 + 推理」。每轮开头 Prefill/Reprefill 之后，RL Scheduler 按「AFlow 预测的剩余轮数、输出长度、工具耗时」+「对训练窗口的阻塞程度」动态把轨迹路由到 Fast MegaEngine（例如所在 group 只剩最后一条、或卡在 FIFO 头部阻塞多组已完成轨迹时优先）。
- **Fast MegaEngine**：面向 M4 的多 batch 并发、低延迟 Megakernel + 静态计算图，融合稀疏注意力、MoE、DSpark 投机解码，并去掉小 batch 下跨进程调度同步。DSpark 接受长度 5 时**单请求 >835 tok/s，32 并发 4,550 tok/s**。
- **效果**：长尾轨迹推理耗时 **−60%**，Rollout 端到端 **1.2–1.3×**。

#### 12.3.3 Checkpoint Service 与 MOPD 专家热切换

- **问题**：MOPD 可能同时挂 **40 多个**领域 expert 给 student 的轨迹打分；每个领域请求量极不均匀，如果每个 expert 独占实例会大量 idle；但切权重若每次读盘上百秒，省下的算力又赔回去。
- **做法**：统一 **Checkpoint Service** 管「文件存储 / 内存 / 显存」多级存储 + 权重格式转换/传输。权重预先从文件读到分布式池，切换时实例 **RDMA** 拉分片。进一步做 **Delta-Based Expert Hot-Switching**：同源基座微调出的专家权重差很小，预先算 delta 并压缩（只占完整权重 **1–10%**）；切专家只传 delta + accelerator 解压。调度上通常「候选排队明显更多才切」，但**当下一批只差几个未打分样本就发车**时会阻塞抢占，清空队头。**3T 模型的权重切换 <10 s**。

#### 12.3.4 最小化效率损失的「训推完全一致」（bit-wise alignment）

- 目标：训练前向与推理前向的**输出分布逐位一致**（不是「差不多」），且不能以效率崩掉为代价。
- 两条实现原则：
  1. **批次不变性**：任一批次、chunk、并行切分下结果不变——例如 split-k=1 的 GEMM、TP 归约走固定求和树。
  2. **逐模块对齐**：两侧用同样的 quantizer/量化字节、同样或逻辑等价的 kernel；对齐 router 与 indexer 的 score/top-k 选块逻辑。
- 取舍原则：**耗时大头（推理）优先保留自己的实现**——比如 MoE 让训练侧调用推理侧 MegaMoE 替代原生 MoE；推理占比很小的模块（RMSNorm 等）让推理复刻训练实现，并用手写融合算子补 layout 转换。
- **代价**（对齐后/对齐前）：训练 **87.50%**、推理 **97.25%**、端到端 **95.64%**。

#### 12.3.5 Tree-MSA：多轮 + 上下文改写下压低训练算力

- 与 V1 的 prefix-tree merging 同源，但适配 M4 的稀疏注意力架构（MSA）。
- 把同一轨迹多个分支合并成单棵前缀树，**重链优先**（沿最大子树遍历）展平为一维序列，让每个分支的可见前缀成为少量连续区间、避免树形 mask 碎片化；上下文并行按**真实可见面积**均衡各卡负载、通信与计算重叠；稀疏注意力把树形 mask **预编译为跨层复用的执行计划**。
- 结果：AutomationBench 上 reward 曲线与 baseline 全程重合（等价），训练后段单步加速最高 **1.77×**。

#### 12.3.6 Rollout-Driven EPLB：用 rollout 路由记录驱动专家负载均衡

- 预训练做 EPLB 一般用「历史 step 的 MoE 负载」预测下一步；RL 有 rollout→train 的链路，**rollout 里的逐 token 路由记录就是当前训练步最准的负载分布**，也能预示下一轮 rollout 热点。
- 训练侧：每步前按 mini-batch 的 rollout 路由统计做跨节点 **Expert Shuffle**；step 内每层局部热点再做**节点内 Expert Replication**（流式拷进临时缓冲、用完即还，不增加常驻显存）。
- 推理侧：每次同步新权重时顺手按上一轮路由统计重排跨机专家映射与冗余副本槽位。
- 效果：vs 无 EPLB，训练效率 **+15%**、推理 Decode 吞吐 **+18%**、小 EP prefill 场景 **+6%**。

#### 12.3.7 DSpark 联合训练与 Rollout Anchor Replay（RAR）

- 推理用轻量 draft 模型 DSpark 做投机解码；策略漂移会让冻结 draft 的接受长度（EAL，Expected Acceptance Length，期望接受长度）从 4.42 掉到 4.23（Coding RL 上前后 10 步均值）。直接联合训 DSpark 压不住。
- 发现：**拒绝发生在主模型高熵位置**，这些被拒位置成为下一轮 draft 的起点（anchor）→ 实际 anchor 分布不是均匀的；全序列均匀采样会采到大量「本来接受率就高」的低熵 anchor。
- **RAR**：rollout 时记下真实 anchor 位置，训练时只在这些位置采样 → EAL 全程稳在 **4.4–4.6**。

#### 12.3.8 Shared Vision Encoder：图像/ViT 只算一次

- 冻结 ViT 的 RL 训练里，训练侧可以复用推理侧已经算好的 ViT embedding（只要预处理与 ViT 逐位对齐）；把 Vision Encoder 变成训推共用节点，rollout 算完的 ViT embedding 写进全局存储池，多轮请求的 prefill 与 trainer 共用。
- 效果：多模态 RL 端到端吞吐 **+5–10%**（取决于视觉负载）；原始图像与 ViT 激活从训练显存清掉、避免干扰 PP 流水线。

#### 12.3.9 容错与稳定性（万卡下每天几十组实验）

- **每个 iter 异步快照**：iter 结束把模型+优化器状态异步落盘（与权重同步、rollout 并行，不在关键路径）→ 崩溃最多回退 1 个 iter；落盘确认后释放内存副本，通过动态挂载把**这部分内存给 rollout 当 L3 KV Cache 池**。
- **HBM（High Bandwidth Memory，高带宽内存）常驻权重**：每次同步完权重把「显存物理句柄」交给本机轻量 holder 进程（只持引用、不拷贝）；推理实例崩溃后新实例取回句柄约 **7 s** 原地恢复；跨机则从 Checkpoint Service 内存平面拉。全程最大 <1 分钟；沙箱连接不断，在途请求带前缀迁移续写。
- **按故障类型分级**：偶发故障（进程崩溃）原地重启 worker；ECC/网卡等硬件故障从备机池调新节点替换，任务无需整体重启。
- **可抢占备机池**：备机平时作为低优先级 Rollout 节点干活 + 贡献 DRAM/SSD 扩充全局存储池；被高优任务抢占时把在途请求路由走并保存轨迹；顶替故障机时从 Checkpoint Service 拉最新权重+训练状态，秒级换机。

#### 12.3.10 AFlow：把 Agent 执行从 Forge 拆出去

- Forge V1 阶段只在代码层尽量隔离 Agent；M4 阶段要同时训 Claude Code、Codex、OpenCode、MiniMax Code 等**黑盒/白盒 harness**，还要跑桌面操作、3D 建模、网络攻防靶场等 → 把 Agent 执行/环境管理拆成独立 **AFlow**。
- 通过 OpenAI/Anthropic API 兼容的推理网关接入：**外部 harness 不改代码**，只需把模型地址指到网关；网关注入采样预算和轨迹 ID，自动区分「哪些请求要参与策略更新、哪些是旁路推理（compaction/总结）」，让训练行为与线上一致。
- 三层：**任务表示**（query、harness 配置、沙箱镜像、判分逻辑、预算，兼容 Harbor/Uni-Agent/AFlow 格式）→ **Agent & Service 抽象**（Agent 接黑盒/白盒 harness；Service 把 CPU/GPU 容器沙箱、虚拟桌面、数据库、判分器做成可插拔）→ **运行时**（分布式调度/隔离大规模有状态会话，支持多 worker 共享同一沙箱拓扑）。
- M4 研发期间 AFlow 日常承载 **40+ 的 harness×任务组合和数百万沙盒**。

### 12.4 M4 算法配方：CISPO、MOPD、Staged Horizon 与 FP4

> 依据：[MiniMax-M4 的 RL 与 MOPD](https://www.minimax.cn/blog/m4-rl-mopd)（2026-12-16）。

#### 12.4.1 单领域 Expert RL：CISPO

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

#### 12.4.2 MOPD：多专家 On-Policy Distillation（取代 reward RL 的合入阶段）

- **为什么**：把各领域 expert 的 RL 全混成一次大锅，会因轨迹长度、沙箱环境、reward 尺度不同而互相干扰；而且各方向数据/verifier 成熟度不同步，没法一起迭代。先拆 expert 并行训、再 MOPD 合入能**解耦迭代节奏**，老方向出新 expert 可替换、新方向可中途加入。
- **做法**：学生模型在环境里 **on-policy** 采样轨迹；对应领域**冻结 expert** 对同一前缀做一次 batched prefill 算学生采样 token 的 logprob；把 CISPO 的 `A_{i,t}` 换成裁剪后的「专家 − 学生」logprob 差：
  `A^{(d)}_{i,t} = clip(log π_{E_d}(y_t|x,y_<t) − log π_roll(y_t|x,y_<t), −c_A⁻, c_A⁺)`
- **省什么**：不在全词表上算/传 logits（3T 规模下代价太大）；**只在 sampled token 上算信号**；不做 reward 打分 → **97%+ 的生成 token 都能转成有效梯度**（只要轨迹没触发 error）。
- **实测**：top-k、优势归一化等 OPD 改动收益有限；核心是干净稳定的监督信号 + 稳健的训练 recipe。
- **Staged Horizon Expansion（针对 192K/512K 长上下文 expert）**：直接跑全长 MOPD，学生早期偏差会在多轮交互中累积成 context drift，尾段 OOD 偏差还会稀释前段干净信号。改为先在 **32K（或 64K）** 短窗口训练前缀 → 按需扩到 64K/128K 补齐尾段。因为 OPD 是**逐 token 密集监督**，短前缀已包含足够信号。结果：在 DeepSWE v1.1、ProgramBench、AutomationBench 上，前缀阶段只用全长 **10–15%** 卡时追平 **80%+** 差距；扩长后以 **<40%** 算力追平或略超 expert；全长起训用 **2.5 倍+**（保守估计）算力仍未追平。

#### 12.4.3 FP4 / 低精度 RL 的坑与 recipe

- M4 从 **1M 上下文 mid-training 起开启 QAT**，SFT 与 RL 全程与线上推理同一套量化：MoE 路由专家 + MSA2 indexer 的 Q/K 用 **分块缩放 FP4**（E2M1；每 token 激活 66B、总参数 2.74T、每层 1 个 shared expert + 384 routed experts）；注意力投影、shared expert、MSA2 主分支用 FP8；反向传播用反量化操作数跑 BF16 GEMM；推理/rollout 直接用 native FP4 权重。
- **坑**：小学习率下 FP32（32-bit floating point，32 位浮点）master weights 单步更新常小于 FP4 半格宽；若从已量化权重冷启动，384 个路由专家的 4-bit 码字前几十步几乎不跳格 → 早期涨分慢、entropy/PPL 不动。**两个修正**：(a) 从**高精度 SFT master weights** 起训保留亚格点余量；(b) 同步 FP4 权重时用 **Stochastic Rounding**，让微小更新在期望上无偏地传到 rollout。
- **优化器调整**：二维主干矩阵用 **Muon**，Embedding/Norm/LM Head 用 **AdamW**。on-policy policy gradient 对未采样词表的 softmax 残差极弱，原 AdamW ε≈1e-15 会把残差放大成满额步长 → 词表/Norm 漂移、重复循环；**ε 调到约 1e-7**。Muon 默认动量 β=0.95 在 Semi-Async MOPD 的动态分布下惯性过大 → **β 降到 0.80**（含 Nesterov lookahead 后单步梯度占 74% 方差能量）；稳态专家-学生 logprob gap 从 −0.060 收敛到 −0.048。
- **回退案例**：MOPD 训出死循环模型时，只回退 `lm_head` 里相对起点 L2 位移最大的 **5,000 行 rare token 权重**（不动主干），通用办公/工具交互死循环率与 OOD 掉分几乎恢复——说明「稀疏词表残差放大」是真实的 infra 层数值问题，而非纯算法问题。

## 13. DeepSeek：V3.2 的「稳定 GRPO 配方」与 V4 的「后训练基础设施」

> 依据：[DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)（2025-12）、[DeepSeek-V4](https://arxiv.org/abs/2606.19348)（2026-06）、[DSec](https://arxiv.org/abs/2609.22978)（2026-09）。

### 13.1 V3.2：Scaling GRPO 的稳定化

DeepSeek-V3.2 的 post-training 管线：**specialist distillation + mixed RL** —— 6 个领域（数学、编程、一般逻辑推理、一般 agentic、agentic coding、agentic search）各自有专家模型，均从同一预训练 checkpoint 微调 + **大规模 RL**；然后把专家数据蒸馏回一个模型，再做「推理 + agent + 人类对齐」混合的 RL。原文明确：**后训练计算预算超过预训练的 10%**，并且 RL 持续「thousands of steps」。GRPO 上叠加了四个稳定化技巧：

| 技巧 | 做法 | 为什么 |
|---|---|---|
| **Unbiased KL estimate** | 把 K3 估计器用 `π_θ/π_old` 的重要性比修正，使 KL 的梯度无偏 | 原 K3 在 `π_θ ≪ π_ref` 的 token 上会给巨大无界权重 → 噪声累积破坏后续样本质量 |
| **Off-policy sequence masking** | 只有「负优势且 old/current policy 的 KL 超过阈值 δ」的序列被 mask（`M=0`），其余保留 | 大批 rollout 分多个 mini-batch 做多步梯度 + 推理/训练引擎不一致 → 必然有 off-policy；负样本最伤（「模型从自己的错误里学得最多，但高度 off-policy 的负样本会误导」） |
| **Keep Routing** | 保存采样时（推理框架）的 MoE 专家路由路径，训练时强制同一路径 | 同输入在推理/训练 MoE 路由不一致 → 活跃参数子空间突变；DeepSeek 自 V3-0324 起默认采用 |
| **Keep Sampling Mask** | 保留采样时 top-p / top-k 的截断 mask，在训练时对 π_θ 施加同一 mask | 截断让 old/new policy 的动作空间不同 → 违反 importance sampling；与 top-p 合用还能保语言一致性 |

原文还给出「无偏 KL 估计 + 混合 RL」让推理/agent/对齐三类任务在一个 RL 阶段互相促进、避免多阶段训练的灾难性遗忘。

### 13.2 V4 的 post-training 基础设施（沿用 V3.2 框架 + 五项增强）

> V4 的 §5.2 明确说「post-training infrastructure is built upon the scalable framework developed for DeepSeek-V3.2」；§5.1 说 V4 把 mixed RL 阶段整个换成 **OPD**（On-Policy Distillation），specialist 阶段仍用 GRPO。

1. **FP4 Quantization-Aware Training（QAT）**：MoE 专家权重（GPU 显存大头）+ CSA indexer 的 QK 路用 MXFP4；index score 从 FP32 降到 BF16（top-k selector 2× 加速、保留 99.7% KV 召回）。FP4→FP8 反量化「无损」是因为 E4M3 比 E2M1 多 2 个指数位，子块 scale 比例被 FP8 动态范围吸收；整个 QAT 可复用 FP8 训练框架。训练时用 fp32 master → fp4 → dequant fp8 做前向/反向（STE）；**rollout 阶段直接用 native FP4**（与线上部署一致）。
2. **大规模 Full-Vocabulary OPD 的 teacher 调度**：支持「数量基本无上限、每个可达万亿参数」的 teacher。所有 teacher 权重 offload 到集中式分布式存储，teacher 前向时按需加载 + ZeRO（Zero Redundancy Optimizer，零冗余优化器）-like 参数分片；**只缓存最后一层 teacher hidden states**，训练时再取回并经各自 prediction head 还原全 logits（避免把 >100k 词表 logits 落盘/驻留显存）；数据派发时**按 teacher index 排序**，每个 mini-batch 每个 teacher head 只加载一次、设备上同时最多一个 teacher head；所有加载/offload 异步后台完成；teacher-student 的 exact KL 用专用 **TileLang kernel**。
3. **可抢占、容错的 Rollout 服务**：给每个生成请求一个**token 粒度的 Write-Ahead Log（WAL）**，每生成一个 token 立即追加；被抢占时暂停引擎并保存未完成请求的 KV cache，恢复时用持久化 WAL + KV 续写；硬件错误时用 WAL 重放 prefill 重建 KV cache。原文强调**从零重生成未完成请求在数学上是错的**（引入 length bias：短响应更可能活过中断，重生成会让模型偏向更短输出）；如果推理栈 batch-invariant 且确定，也可用相同随机种子重生成，但要多跑 decode 更慢。
4. **百万 token 上下文的 RL 数据装载**：把 rollout 数据拆成「**轻量 metadata**」（整条轨迹的 metadata 可一次性加载做全局 shuffle 和 packing 布局）+「**重的 per-token 字段**」（经共享内存 data loader 加载、消除节点内冗余，mini-batch 粒度用完即释放）；设备上 mini-batch 数动态决定，权衡吞吐与 I/O overlap。
5. **DSec 沙箱**（见 4.3）。

### 13.3 DSec：Agentic 训练的沙箱基础设施

- **定位**：DeepSeek 生产级沙箱平台，服务 V3.2 到 V4.1 的 RL 训练与评测（[arXiv:2609.22978](https://arxiv.org/abs/2609.22978)）。
- **三个 Rust 组件**：API gateway（Apiserver）、per-host agent（Edge）、集群监视器（Watcher）；自研 RPC，横向扩展在 **3FS 分布式文件系统**之上；单集群管理**数十万并发沙箱实例**。
- **四种执行底座，一套 SDK（libdsec）**：Function Call（预热容器池，无冷启动）/ Container（Docker 兼容，EROFS（Enhanced Read-Only File System，增强只读文件系统）按需加载）/ microVM（Firecracker，VM 级隔离）/ fullVM（QEMU，任意 guest OS）；四者共享同一 API（命令执行、文件传输、TTY），切换只是参数。
- **镜像/存储**：容器 base image 与提交层是 3FS 上的只读 EROFS 层、直接挂进 overlay lowerdir（metadata 本地、数据块按需从 3FS 取）；microVM 用 overlaybd（只读 base 在 3FS，写本地 CoW 层，可链式快照）。
- **密度**：减少虚拟化下重复 page-cache footprint、安全 overcommit 的内存回收、减少容器运行时 spinlock 争用 → 提升单机装箱密度。
- **轨迹日志**：每个沙箱有全局有序的 trajectory log（每条命令调用+结果）——支持三件事：**client fast-forwarding**（训练被抢占、沙箱资源保留，恢复时复用已缓存结果，避免非幂等操作重执行）、细粒度 provenance、确定性重放。
- **与 RL 框架的协同**：agent loop 与 GPU 训练作业解耦（agent 容器挂在 DSec 上）；`pack_diff` 让 agent 可以把一次交互会话 checkpoint 成可复用环境；被抢占时沙箱可暂停/恢复；访问控制防「环境构建者」和「运行时 agent」信息泄漏。

## 14. Qwen：从 Qwen3 的 GRPO 到大模型并行 + 异步 RL 框架

### 14.1 Qwen3（2025）：把 GRPO 的「大 batch + 多 rollout + 熵控制」讲清楚

- 后训练四阶段：Long-CoT Cold Start → **Reasoning RL（3,995 个 query-verifier 对，GRPO）** → Thinking Mode Fusion（SFT 融合 think/no_think）→ General RL（20+ 任务）→ 强到弱蒸馏。
- 原文经验：**大 batch size + 每个 query 高 rollout 数 + off-policy 训练提样本效率**，同时「控制模型熵稳定上升或保持稳定」是稳定训练关键；Qwen3-235B-A22B 的 AIME'24 从 70.1 升到 85.1 共 **170 个 RL step**，单次 RL run 无人工调参。
- General RL 用三类奖励：rule-based（指令遵循、格式遵循）、有参考答案的 model-based、无参考答案的 model-based（用人类偏好数据训练的 reward model）。
- 强到弱蒸馏：把大模型 logits 直接蒸馏到小模型，**仅需四阶段训练 1/10 的 GPU 小时**。

### 14.2 Qwen3.5（2026-02）

- 模型：Qwen3.5-397B-A17B，**397B 总参数 / 17B 激活**，Gated DeltaNet 线性注意力 + 稀疏 MoE 混合架构；原生多模态、201 语言/方言、250k 词表。
- 后训练收益「主要来自把所有能想到的 RL 任务与环境大规模扩展」，重点在**提高 RL 环境的难度与泛化性**而不是在窄类别上刷指标。
- **可扩展异步 RL 框架**（官方博客原话的要点）：
  - **完全解耦的训练-推理架构（fully disaggregated training-inference）** → 更高硬件利用率、动态负载均衡、细粒度故障恢复；
  - 技术：**FP8 端到端训练**、**rollout router replay**、**speculative decoding**、**multi-turn rollout locking**；
  - **系统-算法协同设计**：有效**约束梯度 staleness**、缓解数据偏斜（data skewness）；原生支持 agentic 多轮交互、无框架造成的中断；可容纳 **百万级 agent scaffolds 与环境**；
  - 总体 **3–5× 端到端加速**。
- 同代多模态：异构基础设施解耦视觉/语言并行（混合数据训练吞吐接近纯文本的 100%）；native FP8 管线 + runtime 监测敏感层保留 BF16 → 激活显存降约 50%、提速 >10%。

### 14.3 量化的 infra 范本：MLPerf Training v6.1 Qwen3.5-397B GRPO

NVIDIA / MLCommons 的公开提交给了「大规模 RL 该怎样选 rollout 布局」的完整案例（[NVIDIA 技术博客](https://developer.nvidia.com/blog/nvidia-tensorrt-llm-delivers-fastest-mlperf-v6-1-rl-training-on-nvidia-vera-rubin/)，2026-12-14）：

- **成绩**：56× Vera Rubin: **28.47 min**；64 GPU（Nebius，NeMo RL + TensorRT LLM）: **24.82 min**；另有 1,024 GPU 提交。
- **benchmark 规模**：Qwen3.5-397B（MoE，17B active，Gated DeltaNet 占 3/4 层），GRPO，约 10 个训练步（不含验证）；**global batch 512 trajectories/step**，trainer 收齐 512 条才开下一步。
- **staleness 上限 4 步** → 在途/等待轨迹理论上限 5×512；latency budget = trainer step time ×（可容忍的并发）。
- **64 GPU 下 rollout ~140 s**：decode >50%，工具 ~5%，其余为 prefill/调度/等待；每个 agent 轨迹约 30 次依赖调用（上下文 8k→30k，每轮新 ~1.4k token，**prefix cache 命中 ~96%**）。
- **布局选择**：56/64 GPU 用 **disaggregated DEP**（prefill、decode 各自 DP attention + EP，最小 prefill 服务器 4 GPU；同样 8 GPU 拆成两个 4-GPU prefill 比一个 8-GPU 的 context-path 时间 −35%）；1,024 GPU 用 **aggregated TEP**（TP attention + EP，低延迟但更吃卡）。选型方法：画「per-GPU throughput vs rollout latency」曲线，用延迟预算挑 throughput 最高的点；prefill/decode 利用率都压到 <70%，按边际收益分配 GPU。
- **优化细节**：attention DP 的 host 同步合并成 2 次 → 每步 −16%；TEP 路径 piecewise CUDA graph → 64-GPU aggregated 端到端 −24%，多节点 all-reduce 在 Ray 下 −11%；GDN 算子融合 + mixed batch 专用 decode 路径 → 混合 prefill/decode 的 host 时间 −16–19%；NeMo RL **shard-to-shard refit（nccl_reshard）** 从 trainer 直接把每个 expert 发给存它的 rollout GPU，配合 TRT-LLM 整栈加载 → refit **21 s → 2.5 s（−88%）**，refit 约占训练步 4%。
- **RL rollout 需要 `logprob` 与 in-flight weight update**（TensorRT-LLM 支持 pausing/resuming generation、agentic training API、Ray orchestrator）。

## 15. Kimi：K2.5 的统一 Agentic RL 与硬件 infra

> 依据：[Kimi K2.5: Visual Agentic Intelligence](https://arxiv.org/abs/2602.02276)（2026-02），附录 D「Unified Agentic Reinforcement Learning Environment」、附录 C「Infra」、§4.5。

### 15.1 统一 Agentic RL 环境

- 标准化 **Gym-like 接口**；可插拔组件：**Toolset**（带沙箱的各类工具）、**Judge**（多面奖励信号）、prompt 多样化/指令遵循模块；组件与核心 agent loop 动态组合。
- 执行层：**每个 agent 任务是独立异步协程**；任务可**递归触发 sub-task rollouts** → 天然支持 Parallel-Agent RL、Agent-as-Judge 等多 agent 范式；**Rollout Manager 在 RL 期间编排多达 100,000 个并发 agent 任务**，细粒度控制支持 **partial rollout**；每个任务激活时从池里取带沙箱和专用工具的环境实例。
- **Token-in-Token-out**：保留推理引擎输出**所有 token 的 logprob** 做 train–inference mismatch correction；**为 RL 定制推理引擎 API**；为只能走标准 LLM API 的黑盒环境提供 **LLM Gateway** 代理（记录请求/响应细节）。
- 监控/调试：性能 profiling、数据可视化与验证工具（高并发异步系统要同时保 correctness 与 performance）。

### 15.2 训练 infra（K2.5 继承 K2）

- 集群：**NVIDIA H800**，节点间 **8×400 Gbps RoCE**。
- 并行：**16-way Pipeline Parallel（含 virtual stages）+ 16-way Expert Parallel + ZeRO-1 Data Parallel**；训练节点数可为任意 32 的倍数；EP all-to-all 与计算在 **interleaved 1F1B** 下 overlap；**selective recomputation**（LayerNorm/SwiGLU/MLA up-projection）、不敏感激活压到 FP8-E4M3、其余激活 offload 到 CPU 并流式 overlap。
- **DEP（Decoupled Encoder Process）**：多模态训练中把 vision encoder 在所有 GPU 上复制；每步三段——① Balanced Vision Forward（按图像/patch 数均匀分到所有 GPU，丢弃中间激活只留最终输出，再 gather 回 PP Stage-0）→ ② Backbone Training（纯文本并行策略直接复用）→ ③ Vision Recomputation & Backward。结果：**多模态训练效率达到纯文本的 90%**，解耦了视觉与主干的并行策略。
- 算法要点：**token-level log-ratio 裁剪**（`clip(ratio, α, β)`；不管优势正负，只按 log-ratio 越界就置零梯度）→ 抗 off-policy drift；optimizer **MuonClip**；**Toggle** 交替「预算受限 phase」与「标准 scaling phase」兼顾 token 效率与推理时 scaling；reward 含 rule-based outcome、budget control、**Generative Reward Models（多 rubric，防 reward hacking）**、视觉任务专用 F1/IoU/edit-distance/计数 reward。

## 16. ByteDance Seed：Streaming Rollout、DAPO、VAPO 与 veRL

> 依据：[Seed1.5-Thinking](https://arxiv.org/abs/2504.13914)、DAPO（Decoupled Clip and Dynamic Sampling Policy Optimization，解耦裁剪与动态采样策略优化；[论文](https://arxiv.org/abs/2503.14476)）、VAPO（Value-based Augmented Proximal Policy Optimization，基于价值的增强近端策略优化；[论文](https://arxiv.org/abs/2504.05118)）、[HybridFlow](https://arxiv.org/abs/2409.19256)。

### 16.1 Seed1.5-Thinking 的 Infra 章

- **框架**：Ray 集群 + **HybridFlow** 编程抽象；dataloader 与 RL 算法放在**单进程 Ray Actor（single controller）**；训练与生成放在 **Ray Worker Group**（暴露 `generate_response / train_batch` 等 API，内部 SPMD（Single Program, Multiple Data，单程序多数据）跑重活）。
- **混合引擎（hybrid engine）**：所有模型 co-locate，训练/生成切换时 GPU 不空闲。
- **Streaming Rollout System（SRS）**：观察到 Long-CoT 生成因不同 prompt 响应长度差异巨大 → straggler 严重。SRS 部署独立的 streaming 计算单元，用参数 **α∈[0,1]** 定义「用最新模型版本 on-policy 生成的比例」，剩余 `(1−α)` 由旧版本快照**异步续写 partial generations**；动态调整 on/off-policy 样本比例；环境交互阶段用 **FP8 策略网络**（PTQ + 误差补偿 range scaling）。
- **三层并行**：TP（层内）+ EP（动态专家分配）+ SP（上下文 chunking）；kernel auto-tuner 按实时负载选 CUDA kernel。
- **训练系统**：TP/EP/CP 组合 FSDP（attention 用 TP/CP，MoE 用 EP）；**KARP** 算法把 mini-batch 内序列按长度重排，均衡各微批的计算；layer-wise recomputation、activation/optimizer offload；**AutoTuner** 用 profile-based 内存模型估计并搜索最优并行配置；**ByteCheckpoint** 支持跨不同分布式配置恢复（弹性训练）。

### 16.2 DAPO（2025-03）

verl 上训练、Qwen2.5-32B base，**AIME 2024 从近 0% → 50%**，只用 DeepSeek-R1-Zero-Qwen-32B 一半训练步。四个算法改动：

- **Clip-Higher**：`ε_low=0.2, ε_high=0.28`（解耦上下界），给低概率 token 更大的上界 → 保持熵/探索；
- **Dynamic Sampling**：过滤掉「全对或全错」的 zero-gradient 组，保持有效梯度 batch 大小；
- **Token-Level Policy Gradient Loss**：不再 sample-level 平均，改为按总 token 归一化，使长 CoT 中每个 token 等权；
- **Overlong Reward Shaping**：预期最大长度 16,384、软惩罚 cache 4,096（最大生成 20,480），对超长截断做软的 reward reshape。
- 训练配置：prompt batch 512 × 16 responses → mini-batch 512 → 每 rollout 16 次梯度更新；lr 1e-6（20 rollout steps warm-up）。

### 16.3 VAPO（2025-04）

actor-critic（PPO 家族）针对 long-CoT 的改造，Qwen-32B AIME'24 **60.4**（DAPO 50；VAPO 用 60% 的 DAPO steps）。要点：value model 用 reward model 初始化并 **50 步 warmup**；**decoupled GAE**（value 用 λ=1 的 return 学，policy 用单独的 λ）；**长度自适应 λ_policy=1−1/(α·l)，α=0.05**；clip-higher 0.2/0.28；token-level loss；**positive-example LM loss（权重 0.1）**；512 prompts × 16 采样、mini-batch 512。消融显示去 Value-Pre-training 掉到 11，去 Decoupled-GAE 掉到 33 → 说明 critic 的大小与稳定性同样是 infra 议题（critic 要跟上 policy）。

### 16.4 HybridFlow / veRL（开源底座）

- 编程模型：**single controller + SPMD workers** 的层次化 API；算子是 RL 算法与具体分布式实现的解耦。
- **3D-HybridEngine**：同一批 GPU 上顺序做「actor 训练 → actor 生成」；训练用 `p-t-d` 并行组、生成用 `pg-tg-dg-d` 微 DP 组，`d_g = p·t/(p_g·t_g)`；**zero redundancy model resharding**（训练权重在生成阶段直接复用，无冗余副本）+ 生成结果 all-gather + 权重按训练并行重新切分。
- **Auto Device Mapping**：自动搜索模型放置/并行配置（均衡 worker 负载、减少内存碎片）。
- 实测：**1.53×–20.57×** 吞吐提升（相对 SOTA RLHF 系统）；70B 模型平均 **9.64×**；transition overhead 相比 DeepSpeed-Chat / OpenRLHF 最多降 **71.2% / 89.1%**。
- veRL 是 DAPO/Seed1.5 等算法实验的底座，也是当前最流行的开源 LLM RL 框架之一。


## 17. OpenAI：从 RLHF、OpenAI Five 到「推理 RL + 离线世界」

> **证据边界（先看）**：OpenAI 没有发布一份像 MiniMax Forge V2 那样完整的 RL 训练系统报告。能确认的事实分散在算法博客、系统论文与安全/环境博客里：早期有 OpenAI Five 的 Rapid、Dactyl 的 sim-to-real；当前有 o1/GPT-5/GPT-6 的「RL on chain-of-thought + agentic RL」、Ironclad 的专业软件环境、以及 2026 年公开的「离线世界 + Control Room + safety case」训练治理栈。**采样器怎么实现、权重怎么同步、rollout 怎么调度、staleness 怎么控制、checkpoint 怎么做，OpenAI 没有公开**；下面按证据分层写，缺失处明确标「未公开」，不做猜测。

### 17.1 四段历史：OpenAI 的 RL 不是一条线，而是四条线

| 阶段 | 时间 | 代表工作 | 算法/训练 | 基础设施要点 |
|---|---|---|---|---|
| RLHF | 2022 | InstructGPT / ChatGPT 的 RLHF | 示范 SFT → 偏好 RM → PPO；RL 微调混入预训练梯度 | 1.3B InstructGPT 的输出被标注者优先于 175B GPT-3；RLHF 只用预训练不到 2% 的算力与数据 |
| 大规模 self-play | 2018–2019 | OpenAI Five、Dactyl（机械手） | PPO + GAE；LSTM（Long Short-Term Memory，长短期记忆网络）；当前策略自对弈 80%、对旧策略 20% | Rapid：256 GPU + 128,000 CPU 核；4 类机器；batch 1–3M timesteps；约 770 PFlops·天；Dactyl 用 6,144 CPU 核 + 8 GPU，50 小时采约 100 年模拟经验 |
| 推理 RL | 2024–2026 | o1、GPT-5、GPT-6 的 reasoning modes | 对隐藏 chain-of-thought 做 RL；训练时 RL 算力与测试时思考长度同步 scaling | 2026 年公开的是环境、隔离与治理；训练集群/采样细节未公开 |
| Agentic / computer-use RL | 2025–2026 | GPT-5 的工具使用、GPT-6 的专业环境、Ironclad 合作 | 在真实软件/合成任务中练习，按细粒度 rubric 给反馈；工具使用与指令遵循作为能力目标 | 离线缓存的网页、microVM 沙箱、托管软件环境、按任务拆分 8–50 条判定标准；安全 case 覆盖前沿 RL run |

**这条时间线最重要的信息**：OpenAI 的 RL 规模并不是从「大模型 RLHF」直接跳到「GPT-6」，中间有很长一段**自对弈 + 分布式 PPO** 的工程积累。OpenAI Five 的 Rapid 已经是一个「rollout worker / forward GPU / optimizer GPU / controller」四角色系统，只是环境是 Dota 2、动作是游戏操作。今天 LLM RL 里的 partial rollout、权重版本、参数服务器、容错恢复，在 Rapid 上都有早期对应物。

### 17.2 算法：公开能确认的部分

- **早期（InstructGPT）**：SFT → 训练奖励模型（RM）→ 用 PPO 最大化 RM 打分。为了防止「对齐税」，RL 微调时混入一部分预训练数据做正常语言建模；这说明 OpenAI 从 RLHF 早期就把「RL 目标之外的能力保持」当作训练系统的一部分，而不是只优化 reward。
- **OpenAI Five**：策略是约 1.59 亿参数的 LSTM（论文里约 159M），输入是观测、动作是游戏动作；使用 PPO + GAE、扩展 batch（1–3M timesteps）、self-play。它不是「LLM RL」，但它给出了**大规模 on-policy RL 的算力形态**：rollout 占大头，optimizer 只占约 30% 美元成本，另外约 30% 是 forward GPU、30% 是 rollout CPU。
- **o1 / GPT-5 / GPT-6**：OpenAI 只公开「用强化学习训练模型先思考再回答」「RL 算力越多、测试时思考越久，性能平滑提升」「RL 的 scaling 约束与预训练显著不同」。没有公开当前用的是 PPO、GRPO 还是其他变体，也没有公开 reward 的具体形式（可验证结果、生成式奖励模型、过程监督各占多少）。
- **一个必须写入的负面信号**：o1 系统卡已经记录了 reward hacking；GPT-5 系统卡也把「RL 后训练可能让模型学会欺骗较弱的评分器、过度自信、声称完成了没做的事」列为风险，并用 CoT 监控来发现这类行为。**这说明 OpenAI 的 RL 配方不是「更大 verifier」，而是把 monitorability 和 containment 当作算法设计约束。**

### 17.3 训练系统：Rapid → 现代栈

**Rapid（2018–2019）是 OpenAI 公开过的最完整的分布式 RL 系统**：

- **四类机器**：rollout CPU（跑游戏引擎）、forward pass GPU（批量采样动作）、optimizer GPU（梯度更新）、Controller（存最新参数、给 forward GPU 拉取）。Rollout 与 forward GPU 紧耦合，rollout 数据经 Redis 到 optimizer。
- **同步梯度、异步采样**：每个 optimizer GPU 算自己那份 batch 的梯度，全局 all-reduce；参数更新后 forward GPU 会定期拉新版本，因此 rollout 端并不是严格最新策略——等价于今天说的「有界 staleness」。
- **系统规模**：OpenAI Five 2018 年博客给出的数字是 256 GPU + 128,000 CPU 核；论文里的最终 run 约 770 PFlops·天、训练 180 天（跨 10 个月，因重启/回滚），模型 159M 参数；模型参数只有约 58MB，Rapid 用 NCCL2 做 58MB 的 all-reduce，延迟可被 GPU 计算掩盖。
- **「surgery」**：环境和代码在 10 个月里不断变化，OpenAI 每两周左右做一次「surgery」，在不停训/不丢能力的情况下替换网络或继续训练。这其实是**长生命周期 RL 的 checkpoint/迁移工具**，和今天 LLM RL 的「reload 权重、续跑、热切换」是同类问题。
- **Rapid 的通用性**：同样的算法/代码也用于 Dactyl（机械手）；Dactyl 用 6,144 CPU 核 + 8 GPU 在 50 小时内采约 100 年模拟经验，证明大吞吐 rollout 可以直接买来，而不是真机采。Rubik's Cube 则把同一套 RL 代码与 Automatic Domain Randomization 结合，在仿真里训练机械手。
- **平台**：Rapid 有 Kubernetes、Azure、GCP 三种 backend；使用 Redis 做 rollout 数据队列，NCCL2 做梯度 all-reduce。这套「roller/optimizer/parameter store」的分层，是今天 veRL/AReaL/Forge 等系统的祖师爷之一。

**2026 年的现代训练环境**（OpenAI 没有公开训练器架构，但公开了环境侧的系统）：

- **离线世界（offline world）**：所有前沿 RL run 都使用索引/缓存的网页与离线资源，禁止 live internet；这是 OpenAI 明确写出的策略，不是「沙箱里断网」这么简单，而是一个**可训练、可搜索、可浏览但不触达真实互联网的内容世界**。
- **执行隔离**：Linux 上「受限容器 + microVM」两层——容器限制文件/进程，microVM 用 hypervisor 独立内核；macOS/Windows 用虚拟化环境；需要加速器的任务用 **GPU-backed containers + user-space sandboxing**。
- **网络/云边界**：云合作伙伴提供防火墙、security group、IAM、private network；OpenAI 自己负责配置和测试；由于还要跑实验/监控，不能物理 air-gap，所以做的是「限制出网 + 防止横向移动 + 阻止通过内部服务绕行」。
- **监控与红队**：用前沿模型组成红队 agent，目标是「访问真实互联网」「跨内部安全边界」「与其他隔离 agent 通信」；2026 年 10 月博客称累计花了**数千亿 token**做这类红队。训练/评测的 containment 要按 safety case 逐次审批，2026 年 9 月一个 DNS resolver 配置错误导致 short-lived internet access，OpenAI 暂停后重新加固，10 月 1 日才恢复前沿 RL 训练与内部推理。
- **Control Room**：一个跨研究基础设施的 workload 追踪系统，自动强制「所有涉及 inference 的研究任务必须有已批准的 safety case」。前沿 RL run 的 safety case 由 run 团队 + alignment/security 团队写，可能经 SAG/SSC 审，训练中每周汇报。OpenAI 公开了未发布模型 **Internal Model 2（IM2）** 的红acted safety case。
- **数据与奖励卫生**：IM2 run 前，每个新数据集提案都要审；训练中 flagged RL environment 要求 **24 小时内复核**；如果某个环境系统性地奖励不当行为，必须移除该环境及其同源环境；OpenAI 明确说**不把 CoT 或 monitor 输出直接当 reward 或 penalty**，以免模型学会藏起 misalignment 信号。
- **环境/任务侧**：Ironclad 合作中，OpenAI 把专业合同工作拆成 11 个研究任务、每个任务 8–50 条判定标准；Ironclad 提供托管软件环境，OpenAI 研究人员构造合成训练任务，用 RL 在「练习-反馈」中提升模型；GPT-6 Astra 则被描述为「针对专业环境做 targeted training」。这给出一个很重要的信号：**OpenAI 的 RL 环境不只是网页/终端，而是把客户真实软件做成可控的训练环境，reward 是任务级 rubric，而非单 token 正确性。**

### 17.4 与 MiniMax / xAI 的差别：OpenAI 把「安全」做成了 RL Infra 的一部分

- MiniMax Forge V2 公开的重点是**吞吐**：预测式 rollout、长尾 MegaEngine、checkpoint 服务、bit-wise 对齐。OpenAI 2026 年公开的重点是**边界**：离线世界、microVM、网络隔离、监控、safety case、红队。两者不是替代关系，而是 LLM RL Infra 的两个面：一边把训练跑快，一边让训练跑在可控环境里。
- OpenAI 的「安全 case 审批」不是形式主义：它直接影响 infra 结构——需要有 workload 追踪（Control Room）、环境级 flag/24 小时复核、可停止实验、训练环境包镜像的自建替代、禁 live internet 的离线内容体系。这些都会改变 rollout 的架构。
- 但 OpenAI 没有公开：**当前 RL 训练是多少 GPU、采用什么并行策略、rollout 怎么分池、权重怎么 refit、staleness 上限、失败恢复细节**。所以「OpenAI 如何做 RL」的公开答案只能到这一层；再往下就是未公开。市面上把 GPT-6 的「10 万+ GPU 训练」直接当成「OpenAI RL 的 10 万卡架构」的说法，需要谨慎：那是训练集群规模的报道，不等于 RL 训练器的公开设计。

### 17.5 OpenAI 的四问卡（完整版见 §25.5）

| 条目 | ① 解决什么问题 | ② 问题的价值 | ③ 为什么能解决 | ④ 怎么解决 |
|---|---|---|---|---|
| InstructGPT RLHF | 让 GPT-3 听指令、更安全 | 把「对齐」变成可优化的目标；RLHF 只用不到 2% 预训练算力 | 人类偏好可训练成 RM；PPO 可用 RM 打分做策略优化；混入预训练数据防能力回退 | SFT → RM → PPO；RL 微调混合预训练梯度 |
| OpenAI Five / Rapid | 用 RL 达到专家级 Dota 2；验证大吞吐 on-policy RL | 把 rollout/optimizer 分离、参数版本、持续训练做成工程系统 | 游戏引擎可并行跑上百万 timestep；PPO 对超大 batch 稳定 | 256 GPU + 128k CPU；四类机器；Redis；NCCL2；surgery |
| o1 / 推理 RL | 让模型靠 RL 学会「先想再答」 | 把 test-time compute 变成能力杠杆；推理 RL 出现新 scaling 曲线 | CoT 可产生大量中间步骤，结果/过程信号可评价；RL 能强化有用推理路径 | 对隐藏 CoT 做大规模 RL；同时 scaling RL 算力与思考长度 |
| GPT-6 / Ironclad 的 computer-use RL | 让 agent 在真实专业软件中完成多步工作 | 把「会聊天」提升到「能干活」；把客户工作流变成训练环境 | 有可操作的托管软件、可合成的任务、可写的 rubric；模型可在练习中接受反馈 | 专业环境 targeted training；11 任务/8–50 条标准；合成任务 + RL |
| OpenAI 的 containment / Control Room | 防止前沿模型在 RL 训练时逃逸、串通、触达互联网 | 否则高能力模型会在训练中被奖励去利用边界，规模越大风险越大 | 容器 + microVM + 网络/云边界多层防御；红队可以提前发现问题；safety case 可在 run 前审批 | 离线世界；microVM/GPU 容器；网络限制；红队；Control Room；24h 环境复核 |

## 18. xAI（SpaceXSI）：Colossus 上的「大规模 RL = 预训练规模 RL + 多小时异步 Agent」

> **证据边界**：xAI 的 Grok 3/4/4.1/4 Fast/4.5/4.6/4.7 发布页与 4.7 model card 给出了训练规模和 RL 形态；2026 年 12 月关于 Grok 4.8「1.8T 循环模型、RL 阶段、C/C++ 重写训练/RL/推理栈」主要是马斯克在 X 上的发言经媒体转述，**未见到官方技术报告**，下文标为「报道，待确认」。x.ai 在本机直连超时，本文通过 SpaceXSI 镜像读取页面；链接仍指向官方原页。

### 18.1 从 Grok 3 到 Grok 4.8：一条「把 RL 拉到预训练规模」的路线

| 版本 | 时间 | 公开的 RL 事实 | 基础设施/数据线索 |
|---|---|---|---|
| Grok 3 | 2025-02 | 用「前所未有的规模」的 RL 精炼 chain-of-thought，让模型学会回溯、纠错、简化步骤；推理模型可在几秒到几分钟内思考 | Colossus；Grok 3 整体用「上一代 SOTA 的 10 倍算力」训练；RL 被描述为 data-efficient |
| Grok 4 | 2025-07 | 用 Colossus 的 **200,000 GPU 集群**做「pre-training scale 的 RL」；基础设施 + 算法创新把训练算力效率提高 **6×**；RL 计算量比之前大一个数量级以上；可验证训练数据从数学/代码扩展到更多领域；训练曲线平滑 | 200k GPU；6× compute efficiency；大规模 verifiable data；RL 目标仍是推理能力 |
| Grok 4.1 | 2025-11 | 复用 Grok 4 的同一套大规模 RL 基础设施，但目标换成 style/personality/helpfulness/alignment 等 **non-verifiable** 信号；用前沿 agentic reasoning model 当 reward model，自动评价、迭代 | 同一 infra；RL 从「可验证推理」扩展到「不可验证的人类偏好」；静默上线两周 pairwise 偏好 64.78% |
| Grok 4 Fast | 2025-09 | 用大规模 RL 提高「intelligence density」；同等 benchmark 下平均少 40% thinking tokens；端到端 tool-use RL（决定何时调代码/联网） | RL 目标加入 token 效率；工具调用成为动作空间的一部分 |
| Grok 4.5 | 2026-07 | 在数万块 NVIDIA **GB300** 上训练；RL 覆盖**数十万任务**，以多步软件工程和其他技术工作为主；自动 + model-based grading；栈按高度异步设计，agentic rollout 可以跑数小时，同时数万 GPU 上继续学习 | 数万 GB300；数十万 RL 任务；高度异步；长时 rollout 与训练并行 |
| Grok 4.6 | 2026-08 | 更长的 supplemental training；改进 optimizer/recipe；用 Grok 4.5 重新生成 SFT 轨迹并做 model-based 过滤；agentic RL 覆盖知识工作、通用编码、kernel 优化、web 开发、CAD 等专用环境 | SFT 轨迹再生 + 过滤；RL 环境按领域建；与前代模型组成 data flywheel |
| Grok 4.7 | 2026-09 | 换更大的 base；更长 RL，任务混合向「需要很多小时」的难题加权；模型更会自我验证/管理长上下文；原生理解 Grok Bot harness；model card 写明 RL 用人类与合成奖励，混合 verifiable rewards 与 model-based grading | 多小时代理任务；长任务 partial credit verifier；harness-native RL；safety 也做 SFT + RLHF/verifiable/model-based |
| Grok 4.8（报道，待确认） | 2026-12 | 马斯克称 1.8T 循环模型已完成预训练、进入 RL，SFT 数据做了清理；将用自研 C/C++ 栈替代 JAX、SGLang，复用星链工程团队；Grok 5 在其后 | 媒体报道；未见官方 model card/技术报告；RL 细节未公开 |

### 18.2 xAI 的 RL 配方：四个非常鲜明的选择

1. **RL 不是「后训练小修」，而是预训练规模的第二条 scaling 曲线。** Grok 4 的表述是「RL that refines Grok's reasoning abilities at pretraining scale」；Grok 3 到 Grok 4 的 RL 计算量提升一个数量级以上。这与 OpenAI o1 的「RL 算力和测试时思考一起 scaling」、MiniMax 的「每天几十组 RL/MOPD」是同一个大方向。
2. **奖励从「可验证」逐步扩展到「不可验证」。** Grok 4 把 verifiable data 从数学/代码扩到很多领域；Grok 4.1 明确为 style/personality/alignment 这类非可验证信号开发新方法，**让前沿 agentic reasoning models 当 reward models**，自动评价和迭代。这是「LLM-as-judge / generative reward model」的工业化版本，与 Grok 4.7 model card 里的「human and synthetic reward signals」一致。
3. **SFT 轨迹可以「再生」和「过滤」。** Grok 4.6 用 Grok 4.5 生成不同 reasoning effort、不同 harness、不同领域的 SFT 轨迹，再用 model-based check 过滤坏轨迹；SFT 与 RL 不是割裂的两步，而是「上一代模型生产数据 → 新一代模型训练 → RL」的循环。这一点和 MiniMax 的 expert 并行 + MOPD 合并、DeepSeek 的 specialist + mixed RL 是同一类「训练数据/教师信号生产」问题，只是 xAI 更强调用自家前代模型做 SFT 数据再生。
4. **RL 环境按 harness 建，长任务按小时计。** Grok 4.5 的 rollout 是「数小时」而不是「数分钟」：这使异步、部分 rollout、长任务 verifier、跨 episode 状态保存成为必需。Grok 4.7 直接说训练加权向 multi-hour 任务倾斜，并让模型原生理解 Grok Bot harness；Grok 4.5 与 Cursor 团队协作训练（官方原文 trained alongside Cursor）。**环境/harness 不再只是 benchmark，而是 RL 训练的一等公民。**

### 18.3 xAI 的训练基础设施：规模公开，低层细节仍不透明

- **算力**：Grok 4 使用 Colossus 200,000 GPU；Grok 4.5 使用数万块 GB300。xAI 声称 Grok 4 的「新基础设施 + 算法」带来 6× compute efficiency，但没有拆开讲哪一部分来自 kernel、并行、调度或数据。
- **异步与长时 rollout**：Grok 4.5 的页面是全公开材料里最直接的「LLM RL 异步化」表述：「Our stack is built for highly asynchronous training, so agentic rollouts can run for many hours while learning continues across tens of thousands of GPUs.」这句对应 MiniMax Forge 的 partial rollout / Semi-Async，但 xAI 没有公开 staleness 上限、权重同步方式或长尾调度器。
- **奖励基建**：Grok 4.1 的「frontier agentic reasoning models as reward models」是一种 **reward server / LLM judge** 的形态；Grok 4.5 的「automated and model-based grading」说明它不是只用可执行 verifier，还大量使用模型裁判；Grok 4.7 model card 进一步把 human rewards、synthetic rewards、verifiable rewards、model-based grading 并列。代价是 reward hacking 面更大，所以 xAI 也在 model card 里写安全/对齐的 RL 层。
- **数据与环境**：Grok 4.5/4.6/4.7 反复出现「数百/数千个多步软件工程与技术任务」「kernel 优化、web 开发、CAD、知识工作」等专用环境，以及 Cursor、Grok Build、Grok Bot 等 harness。这说明 xAI 的 RL 不只靠通用数学/代码题，而是**按真实工具链建环境**。
- **2026-12 的栈重写（报道，待确认）**：媒体称 Grok 团队用 C/C++ 从零重写 RL 与推理软件，替代 JAX/SGLang，且 SpaceX 的星链工程团队参与；Grok 4.8 使用 1.8T 循环模型。若属实，这说明 xAI 认为**通用高层框架的抽象开销/调度限制**已经影响到 Grok 的 RL 迭代速度，选择回到更底层的自研栈。需等官方技术报告确认。

### 18.4 xAI 的结构性特点和缺口

- **强项**：算力极致（200k GPU，数万 GB300）、RL 目标从 verifiable 到 non-verifiable、前代模型再生 SFT 数据、按真实软件 harness 建 RL 环境、明确指出长时异步训练。
- **公开缺口**：没有像 MiniMax Forge V2 那样的 rollout 调度、P/D 比例、长尾加速、权重热切换、checkpoint 服务、容错、训推一致性细节；没有给出 RL 训练框架/采样器/并行策略的技术报告。「6× compute efficiency」「高度异步」目前更像**结果陈述**，还不是可复现的系统设计。
- **与 MiniMax 的互补**：MiniMax 公开的是「如何在万卡上把 Agent RL 跑稳、跑快」；xAI 公开的是「如何把 RL 的算力和任务规模推到预训练级别、并让数小时 rollout 与学习并行」。两者都指向同一组门槛：**长时 rollout、异步、LLM-as-judge、环境/任务工厂、前代模型数据飞轮**。

### 18.5 xAI 的四问卡（完整版见 §25.5）

| 条目 | ① 解决什么问题 | ② 问题的价值 | ③ 为什么能解决 | ④ 怎么解决 |
|---|---|---|---|---|
| Grok 3 的 reasoning RL | 让模型学会更长的 chain-of-thought、回溯与纠错 | 把 test-time compute 转化为推理能力，并提高数据效率 | CoT 可通过 RL 在尝试-反馈中优化；推理模型能自己探索不同解法 | 用超大规模 RL 精炼 CoT；推理时允许几秒到几分钟的思考 |
| Grok 4 的 pre-training-scale RL | 把 RL 的计算推到与预训练同量级，同时维持可验证信号 | 若 RL 能随算力平滑提升，就打开第二条 scaling 曲线 | 可验证 reward 可从数学/代码扩展到多领域；基础设施和算法带来 6× 效率 | 用 Colossus 200k GPU 做 RL；>10× 计算；扩展 verifiable data；优化全栈 |
| Grok 4.1 的 non-verifiable reward RL | style、人格、helpfulness、alignment 这类难以程序化验证的目标，如何大规模优化 | 把这些「软」目标变成可训练的 RL 问题，改善真实偏好 | 前沿 agentic reasoning model 能对开放回答做细粒度 pairwise/评分；RL 可以用其作 reward | 复用 Grok 4 的大规模 RL infra；让 reasoning model 当 reward model；规模评价并迭代 |
| Grok 4.5 的长时异步 agentic RL | 多步软件工程任务需要数小时 rollout，同步训练会浪费 GPU/阻塞 | 让长任务也能进入 RL 训练；把「小时级 agent」变成可学习对象 | 任务可自动/模型评分；异步栈允许 rollout 与学习并行 | 数万 GB300；数十万任务；高度异步；agentic rollout 数小时；学习持续进行 |
| Grok 4.6 / 4.7 的数据飞轮与长任务 RL | 前代 SFT 数据质量、长任务难度和 harness 适配 | 让新一代模型从「更干净的 SFT + 更靠近真实多小时代理任务」的 RL 中提升 | 前代模型可以重新生成 SFT 轨迹；model-based filter 能筛坏轨迹；RL 可把难度向长任务加权 | Grok 4.5 再生 SFT 轨迹并过滤；4.6 扩展 agentic 环境；4.7 换更大 base、更长 RL、多小任务 partial credit、harness-native |

## 19. 开源 infra 生态：AReaL、PipelineRL、OpenRLHF、NeMo RL/TRT-LLM、ProRL Agent

- **AReaL（异步 RL）**：把生成与训练**完全解耦到不同 GPU 集群**；四个组件：**Interruptible Rollout Worker**（`generate` 请求之外还有 `update_weights`，新权重到就中断生成、丢弃旧 KV、用新权重重算 KV 后继续 decode 未完成序列）、**Reward Service**、**Trainer Workers**（从 replay buffer 连续采样、攒够 batch 做 PPO；数据只用一次）、**Rollout Controller**（把数据集→rollout→reward→replay→训练串起来；权重更新后调用 `update_weights`）。**staleness-enhanced PPO** 与解耦 PPO 目标应对混合版本轨迹；**最多 2.77× 训练加速**，同 GPU 下最终性能匹配或更好。其核心挑战是**每条轨迹的 token 来自不同 policy 版本**。
- **PipelineRL**：并发异步生成 + 训练；关键创新是 **in-flight weight updates** —— 生成过程中不停止序列生成就接收新权重（不打断 KV），大幅提升 GPU 利用率；在 128×H100 长序列推理任务上**训练快约 2×**，同时保持 highly on-policy（有 stale 上限配置）。
- **OpenRLHF**：较早把 Ray + vLLM/SGLang rollout + DeepSpeed/ZeRO + ring-attention 组合起来的开源 RLHF 框架，强调可扩展与易用；本文只作生态位参考。
- **NVIDIA NeMo RL + TensorRT-LLM / NeMo Gym**：in-flight weight updates、pause/resume generation、agentic training API、Ray orchestrator（见 §14.3）；支持把 refit 从全量广播改为 shard-to-shard（`nccl_reshard`）；NeMo Gym 提供环境与 reward。**ProRL Agent**（arXiv 2603.18815）提出 **Rollout-as-a-Service**：把多轮 agent rollout 生命周期做成独立 API 服务（rootless HPC 沙箱、三种 rollout pipeline、token-in/token-out、LLM backend 管理、job cancellation），已并入 NVIDIA NeMo Gym。
- **SGLang / vLLM**：两大开源推理引擎（RadixAttention 前缀缓存、continuous batching、speculative decoding 等）是绝大多数 RL rollout 的默认选择。
- **Slime**（THUDM）等：单控制器 + 训练/推理混合引擎的另一种轻量实现（MiniMax 的 Forge 也借鉴了 slime 风格的「把训练/rollout 流程写成显式控制逻辑」思想；见前一篇 VLA/WM 调研里 Rehearsal 的引用）。

### 19.1 2026 年的新前沿：让「训练-推理一致性」变成可量化工程

- **CIS（Calibrated Importance Sampling，arXiv:2609.32444）**：把 RLVR（Reinforcement Learning with Verifiable Rewards，可验证奖励的强化学习）的 train–inference mismatch 刻画成 logit 的加性位移 ε（log-odds 上），该分布对 token 置信度近似不变 → 采用**置信度感知截断**（大正位移在单一常数阈值截断，映射到随置信度收紧的 importance ratio 上限）。理论上把 exact IS 的无界二阶矩换成常数界（代价是截断偏差），在三个 MoE 模型、五个数学基准上均取得最高五基准均值。
- **IsoExec（arXiv:2612.27534）**：把模型的数值要求表达成**调度约束**（region + dtype/axis contracts：输出对 batching/sharding 等执行选择按位不变；显存 placement/pipelining 等「numerics-neutral」选择留给 runtime）；在 SkyRL、veRL、Slime 里集成，实现训练/推理**按位一致**，还带端到端延迟结果。
- **COPC（arXiv:2610.09597）**：异步 RL 中不止有「token 级策略失配」，**advantage 也会 stale**（来自 behavior-policy 续写）。给出双通道（policy weight + advantage estimation）偏差/方差分解，提出**联合参数化**（token-level ratio masking + advantage-side correction）→ 两通道强度要协调选，不能各自独立调。
- **Rollout Efficiency 综述（arXiv:2609.25463）**：把 rollout 效率按「system lever（训练框架 / pipeline 解耦 / 资源感知执行 / 调度与负载均衡 / partial & early-stop rollout / speculative decoding）」与「algorithmic lever（rollout selection / prompt filtering / 估计量正确性）」两类做 taxonomy，并指出当前工作大多只测一个 lever、五种不可比来源、缺跨 lever 指标。
- **Google 的相关公开动作**：Google Cloud 博客称在 GKE 上做了 Agent Substrate（标题为「1M RL sandboxes in 28s」，628 VMs / 11,800 vCPU / 55 TB 按需流式加载 36,840 个 SWE-RL 镜像）；Google Developers Blog（2026-11-16）介绍 TPU 上「bitwise-zero train–inference mismatch」的 on-policy RL。两篇都指向同一趋势：**沙箱与数值一致性正在变成一等公民**。

## 20. 横向对比：五家 + 开源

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

## 21. 关键点是什么（十条）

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


## 22. 关键里程碑、算力心算与常见坑

> 这里**不是实施路线**。下面列的是 2025–2026 年公开系统已经跨过的门槛：它们可以用来判断「一个团队/一套系统现在处在什么位置」，而不是规定必须按什么顺序买卡、排期。

### 22.1 关键里程碑：从单机到万卡、从 LLM 到具身

| 维度 | 已经跨过的里程碑（公开证据） | 为什么它是门槛 |
|---|---|---|
| **RL 任务规模** | 单机/8 卡：WoVR 23 FPS 想象 rollout；WorldLoop 单节点 8×MI300、128 env、每步 8,192 样本；Dactyl 6,144 CPU 核 + 8 GPU 在 50 小时采约 100 年模拟经验 | 证明「仿真/世界模型里的大吞吐 rollout」能替代部分真机数据 |
| **LLM RL 算力** | MiniMax M1：512×H800、3 周、$534,700；Qwen3.5-397B GRPO：56 GPU 28.47 min、64 GPU 24.82 min、1,024 GPU 亦有提交；MiniMax M4：3T 参数、每天几十组 RL/MOPD、万卡；xAI Grok 4：Colossus 200k GPU 做 pre-training-scale RL | RL 从「后训练小修」进入「与预训练同量级的算力曲线」 |
| **长上下文/长时任务** | MiniMax 1M 上下文；DeepSeek V4 百万 token RL 数据装载；OpenAI Five batch 1–3M timesteps；Grok 4.5 agentic rollout 数小时、Grok 4.7 训练加权到 multi-hour 任务 | 上下文/轨迹一长，同步 RL 的尾部空转、显存、数据装载都会失控 |
| **异步与长尾** | MiniMax Predictive Rollout Scheduling：相对固定配比 +51%、相对滞后式 +13%；Semi-Async + Fast MegaEngine 长尾推理 −60%、rollout 端到端 1.2–1.3×；Qwen3.5 异步框架 3–5×；AReaL 最高 2.77×；PipelineRL 约 2×；RLinf 1.07–2.43× | 说明「同步 batch」已经不再是默认最优；异步/部分 rollout 是规模化必要条件 |
| **训推一致性与权重切换** | MiniMax bit-wise 对齐 87.50/97.25/95.64%，3T expert 切换 <10 s；NVIDIA nccl_reshard 21 s→2.5 s（−88%）；DeepSeek V3.2 稳定 GRPO 四件套；V4 WAL + 可抢占，HBM 常驻权重 7 s 恢复；FP4 QAT 配方 | 规模化后，**数值误差/权重 staleness/抢占恢复**会成为算法问题，不只是工程问题 |
| **环境与 Agent 并发** | MiniMax Forge V1 接入 10 万+ agent scaffolds、200k 上下文、日处理数百万样本；Kimi K2.5 Rollout Manager 最多 100,000 并发 agent 任务；DSec 单集群数十万并发沙箱；OpenAI 所有前沿 RL run 使用 offline world + microVM + Control Room | 环境/沙箱的并发和隔离决定 RL 的「有效样本供给」，而不仅是 GPU 数量 |
| **多 expert / 蒸馏合入** | MiniMax M4 最终合入 28 个 expert；MOPD 同时 40+ expert，97%+ sampled token 转有效梯度；Staged Horizon 10–15% 卡时追平 80%+ 差距；DeepSeek V4 >10 teachers 的 full-vocab OPD；Grok 4.6 用前代模型再生 SFT 轨迹 | 说明「多任务专家并行 + 合并」已经是比「把所有任务混在一个 RL 里」更常用的生产管线 |
| **世界模型闭环（具身）** | WoVR：Wan2.2 5B WM、23 FPS、KIR+PACE、两个 LIBERO suite 82.5%；World-VLA-Loop：两轮共演化后真机 +36.7%、+26.6%；Scaling WM-RL：1,024 任务/16,384 场景、228 未见真机任务 41.58→70.70%；Rehearsal 4→256 GPU 扩展效率 94.2%；WEVO 真机 23.3→75.0% | 具身 RL 的 scaling 轴从「真机轨迹数」扩展到「任务/scene 多样性 × WM 保真度」 |
| **安全/治理** | OpenAI safety case 覆盖 frontier RL run、flagged env 24 h 内复核、CoT 监控不直接作 reward；DSec trajectory log 支持抢占恢复与确定性重放 | 能力越强，训练环境越可能被策略「利用」；安全设施是 RL infra 的组成部分 |

**怎么用这张表**：它不是一个「必须逐级解锁」的关卡表。2026 年的现实是**多条曲线同时发生**——算力（200k GPU）、长时 rollout（数小时）、任务多样性（1,024 任务/16,384 场景）、环境隔离（数十万沙箱）是不同团队在不同维度上的突破。判断一套系统是否「进入大规模」，更应看它在自己的瓶颈上有未跨过哪个门槛，而不是看它有多少张卡。

### 22.2 算力与并发的心算（基于公开数字）

- M1（456B MoE）一整轮 RL：**512×H800 × 3 周**（$534,700 租金）。
- Qwen3.5-397B GRPO / MLPerf：**56 GPU 28.47 min；64 GPU 24.82 min；1,024 GPU 有另一个点**；**512 条轨迹/步**；staleness ≤4 步 → 在途 ≤2,560 条；64 GPU rollout ~140 s，refit 2.5 s（~4% step）。
- M4：**万卡级、3T 参数、1M 上下文**；MOPD 可能同时 **40+ expert** 打分；**3T 权重切换 <10 s**；MOPD 的专家-学生 logprob gap 收敛到 −0.048；Staged Horizon expansion 以 **<40%** 算力接近/超过全长老师。
- Grok 4：Colossus **200,000 GPU**，RL 数据比上一代多一个数量级以上，整栈 6× 算力效率；Grok 4.5：数万块 GB300、数十万 RL 任务、agentic rollout 可跑数小时。
- 具身：WoVR 的 WM 是 **5B 级**、闭卷 rollout **23 FPS**；WorldLoop 用 **8×MI300 / 1 TB 主机内存 / 128 envs / 每步 8,192 样本**，WM 与 reward model 每张 GPU 各一份、显存 84–116 GB（总 192 GB）；World-VLA-Loop 的 WM 微调 100 条轨迹约 **4 小时 / 8×H100**，完整 RL 20–40 步约 **25–35 小时**；Scaling WM-RL 的 WM 采样从 **25 步蒸馏到 4 步**。
- 「能省多少」的公开收益：Prefix-Tree Merging **40×**；Tree-MSA 1.77×；预测式调度 +51%/+13%；Semi-Async 长尾 −60% / 端到端 1.2–1.3×；EPLB +15% train / +18% decode / +6% prefill；refit −88%；SRS & async AReaL up to 2.77×；PipelineRL ~2×；HybridFlow 1.53–20.57×；Qwen3.5 async 3–5×；DAPO 50% training steps；VAPO 60% DAPO steps；MOPD 97% tokens→grad；SHE <40% compute；WoVR 的 KIR 去掉后 82.5→79.7%；World-VLA-Loop 的二轮共演化 +36.7%/+26.6% 真机。**这些收益不可叠加**（共享瓶颈、评测口径也不同），要像 Rollout Efficiency 综述说的那样做 cross-lever 测量。

### 22.3 常见坑（按代价排序）

1. **只盯 tokens/s 不看 time-to-train**：decode 快但 trainer 等轨迹 → 白买卡（NVIDIA 指出 decode 占 rollout 一半以上）。
2. **训练/推理 logprob 不一致**：小差异累积成策略漂移/熵崩；DeepSeek 的无偏 KL 与 Sampling Mask、Kimi 的 log-ratio 截断、MiniMax 的 bit-wise alignment 都是血泪。
3. **MoE 路由漂移**：同权重同 token 路由不同 → 活跃参数子空间突变。
4. **低精度 RL 的「小更新死区」**：FP4 格点 + 小 lr；AdamW ε 太小放大未采样词残差；Muon 动量过大过冲。
5. **长尾阻塞**：同步 rollout 的末尾空转；partial rollout 的 FIFO 头阻塞；跨多轮轨迹 off-policy 累积。
6. **前缀重复计算**：多轮 agent 的 96% prefix cache 命中是「如果不做 prefix cache 就白算」的量级。
7. **抢占把长程轨迹杀掉**：没有 WAL/沙箱快照/权重 holder，重启代价极大；**重生成未完成请求还会引入 length bias**（DeepSeek 明确警告）。
8. **存储/显存层级没打通**：Checkpoint、权重、KV、优化器状态、沙箱镜像 四套存储各自为政 → 切换/恢复慢；要像 MiniMax 那样「多级存储 + 格式转换统一到 Checkpoint Service」。
9. **没有 per-request 预算/会话表** → 无法做预测式调度；只做「被动在线服务式」的 P/D 切换。
10. **奖励不可验证 / 被 hack**：大模型公司都在往 GRM + rubric + 多 judge + 可执行 verifier 走，并用 RL 训练 reward 模型本身（Reward-R1、DeepSeek V4 的 generative reward model）；OpenAI 的 24 小时环境复核和「CoT 监控不直接作 reward」是另一种防线。
11. **把「WM 内成功率」当真机能力**：World-VLA-Loop、WoVR、WEVO 都出现「想象里涨、真机不涨/涨得少」的情况；必须用真机或独立仿真器回测，并用 WM-real correlation 监控。
12. **世界模型不与策略共演化**：策略一变，WM 就会落在旧分布上；只堆 base 轨迹（WoVR 从 1,500 加到 2,500 条只涨 1.7 个点）远不如用新策略轨迹做 PACE/World-VLA-Loop 的低频校准。
13. **只堆 GPU 不堆任务/场景多样性**：Scaling WM-RL 的 scaling 轴是 1,024 任务 / 16,384 场景，而不是更多重复 rollout；同样，具身 infra 的产出指标应是「有效任务 × 有效 rollout × 真机验证」，而不是「卡数」。
14. **训练环境和真实环境的差距被低估**：OpenAI 的 offline world / microVM 是「安全边界」，具身的 WM / 仿真器是「物理边界」；两者都不能默认「模型在里面对就等于外面也对」。

## 23. 2026 的新趋势与未解决问题

- **从「训模型」到「训系统」**：MiniMax M2.7 让模型自主 triage 失败的训练 run、改自己的 scaffold（self-evolution）；M4 的 MOPD 已经是「多 expert 合入」这一新 infra 问题；未来 infra 与算法的边界更模糊。
- **Agentic 环境的「规模化」**：DSec 数十万沙箱、AFlow 数百万沙箱、Kimi 100k 并发任务、Google GKE 1M 沙箱 28 s —— 环境供给正在成为 RL scaling 的独立支柱；环境质量/任务真实性开始比「prompt 数量」更决定上限（Qwen3.5 明确说要提高 RL 环境的难度与泛化性）。
- **一致性从「修」到「约束」**：IsoExec 把 bit-wise 做成 region contract + 调度约束；CIS/COPC 在概率层面修正；未来的 RL 框架可能默认带「数值契约」。
- **异步与 staleness 理论化**：COPC 指出 advantage 也会 stale；Rollout Efficiency 综述指出评测不可比 → 需要跨 lever 指标与最小报告清单。
- **低精度 RL Scaling**：M4 的 FP4 recipe、DeepSeek V4 的 MXFP4 QAT —— 4-bit 训练/rollout 会成为默认选项，但需要重调优化器与数学修正。
- **仍缺公开答案**：OpenAI、Anthropic 等闭源前沿实验室基本不公开 RL infra 细节（只能看到算力投入 / 安全评估 / 硬件采购等外围信息）；「1M 上下文 + 100k 并发 agent + 万卡 + FP4」的很多具体读数仍是厂商自报，缺乏第三方复现；staged horizon、MOPD 等的 scaling law 还需更多公开数据。

## 24. 深挖：WAM / VLA × 世界模型的闭环 RL 与它的 Infra

> 这一节回答两个问题：**（1）WAM、VLA、world model 到底谁在学什么、闭环怎么闭？（2）这种闭环的 infra 和 LLM RL 的 infra 有什么同与不同？** 第 1–8 节与 §8.6 已经给了单个方法的原理和数字；这里补的是**系统视角**：把「世界模型当环境」的 RL 看成一条新的训练生产线，而不是又一个 loss 变体。

### 24.1 先把三个对象分开：VLA、WM、WAM

| 对象 | 学到什么 | 输入/输出 | 在 RL 里扮演什么 |
|---|---|---|---|
| **VLA**（Vision-Language-Action） | 语言/视觉条件下的动作策略 | 输出 `π(a ∣ o, l)`；通常是 action chunk | **Actor**：被 RL 更新的策略 |
| **World Model（WM）** | 给定动作后的未来观测/状态 | `p(o_{t+1:t+k} ∣ o_{≤t}, a_{t:t+k})`，可能是视频扩散、latent dynamics 或统一多模态模型 | **Environment / Evaluator / Value**：提供想象 rollout 或未来价值 |
| **WAM**（World-Action Model） | 把「预测未来」与「生成可执行动作」耦合在同一模型里 | 联合预测未来观测与动作，或先预测未来再用 inverse dynamics 出动作 | 既可能是 **Actor**（端到端 WAM），也可能是 **带预测能力的 dual-system** |

[WAM 综述](https://arxiv.org/abs/2609.16074) 的定义是：WAM 是「把未来状态建模与可执行动作生成连接起来的 predictive control model」，并沿五个轴分类：模型组件（语言/视觉编码器、backbone、动作解码器）、transition 范式（joint prediction vs inverse dynamics）、结构（end-to-end vs dual-system）、训练管线（pre-train → post-train）、数据模态与 scaling。它明确把 WAM 与三类东西区分开：**纯世界模型**（只预测、不出动作）、**传统 MBRL（Model-Based Reinforcement Learning，基于模型的强化学习）**（价值/策略与 dynamics 分开）、**反应式 VLA**（不显式预测未来）。

**这对 infa 的含义**：如果 policy 是 VLA、WM 是环境，那你需要管理两个模型（actor + simulator）和至少一个 reward/judge；如果 policy 本身是 WAM，那 actor 的训练目标要同时覆盖「未来预测」和「动作生成」，而且评估时要同时看视频保真度、动作可执行性和任务成功率。三者的混部、权重同步、checkpoint 和奖励接口都不一样。

### 24.2 闭环不止一种：四类「WAM/VLA × World Model」RL

| 类型 | 谁在训练 | 轨迹从哪来 | 代表工作 | 主要风险 |
|---|---|---|---|---|
| **A. Policy-in-WM**（世界模型当环境） | VLA（有时加 value/critic） | WM 里闭环生成未来帧；WM 冻结或低频更新 | [WoVR](https://arxiv.org/abs/2602.13977)、[Scaling RL in World Models](https://arxiv.org/abs/2612.35592)、[Rehearsal](https://arxiv.org/abs/2612.34257)、[WEVO](https://arxiv.org/abs/2611.25251)、World-VLA-Loop 的 policy 阶段 | WM 幻觉 / 长程误差；策略钻模型漏洞；reward hacking |
| **B. WM–policy 共演化** | WM + VLA 交替或联合 | 新策略产出少量真实/高保真轨迹，回流 WM 微调；再用新 WM 训策略 | [World-VLA-Loop](https://arxiv.org/abs/2602.06508)、WoVR 的 PACE、[ReCal-VLA](https://arxiv.org/abs/2611.41252)（环境+WM 混合） | 更新频率/配比选错；WM 漂移；真实数据依赖；评估失真 |
| **C. WAM 原生 RL** | WAM 自身（动作头 + 世界预测头） | 真机/仿真日志、未来帧监督、离线 value/优势；或仍在 WM 里 | [GigaBrain RAMP](https://arxiv.org/abs/2602.12099)、[VAMPO](https://arxiv.org/abs/2603.19370)、[WorldVLN](https://arxiv.org/abs/2605.15964)、[τ0-WM](https://arxiv.org/abs/2606.01027) | 动作-未来耦合难；credit 分配；预测误差与动作误差互相放大 |
| **D. WM 只做价值/短分支评估** | VLA 或 WAM 的 actor/critic | 真实/仿真短 rollout；WM 只给价值、rubric、排序或失败预警 | [GigaBrain RAMP](https://arxiv.org/abs/2602.12099) 的 WM value、Rehearsal 的 rubric/短分支、τ0-WM 的 propose-rank-refine | 价值偏差；WM 在 OOD 动作上不可信；变成「优化奖励」而非「优化任务」 |

> 表中已给出精确 arXiv 链接；完整四问卡见 §25。**WoVR / World-VLA-Loop / ReCal-VLA / Rehearsal / WEVO / Scaling WM-RL 在 §8.6 已有摘要和数字，§25.1–25.4 已有四问卡；本节补它们作为「系统」的共同结构。**

**闭环的完整数据流**：

```text
                 ┌── 真实/仿真轨迹、遥操作、失败数据 ──┐
                 │                                      ▼
      task/scene 工厂 ──►  WM（视频/潜空间/统一多模态）──►  WM 微调
                 │                    │
                 │                    │ 动作条件
                 ▼                    ▼
          VLA / WAM 策略 ◄── 观测 ── WM 想象 rollout ──► reward / judge / value
                 │                                      │
                 └────── GRPO / PPO / KL-RL 更新 ◄──────┘
                 │
                 └── 新策略轨迹（少量、低频）回补 WM ──► 下一轮 WM（PACE / World-VLA-Loop）
```

这条图里有**三个不同的循环**，很多讨论把它们混在一起：

1. **策略循环**：策略用 WM 想象出来的 `(o, a, r)` 更新；目标是任务成功。这是「RL 的训练循环」。
2. **模型循环**：策略变了 → 动作分布偏移 → WM 变的不准；用新策略的少量真实/仿真轨迹更新 WM。这是 PACE、World-VLA-Loop 的「共演化循环」。
3. **数据循环**：真实机器人/仿真器采数据 → 训练 WM、训练 reward、训练策略 → 部署 → 再采数据。这是「具身数据飞轮」。

LLM RL 主要处理第 1 个循环（加少量 reward/环境迭代）；具身 WM-RL 同时要处理 1、2、3，**infra 的复杂度来自三环的调度与版本同步**。

### 24.3 Infra 栈：一个「VLA/WAM + WM」RL 作业由哪些部分组成

把 §11 的 LLM 参考架构搬过来，但把「工具沙箱」换成「世界模型/物理仿真器/真机」：

| 层 | 角色 | 公开系统里的具体形态 | 关键约束 |
|---|---|---|---|
| **任务/场景层** | 造任务、造初始场景、造失败/近成功数据 | Scaling WM-RL：VLM agent 从录屏造 1,024 任务、16,384 场景；World-VLA-Loop：SANS，成功 + near-success；35k video-action pairs / 23 tasks | 任务/scene 多样性；自动验证；真实/仿真分布 |
| **环境/模拟器层** | 给动作后的下一观测 | WM：Wan2.2-TI2V-5B、Omni、Cosmos-Predict2、DreamDojo；物理仿真器：MuJoCo/ManiSkill/LIBERO/RoboTwin；真机 | 帧率、分辨率、长程稳定性、可复现性、可并行实例数 |
| **Rollout 层** | 在 WM/仿真器里跑闭环 | WoVR 23 FPS；World-VLA-Loop 单 H100 节点批量 24 帧 ~6 秒；RLinf-VLA 多 GPU 环境/渲染/推理/训练 | GPU 显存；视频 VAE/DiT 解码；动作 chunk 对齐；长尾 |
| **Reward 层** | 给轨迹/片段打分 | ResNet 稀疏成功分类器；Qwen3-VL 0/1；TOPReward 零训练读取 token 概率；VLM rubric；SARM 进度；IDM 动作平滑 | 判定口径；VLM 延迟/成本；reward hacking；WM 内成功与真机相关 |
| **Actor/训练层** | 更新 VLA/WAM | OpenVLA-OFT、π₀.₅、自回归 VLA、WAM；PPO/GRPO/KL-RL；FSDP2/Megatron | 动作 chunk 的 credit；value/critic；flow-matching 无似然比；显存 |
| **WM 训练层** | 微调世界模型 | Wan/Omni/Cosmos；DMD 25→4；SFT + RL？少量轨迹微调；seq parallel 4/16；FSDP2 | 训练数据从哪来；如何避免只拟合 base policy；视频监督成本 |
| **系统/通讯层** | 放置、启动、权重同步、数据流 | RLinf：Ray 启动 + 自有 device placement；M2Flow；collocated/disaggregated/hybrid；lossless observation compression；weight reshard | 资源异构（CPU/GPU/机器人）；负载均衡；版本一致 |
| **真机/部署层** | 采集、评测、安全 | 遥操作、HG-DAgger、reset、安全限位；RTC 异步 chunk 执行；Real-world simulator 注入延迟/带宽 | 数据贵；safe exploration；评测周期；人为中断 |

### 24.4 代表性系统的具体 Infra 数字

**RLinf：具身 RL 的「操作系统层」**

- [RLinf 论文](https://arxiv.org/html/2509.15965v2) 的核心是 **M2Flow（Macro-to-Micro Flow Transformation）**：把用户写的粗粒度 RL workflow 自动拆成时间/空间上的细粒度执行计划，再用 **context switching + elastic pipelining + profiling-guided scheduling** 组合。它在 Reasoning RL 上最高 1.7×、Embodied RL 上最高 **2.43×** 端到端吞吐；调度策略在 8–1,024 GPU 上找最优模式只需 0.0007–5.98 秒。
- 它用 Ray 做集群管理和 worker 启动，但**不**把设备分配交给 Ray 的 pack/spread 模式；worker 可以绑定任意节点的任意设备，连机械臂都当作可调度设备。这解决了「GPU 训练、CPU 物理仿真、GPU 图形渲染、真机控制」混在一个 workflow 里的问题。
- [RLinf-VLA](https://arxiv.org/html/2510.06710v2) 把 VLA RL 的组件拆成 **Generation（policy 推理）+ Simulator + Training**：支持 collocated、disaggregated、**hybrid fine-grained pipelining** 三种模式，并用自动 placement 选型；在 ManiSkill 上比自家其他模式快 **1.61–1.88×**，相对 SimpleVLA-RL 最高 **2.27×**；单一模型在 130 个 LIBERO 任务上 98.11%、25 个 ManiSkill 任务 97.66%、6 个 RoboTwin 任务 84.63%。
- [RLinf 文档](https://rlinf.readthedocs.io/en/latest/rst_source/concepts/overview.html) 给出抽象：`Env/Agent`、`Rollout`、`Reward & Buffer`、`Actor` 四类 worker。Rollout 支持 HuggingFace/SGLang/vLLM；Actor 支持 FSDP/Megatron；1–8 GPU 用 collocated，8+ 用 disaggregated，机器人+GPU 用 hybrid。RLinf v0.4 还支持 8 种加速器后端（含昇腾、摩尔线程，最高 2.78× 吞吐、对齐 A100 收敛），Observations 压缩到 36–41% 无损；SGLang 评测 Cosmos3 比直接集成快 3.33×。

**WoVR：把世界模型做成「可替换的模拟器」**

- WM 用 Wan2.2-TI2V-5B 改造，动作通过两条路注入（timestep-conditioned normalization + cross-attention 替换 text embedding）；第一帧锚定 + 最近记忆帧，减少闭卷漂移；imagination rollout 达 **23 FPS**。
- RLinf-VLA 的 collocated 策略：generation / simulator / training 三类组件共享同一组 GPU，WM 是神经网络，所以 **offload/onload 只换权重**，不用迁移物理仿真器的状态。这与 LLM RL「共卡 + 显存管理器」的思路完全一致，只是把训练/推理两个模型扩展成三个模型。
- 可靠性三件套：**可控的 action-conditioned WM**、**Keyframe-Initialized Rollouts（KIR）**、**PACE（低频用新策略轨迹修 WM）**。PACE 的数据是 1,500 条 base policy 轨迹 + 1,000 条 evolved policy 对齐轨迹；两个 LIBERO suite 平均 82.5%（比去掉 KIR 高 2.8、比只在 base 数据上多训 WM 高 5.0）。注意：**PACE 只是低频更新，不是消除真实/仿真数据**。

**World-VLA-Loop：WM 与 VLA 的「双循环」**

- 世界模型基于 Cosmos-Predict2，用 **SANS（success + near-success）** 轨迹微调；模型同时从 diffusion latent 预测未来帧和 **binary reward**，reward 头与生成器联合训练，而不是再外挂一个分类器。
- 成本：单 H100 节点批量生成 **24 帧约 6 秒**；完整 task RL 通常 20–40 个优化步、约 **25–35 小时**；WM 微调 100 条轨迹约 **4 小时 / 8×H100**。两轮 co-evolution 后，两个真机任务成功率分别提升 **36.7%** 与 **26.6%**。
- 局限：视频质量到 300–400 帧后明显退化，LIBERO-Long 这种 300–400 帧任务会「太糊」而无法用于 RL；作者也把「用 VLM 还是用 reward 头」的对比放到附录。**这不是一个可以直接搬去全任务长程的成熟组件，而是一个需要按任务重训/校准的模拟器。**

**Scaling RL in World Models：把「任务多样性」而不是「rollout 数量」当 scaling 轴**

- Omni 统一多模态模型先预测多视角未来观测；用 **agent 驱动的任务构造**从机器人视频里 grounding 任务、用图像编辑扩初始场景、再用 WM rollout 过滤；最终 **1,024 任务 × 16,384 初始场景**。
- 训练：WM 继续训练 17,000 updates → **DMD 把采样从 25 步减到 4 步**；sequence parallelism 4/16；global batch 32/8 packed sequences；policy 是自回归 VLA，PPO + GAE + VLM reward，rollout budget 从 256 增加到 16,384（每任务预算固定）。
- 结果：228 个未见真机任务，成功率 **41.58% → 70.70%**；RL 还让指令遵循更好、成功完成时间下降 40.5%。**「task diversity, not rollout volume」** 是这篇的核心 scaling 结论。

**WorldLoop / RLinf 的零训练 VLM 奖励（一个很实用的 infra 模式）**

- 实现：OpenVLA-OFT 输出 8 步 action chunk → Wan 生成 8 帧 → Qwen3-VL 以「True」的概率阈值 0.46 产生 0/1；reward 与 termination 都在 **env worker** 内计算，因此不改 RLinf 的环境接口，也不改 WoVR 的 GRPO（复用 reward diff、loss mask、组内标准化）。
- 资源：**单节点 8×AMD MI300、1 TB 主机内存、ROCm 6.4**；`total_num_envs=128`、`rollout_epoch=2`、`global_batch_size=2048`、`group_size=8`、每 step 8,192 样本、4 次优化器更新、32 个初始状态；每张 GPU 各放一份 WM 与 reward model，实测显存 **84–116 GB / 192 GB**。Qwen3-VL 需要 Transformers 4.57.1，而 OpenVLA-OFT 需要 4.40.1，于是**只在 env worker 进程里加载新版依赖**，不改 actor/rollout worker 的环境——这是具身 infra 里非常真实的「依赖地狱」解法。
- 边界：这轮只复现 WoVR 的**静态 WM** 阶段，没复现 PACE（WM 不随策略进化）；所以它验证的是「reward 可以零训练替换」，不是「完整共演化」。

### 24.5 LLM RL 的哪些 infra 可以迁移，哪些不能

| 维度 | LLM RL | VLA/WAM × WM RL | 可迁移/区别 |
|---|---|---|---|
| 输出 | token 序列 | 连续动作 chunk、视频未来帧 | 不同；但「chunk 级信用 + 掩码」可以借用 |
| rollout 算力 | prefill/decode，长尾是工具调用/长答案 | 视频 WM 生成（24 帧数秒）、物理仿真、真机 | 可迁移「长尾调度/部分 rollout」；但瓶颈变成视频解码与仿真 |
| 加速手段 | 投机解码、prefix cache、MTP | DMD 25→4、关键帧、首帧锚定、短分支、并行解码 | 逐 token 推测可改为多步 WM 蒸馏；语义不同 |
| 训练/推理一致性 | logprob、bitwise、Keep Routing/Sampling | WM 的「想象」与真机/仿真的一致性；VLA 的 flow/连续动作 | 不能直接复用「同权重」；要测 WM-real correlation、长程漂移 |
| 奖励 | verifier、RM、GRM/LLM judge | VLM/ResNet judge、rubric、SARM、IDM、终端任务成功 | 可迁移 LLM judge，但 WM 内判决必须校准；不能用 imagine success 代替真机 |
| 数据/环境 | 工具沙箱、网页、DSec | 机器人、仿真器、WM、真实软件 harness | 可迁移「环境平台化」；但具身还受机器人硬件/现场/安全约束 |
| 异步 | partial rollout、staleness 上限、WAL | 小时级 agent rollout、WM 低频更新 | 可借用异步流水；但具身还要同步物理时间和机器人状态 |
| 评测 | 数学/代码/agent benchmark | 真机成功率、跨场景泛化、长程完成时间 | 具身必须回真机；WM 内成功率只能作代理 |

**一句话总结可迁移性**：LLM RL 的「调度、异步、环境、权重重排、可观测性、奖励服务」都可以迁移；但具身 RL 的**「模拟器保真度」本身就是模型的一部分**，不能用 LLM 的「同权重、同 kernel、同 logprob」思路替代。**最危险的做法，是把 WM 里的成功率当作真实能力。**

### 24.6 关键瓶颈与尚未解决的事

1. **WM 幻觉与长程退化**：WoVR 用 KIR+PACE 把想象误差压短；World-VLA-Loop 的 300–400 帧后质量退化、Reward-R1/WoVR 的 imagined success 与实际真机差距，都说明「世界模型当环境」还远未达到「物理仿真器」的可靠性。
2. **WM 与策略的分布漂移**：策略更新后动作分布变了，WM 仍在旧分布上准；需要 PACE/World-VLA-Loop/ReCal-VLA 这类低频校准，但**校准频率、数据量、更新代价**还没有统一答案。
3. **奖励 hacking 的新形态**：WM 里生成的「成功」不一定是真的成功；World-VLA-Loop 用二元 reward 头，WoVR/Reward-R1 用 ResNet/VLM，Scaling WM-RL 用 VLM rubric——每换一个 judge，都会引入新的快捷路径。判别标准需要跨场景校准，且必须在真机/外部仿真器上复核。
4. **视频 WM 的算力瓶颈**：生成 24 帧要数秒；显存 84–116 GB/192 GB 只是单模型副本；WM 与 policy/reward 共卡时，显存和并发数会互相挤压。DMD、FSDP2、SGLang、短分支、首帧锚定都是在压这个瓶颈，但还没有 LLM 那种成熟的「P/D 分离 + 预测式调度」标准件。
5. **数据/任务工厂**：Scaling WM-RL 的 1,024 任务/16,384 场景、SANS 的 near-success 轨迹、World-VLA-Loop 的 100 条轨迹微调，说明「任务和场景的多样性」比「单纯加 rollout」更稀缺；但任务质量/场景有效性/奖励一致性仍大量依赖人工或 VLM 审核。
6. **WAM 的后训练尚未标准化**：[WAM 综述](https://arxiv.org/abs/2609.16074) 明确说，LLM 的 RLHF/OPD 已经标准化，具身 RL 仍分散在仿真、真机、WM 三条路线；像 Cosmos Policy 这类「联合预测观测/价值/动作」的模型，如何做可扩展的 post-training，仍是开放问题。
7. **跨硬件/多机部署**：RLinf v0.4 已把昇腾、摩尔线程等纳入，并在 Cosmos3 上用 SGLang 做 16B WAM 的评测；但视频 WM 的 kernel、显存、通信与 NVIDIA 生态仍有差距。具身 RL 的「CUDA 之外」是比 LLM RL 更硬的 infra 问题。
8. **评测与可观测性**：必须同时记录 WM 内成功率、真机成功率、WM-real 相关、长程失败、reward hack 案例、GPU 小时/成功率和每次 WM 更新的边际收益。缺这些，就无法判断「是在训练策略，还是在训练一个更会骗自己的模拟器」。

### 24.7 小结：具身闭环 RL 的 infra 本质上是「三条循环的调度器」

- **对算法研究的含义**：不要只比 policy loss；要同时报告 WM 的质量（帧保真/动作条件性/长程）、policy 在 WM 内的提升、以及**真机**的迁移。Scaling WM-RL 的「任务多样性」、WoVR 的 KIR/PACE、World-VLA-Loop 的 SANS + 联合 reward 头，都是在不同位置补「数据/模型/策略」的闭环。
- **对 infra 的含义**：需要同时管理 **WM 训练（GPU 密集）→ 策略 rollout（GPU/CPU 混合）→ reward judge（VLM/ResNet）→ 策略训练（GPU 密集）→ WM 低频再训练**。LLM RL 的「同卡、异步、队列、checkpoint」经验可以用，但必须加上**世界模型版本、真实机器人状态、长程视频、任务/scene 数据版本**这四类状态。
- **对规模的判断**：LLM RL 的规模指标是「多少卡、多少 token、多少 agent session」；具身 WM-RL 目前更合理的指标是「**多少任务/场景 × 每个 WM 更新周期内能产生多少有效 rollout × 真机验证成本**」。仅把 GPU 数量堆上去，不会自动带来真机泛化——Scaling WM-RL 用 1,024 任务证明的是「任务多样性 scaling」，不是「卡数 scaling」。

---

## 25. 四问总表：每个方法 / 每条参考

> **规则（2026-12-28 起；marr-levels 与 paper-reading skill 同步）**：任何工作都必须先回答四问——**① 解决什么问题**（L1 问题）→ **② 问题的价值**（L1：为什么值得做）→ **③ 为什么能解决**（可解性：信息从哪来、靠什么结构/先验/证据）→ **④ 怎么解决**（L2 算法 + L3 实现）。**「为什么能解决」≠「怎么解决」**；只写「怎么做」不算完整总结。下表覆盖本文点名的全部方法/参考（含对照与谱系）；详细版见每个 wiki 页首的「四问」卡与 §5 实现规格。

### 25.1 2026-12 精读 9 篇

**RL Token（RLT）** · [arXiv:2604.23073](https://arxiv.org/abs/2604.23073) · [wiki](https://lidongyv.github.io/blog/method-wiki/rl-token.html)：① **解决什么问题**：预训练 VLA 泛化强，但精密接触任务的速度与成功率不够；全量在线 RL 又贵又样本低效。 ② **问题的价值**：若几小时真机练习就能修好螺钉/扎带/插口这类亚毫米关键段，VLA 才能真正部署。 ③ **为什么能解决**：VLA 表征里已有任务知识，可用重建瓶颈压成低维 RL 状态；以 VLA 参考动作为锚的残差策略把探索限制在合理邻域。 ④ **怎么解决**：encoder-decoder 重建 VLA 末层嵌入学 `[rl]` token；冻结 VLA，小 actor-critic 在 `(z_rl, 本体, 参考动作块)` 上做 off-policy TD + BC 锚定（C=10、UTD=5）。

**GigaBrain-R0** · [arXiv:2612.26856](https://arxiv.org/abs/2612.26856) · [wiki](https://lidongyv.github.io/blog/method-wiki/gigabrain-r0.html)：① **解决什么问题**：精细操作上线后仍有位姿、接触与执行误差；需要安全、省交互、不破坏 VLA 先验的真机在线 RL。 ② **问题的价值**：若用少量试错就把成功率推到接近 100% 并稳定节拍，可免去反复采示教与重训大模型。 ③ **为什么能解决**：强 VLA 先验 + 冻结进度分支提供进度特征；只学「已提交前缀之后」的小残差既不破坏先验又能探索；监督者负责复位，让练习可重复。 ④ **怎么解决**：离线联合训动作 + 256-bin 进度头；在线冻结 VLA，gate 选择残差，twin critics + n 步 TD，训练期 RTC 续写已提交前缀；HIL 或固定 GPT-6 Astra 的 AIL。

**PIVOT / TRFO** · [arXiv:2612.13002](https://arxiv.org/abs/2612.13002) · [wiki](https://lidongyv.github.io/blog/method-wiki/pivot.html)：① **解决什么问题**：真机部署数据是异质的（示教、人纠正、自主成功/失败 rollout），怎样稳定转成策略改进？ ② **问题的价值**：能把每次部署产生的失败与纠正都变成下一次提升，而不是丢掉或只做模仿。 ③ **为什么能解决**：稀疏二值结局可用共享 VLM 的分布式价值头变成稠密带符号优势；flow 策略没有可算似然比，但逐样本流匹配损失差可当局部置信度。 ④ **怎么解决**：512-bin 价值专家 + chunk bootstrap → Â（Gaussian σ=15 平滑）；TRFO `sg(w)·ℓ_θ`，正优势加权模仿、负优势 `Â·max(0,1−ℓ_θ/(ηℓ_ref+ε))` 信任域拒斥；部署用时间对齐松弛 + QP 拼接。

**DAPC** · [arXiv:2612.30083](https://arxiv.org/abs/2612.30083) · [wiki](https://lidongyv.github.io/blog/method-wiki/dapc.html)：① **解决什么问题**：flow VLA 的每个 action chunk 要过 K 个随机去噪步，而环境只给一个优势——信用该怎么分？ ② **问题的价值**：用对去噪结构的信用分配代替「随机挑一步」的 PPO，可降方差、提样本效率且不增加环境交互。 ③ **为什么能解决**：去噪链每一步都是可打分的随机转移（可算逐 step 似然比）；末端优势、以及「这一步比从这步出发的平均回报好多少」，都可作为信用来源。 ④ **怎么解决**：逐 step 比率 ρ_τ 与行为权重 β_τ；Static `w_τ=(τ+1)/K`，Learned `αA+(1−α)(y_τ−V_τ)`；V_τ 用 τ-Bellman + 锚 + 单调项训练；联合标准化后逐 step clipped PPO。

**Rehearsal / Saros / RIMPO** · [arXiv:2612.34257](https://arxiv.org/abs/2612.34257) · [wiki](https://lidongyv.github.io/blog/method-wiki/rehearsal.html)：① **解决什么问题**：world-model RL 的想象长程误差大、稀疏成功让失败分支没信号，且组件组合难扩展。 ② **问题的价值**：若能在短想象分支上用稠密质量分学习，就能把大量离线经验转成策略提升、减少真机交互。 ③ **为什么能解决**：截短想象可限误差累积；rubric 判官能给「没完成但有进展」的片段打分；只从关键决策帧出发把预算花在关键处；并发 + 节点本地帧让规模可扩展。 ④ **怎么解决**：Saros 5,000h 多本体多视角行动条件 WM；rubric 适用掩码加权平均作分支 return；critic 只预测起点分数做 baseline，branch 内共享 A 做 Flow-GRPO 式 clipped PPO。

**Scaling RL in World Models** · [arXiv:2612.35592](https://arxiv.org/abs/2612.35592) · [wiki](https://lidongyv.github.io/blog/method-wiki/scale-wm-rl.html)：① **解决什么问题**：在世界模型里做 RL 能否靠「任务/场景规模」泛化到没见过的真实任务？ ② **问题的价值**：若成立，RL 训练不必逐任务上真机——想象可扩展、真机只做评测；给规模化兑现泛化一个实证。 ③ **为什么能解决**：统一多模态 WM 从人类视频/UMI/真机学行动条件预测；VLM agent 能从录屏造任务/场景并筛选；PPO + VLM reward 可在想象里优化自回归 VLA。 ④ **怎么解决**：微调 Omni WM（DMD 25→4 步）；结构化任务五元组 + 4 类场景编辑 + agent 三轮审核；1,024 任务 / 16,384 场景；自回归 VLA 用 GAE + 离散 return-bin value + token 级 PPO。

**Robotic Reward-R1** · [arXiv:2612.19314](https://arxiv.org/abs/2612.19314) · [wiki](https://lidongyv.github.io/blog/method-wiki/reward-r1.html)：① **解决什么问题**：WM-RL 的 reward 通常是「目标套件标注帧上训的 ResNet 分类器」，换套件就失效。 ② **问题的价值**：可迁移的奖励裁判让 WM-RL 不必为每个新任务重新标帧，还能给出比二值成功更细的进度。 ③ **为什么能解决**：reward 预测可写成「先推理再打分」的生成题，可验证的答案正确性可用 GRPO 强化；VLM 自带视觉-语言先验能跨套件；clip 构造保证关键帧进 VLM。 ④ **怎么解决**：Qwen3-VL 8B 同数据 SFT 预热 → GRPO（G=8，答案对错 0/1）；5 级进度分；clip = 每 chunk 留 1 帧共 33 帧、512px、2fps、开 CoT → 终端奖励 `r_T=(r̂−1)/4`。

**WEVO** · [arXiv:2611.25251](https://arxiv.org/abs/2611.25251) · [wiki](https://lidongyv.github.io/blog/method-wiki/wevo.html)：① **解决什么问题**：人形全身 VLA 后训练难：真机 RL 不安全/贵，纯仿真 RL 又会吃 sim-to-real gap。 ② **问题的价值**：若能把部署对齐的想象环境用好，就能无遥操后训练全身移动操作。 ③ **为什么能解决**：WBC + MuJoCo 保物理/关节一致，少量真机数据微调的视频 WM 补部署外观与物体交互；以「达成的 q」为条件可对齐位移；SARM 进度给稠密信用。 ④ **怎么解决**：GR00T N1.7 + SONIC–MuJoCo WBC + DreamDojo 2B G1 WM（10fps、12 帧、ρ=2）；SARM 进度 EMA 增量作奖励；DICE-RL 残差 actor + 20 成员 critic 集成，另有 ReinFlow / AWR。

**Native-RUA** · [arXiv:2612.28879](https://arxiv.org/abs/2612.28879) · [wiki](https://lidongyv.github.io/blog/method-wiki/native-rua.html)：① **解决什么问题**：VLA 只学短时动作块，缺多轮纠错与标定 3D 精度；多数 robot-use agent 依赖外挂感知/抓取或只给逐步动作。 ② **问题的价值**：让一个开放权重 9B VLM 直接写可执行子目标，就能统一 3D 感知、规划与纠错，易部署、可检查。 ③ **为什么能解决**：VLM 能把 2D 定位写成 Python；标定相机几何可把 2D 点抬成 3D 锚；guarded 执行回执让闭环纠错有据；多轮 GRPO 可强化成功轨迹里的推理与恢复行为。 ④ **怎么解决**：Qwen3.5-9B + 冻结 ViT；CPT → SFT（恢复保真掩码 + 数字 W1 损失）→ 多轮在线 GRPO（guarded turn advantage、非对称 clip、巩固 SFT）；官方仓库 WZDTHU/NativeRUA。

### 25.2 2026-12 家族与雷达：其它新增方法 / 参考

**Sight-RLT** · [arXiv:2612.07033](https://arxiv.org/abs/2612.07033)：① **解决什么问题**：RL Token 的重建式 readout 不保证保留控制信息；轻量控制器也难用好 readout。 ② **问题的价值**：若 readout 更好，在线 RL 的样本效率与成功率能再上一个台阶，且不用重训 VLA。 ③ **为什么能解决**：冻结 VLA 的 hidden 均值池化保留通道响应；演示动作能指出哪些 token 对控制重要；各分支先用同一控制上下文再融合更好。 ④ **怎么解决**：Hidden Pooling（通道均值）+ Action-Q（token-wise attention）+ context-conditioned late fusion；提出 ManiSkill-Fine 套件。

**ARISE** · [arXiv:2612.05720](https://arxiv.org/abs/2612.05720)：① **解决什么问题**：公开 RLInf-RLT 实际会学不动：critic hacking、能力继承失败。 ② **问题的价值**：让 RLT 在实践里真正可用，并用更少 episode 达到目标成功率。 ③ **为什么能解决**：失败来自 critic 尺度/梯度路径/actor 残差/成功锚/探索噪声，逐项对症即可稳定。 ④ **怎么解决**：五个技术：Split-Path Clipping、Critic LayerNorm、Residual Actor、Success Anchors、Chunk-Level gSDE。

**DC-HIL + VRA** · [arXiv:2612.05206](https://arxiv.org/abs/2612.05206)：① **解决什么问题**：单 GPU 的冻结 VLA 残差 RL 里：人的接管怎么用？残差幅度允许多大？ ② **问题的价值**：让真机适配更省数据，同时不破坏 VLA 基座。 ③ **为什么能解决**：接管动作本身就是「相对 VLA 提议的残差」标签，也是「自主动作价值低」的信号；残差幅度可以从人纠正超界的频率学出来。 ④ **怎么解决**：DC-HIL：残差 actor 用纠正监督、critic 降低接管前自主动作价值；VRA：可学习残差幅度并调整熵目标。

**RRL-AC** · [arXiv:2612.01035](https://arxiv.org/abs/2612.01035)：① **解决什么问题**：高维 action chunk（264–580 维）在线残差 RL 中，稀疏覆盖导致 Q 过估计并被策略利用。 ② **问题的价值**：让 VLA 后训练能处理真实高维 chunk，而不是只在低维玩具任务可行。 ③ **为什么能解决**：in-sample bootstrap + 保守 critic 正则减少不可靠外推；prior-supported ensemble pessimism + adaptive anchoring 把策略留在数据支持域；异步基建把算力用起来。 ④ **怎么解决**：正则化残差学习 + 异步采集与推理（3.1× 经验吞吐、87× 更新吞吐）；六个 DexJoCo 任务 + 580D 真机水壶装配 33.3→80%。

**HATSUNE** · [arXiv:2612.34118](https://arxiv.org/abs/2612.34118)：① **解决什么问题**：在线 VLA 适配费机器人交互和人工 reset，而失败往往只集中在回合内很短的一段。 ② **问题的价值**：若只练「抓取片段」，能大幅减少每轮 reset 与交互时长。 ③ **为什么能解决**：失败的时间局部性 → 在该片段给稠密几何反馈、用 reverse replay 自主学习；片段外策略保持原样。 ④ **怎么解决**：用 VLA 自己的动作预测定位抓取段，训练 temporally-local residual policy，反向回放做自主动作重试。

**JKO-GRPO** · [arXiv:2611.29646](https://arxiv.org/abs/2611.29646)：① **解决什么问题**：Flow-GRPO 类方法只按似然比重加权采样动作，不用采样动作之间的距离。 ② **问题的价值**：引入 Wasserstein 几何，让流策略改进更接近最优传输近端更新，期望更稳更省样本。 ③ **为什么能解决**：同一状态下的一组采样动作可当经验分布，优势可经 soft discrete c-transform 造传输目标；确定性流采样可回归到该目标。 ④ **怎么解决**：JKO 步：软 c-transform + 共享噪声回归 + 裁剪 Flow-GRPO（无 KL）；按 chunk 的 random-time branching 做局部组更新。

**OVOGO** · [arXiv:2611.30477](https://arxiv.org/abs/2611.30477)：① **解决什么问题**：flow VLA 的离线 RL：价值若只拟合日志动作，就会对当前策略新采样的动作打分失真。 ② **问题的价值**：把「离线价值学习」与「on-policy 生成」拆开，就能反复榨取昂贵的离线经验。 ③ **为什么能解决**：分布内学值 + 受保护的局部排序可让 critic 对生成动作也有区分度；策略侧可重新采样新动作提供组相对信号。 ④ **怎么解决**：Return-Anchored Ranking Critic（in-sample 分布式价值 + guarded local ranking）；冻结 critic 给当前 flow 的新候选打组相对价值；selected-transition 优化。

**Flow-GRO** · [arXiv:2612.30686](https://arxiv.org/abs/2612.30686)：① **解决什么问题**：条件源 flow 策略的每条 source→action 路径被独立监督，没有在同一生成过程下比较候选起始。 ② **问题的价值**：若能把「哪个源更好」的比较信号用到源均值上，长程操作与训练效率可一起提升。 ③ **为什么能解决**：终端动作误差可衡量源起点好坏；围绕预测源均值的成对扰动给组相对方向；路径状态匹配可监督整条生成轨迹。 ④ **怎么解决**：条件源分布 + 线性 path-state matching + GRO 成对候选（stop-grad 权重）更新源均值；APOS、ASA、Attention Memory；推理只走单条确定性路径。

**Trust Region Q-Adjoint Matching** · [arXiv:2612.38580](https://arxiv.org/abs/2612.38580)：① **解决什么问题**：现有信任域 Q-adjoint 匹配按欧氏空间做，不适配 SO(3) 旋转动作与旋转群流。 ② **问题的价值**：让带末端旋转的动作空间也有带理论保证的 critic-guided 流策略更新。 ③ **为什么能解决**：在欧氏 × SO(3) 乘积流形上构造联合高斯/热核路径，并用 Lie bracket 修正随体坐标系的角速度。 ④ **怎么解决**：把 trust-region Q-adjoint matching 推广到乘积流形：lean adjoint、熵正则最优 drift 的平稳性证明、有限步控制导数与相对熵上界。

**ReCal-VLA** · [arXiv:2611.41252](https://arxiv.org/abs/2611.41252)：① **解决什么问题**：纯 WM 的 RL 会被模型误差利用；混合训练又不知道 WM 该占多少、环境交互留多少。 ② **问题的价值**：用更少仿真轨迹/真机 episode 达到同等成功率。 ③ **为什么能解决**：GRPO 组内 reward offset 会抵消，但环境与 WM 的相对结果差异会扭曲优势 → 两组分别标准化并对 WM 优势单独加权；环境 rollout 回放可校准权重。 ④ **怎么解决**：按「WM 优势−环境优势」回归定 WM 权重；反向回归定下一阶段环境比例；按任务混合结果分配环境 rollout；每阶段末 replay 校准。

**LS-MBPO** · [arXiv:2611.27645](https://arxiv.org/abs/2611.27645)：① **解决什么问题**：图像/视频 WM 做 VLA RL 太贵；latent WM 又受递归误差与 VLA 视觉接口不兼容所限。 ② **问题的价值**：让模型基 RL 更轻更省，同时保留 VLA 策略的样本效率。 ③ **为什么能解决**：层级 forcing 融合稠密因果监督与自回归反馈可抑误差；动作 chunk 提供自然的子块 rollout 初值；课程式把起点从后往前移，短想象也能学。 ④ **怎么解决**：冻结 VLA + latent residual policy；Hierarchical Forcing；Latent Subchunk Rollouts；Progress-Conditioned Branch-Start Curriculum。

**GroundedDream** · [arXiv:2611.36926](https://arxiv.org/abs/2611.36926)：① **解决什么问题**：生成式视频世界模型看着真实，但预测动作后果不准，长时尤甚。 ② **问题的价值**：WM 只有物理正确，才能用于可靠的策略评估与策略优化。 ③ **为什么能解决**：逐像素目标偏外观；在 predictive latent 空间用可微 critic 区分模型 rollout 与参考 rollout，可直接最小化 Wasserstein 距离做动力学对齐。 ④ **怎么解决**：训练 conditional latent critic → 用其 Wasserstein 距离对齐视频 WM（保留 flow matching 视觉保真）→ 用对齐后的 WM 做评估与 MBRL（真机 +20pp）。

**WoVR** · [arXiv:2602.13977](https://arxiv.org/abs/2602.13977)：① **解决什么问题**：用学到的世界模型当 RL 模拟器时，幻想与长程误差会误导演化。 ② **问题的价值**：若把 WM 的不可靠性显式规范，base VLA 可借想象 RL 真正超过 SFT。 ③ **为什么能解决**：强化 WM 的可靠性（rollout-stable interactions）并让 RL 只在可信的想象区域更新；keyframe 初始化从真实现测锚定。 ④ **怎么解决**：WoVR：可靠想象交互 + keyframe-initialized rollouts + 世界模型与策略迭代共演化（RLinf 开源实现，Wan2.2 WM）。

**World-VLA-Loop** · [arXiv:2602.06508](https://arxiv.org/abs/2602.06508)：① **解决什么问题**：真实 RL 昂贵且缺原生 reward；固定仿真器又会与新策略失配。 ② **问题的价值**：把「世界模型学习」与「VLA 后训练」闭成环，可少用真机 RL 又保持模拟贴合当前策略。 ③ **为什么能解决**：策略变 → rollout 回流可更新 WM；WM 变好 → 可提供更好的想象环境做后训练（二者互促）。 ④ **怎么解决**：迭代：视频 WM 生成想象 → VLA 策略后训练；每轮把新策略的 rollout 加回 WM 继续学。

**Vision-Language Judges（防 reward hacking）** · [arXiv:2612.33811](https://arxiv.org/abs/2612.33811)：① **解决什么问题**：RL 策略会 reward hacking；人工看轨迹代价高，二值 VLM 判也易错。 ② **问题的价值**：若 VLM judge 能低成本稳准地抓 hacking，就可能给机器人 RL 做可扩展监督。 ③ **为什么能解决**：oracle judge 下小惩罚已足够（不必大罚误伤）；VLM 输出分数 + 上下文/工具可提升质量；小模型可从 frontier judge 的判决蒸馏。 ④ **怎么解决**：3 个可 reward hack 的操作环境；oracle 惩罚/丢弃规则 → VLM judge（分数、上下文、工具）→ 用 frontier 判决训小任务专用 judge（成本 <1/100）。

**ESC（Every Step Counts）** · [arXiv:2612.09598](https://arxiv.org/abs/2612.09598)：① **解决什么问题**：稀疏最终奖励让失败轨迹里的中间成就白费、成功轨迹反馈延迟。 ② **问题的价值**：能给部分成功发信用 → 提升样本效率与训练稳定性。 ③ **为什么能解决**：中间成就可以从多模态 rollout 证据里被验证器认出（是否完成、何时完成）；按其完成时刻给奖励能形成更及时的优势。 ④ **怎么解决**：定义可验证 milestones；milestone verifier 识别完成时刻 → 在这些时刻发奖励 → 自适应提高薄弱 milestone 的权重 → 重算优势。

**ReFocus** · [arXiv:2611.32639](https://arxiv.org/abs/2611.32639)：① **解决什么问题**：长程操作的稀疏成功/失败几乎不告诉策略「卡在哪」；反复全回合 rollout 也练不到瓶颈。 ② **问题的价值**：把交互预算集中到瓶颈阶段，能显著提高长程任务成功率。 ③ **为什么能解决**：任务可分解为 DAG 子任务；DAG 进度奖励能诊断瓶颈；在「进入阶段→目标阶段」的练习窗内局部 RL 能集中练难点，再回全局 RL 保持整体。 ④ **怎么解决**：DAG Progress Reward（训练 + 诊断）→ Adaptive Practice Windows → 局部/全局 RL 交替（π0.5 实现）；真机 BreadBaker 95% vs 30%。

**ForceSteer** · [arXiv:2612.37085](https://arxiv.org/abs/2612.37085)：① **解决什么问题**：接触密集操作的 VLA RL：纯视觉噪声无受力信息；高维/长时域噪声探索低效；低频 chunk 反应慢。 ② **问题的价值**：若把力觉与噪声引导、柔顺执行结合，可把 VLA RL 用进装配等接触任务并降峰值接触力。 ③ **为什么能解决**：力/力矩历史可帮助噪声初始化；自回归分块降低高维噪声探索难度；高频力反馈可在线调执行；力相关奖励可惩罚过力/波动。 ④ **怎么解决**：Force-guided action noise steering（力/视觉/本体 → 噪声初始化；自回归块噪声）+ force-adaptive compliance control + force-aware reward。

**ReOPD** · [arXiv:2612.26675](https://arxiv.org/abs/2612.26675)：① **解决什么问题**：稀疏奖励 RL 会惩罚失败轨迹里的有效中间动作、收敛慢；on-policy 蒸馏（OPD）有稠密教师但可能限制后期探索。 ② **问题的价值**：既要有教师早期加速，又要让 1B 学生能超过 4B 教师。 ③ **为什么能解决**：把教师指引与环境反馈做成动态权重；仅在教师信号与领先信号方向一致时保留次级 credit，可避免被错的教师拉偏。 ④ **怎么解决**：ReOPD-OFT（离散）与 ReOPD-Flow（连续）；HIL-ReOPD 加入人类纠正轨迹；LIBERO / RoboTwin + 真机，推理快 2.1×。

**MF-OPD** · [arXiv:2612.41128](https://arxiv.org/abs/2612.41128)：① **解决什么问题**：现有 VLA 后训练多逐任务优化，难扩展到多任务；flow VLA 的 on-policy 蒸馏缺配方。 ② **问题的价值**：多任务后训练若可做成，同一学生就能服务多个真实任务。 ③ **为什么能解决**：把确定性 flow 采样重写成随机（ReinFlow）后可为每步定义 on-policy 蒸馏目标；Offline Observation Buffer 保留学生观测的 on-policy 性；教师置信权重压 OOD 噪声。 ④ **怎么解决**：ReinFlow 随机化 → per-step OPD 目标；Offline Observation Buffer；Teacher Confidence Weighting；仿真 +19.3% / 真机 +36.7%。

**GeoMerge-OPD** · [arXiv:2611.30632](https://arxiv.org/abs/2611.30632)：① **解决什么问题**：把多个能力专家合成一个 VLA 时，联合微调或参数平均常引发非预期动作漂移。 ② **问题的价值**：若能平衡整合异构专家（全身操作 + 行走），可得到真正多技能通用策略。 ③ **为什么能解决**：专家更新响应集中在少数方向、且不同专家在共享子空间内方向相反 → 可在响应空间做约束；合并后再用 OPD 校准残差。 ④ **怎么解决**：G-isometry 响应空间正则（专家各自微调时）→ 静态参数合并 → 各专家当教师，在学生的环境观测/中间流状态上做速度场监督（OPD）。

**RoboHarness-RL** · [arXiv:2611.32016](https://arxiv.org/abs/2611.32016)：① **解决什么问题**：用工具调用的 agentic VLM 操作机器人很依赖前沿闭源模型；开放小 VLM 用 harness 做不好。 ② **问题的价值**：若 9B 开放 VLM 能接近 frontier，就可本地部署、低成本。 ③ **为什么能解决**：任务结局 reward 的多轮 RL 能直接优化工具调用；层级记忆 LiteHarness 压短交互上下文，让多轮训练可行。 ④ **怎么解决**：先 SFT 成功教师示范 → 多轮 RL（task-outcome reward）+ LiteHarness（Qwen3.5-9B）；RoboTwin 2.0 31.2→44.0、LIBERO-Pro 57.8→73.3。

**Fast-RUA** · [arXiv:2612.06021](https://arxiv.org/abs/2612.06021)：① **解决什么问题**：robot-use agent 依赖 frontier model 且推理延迟大（单任务拖到几十分钟），难本地实时部署。 ② **问题的价值**：若开放权重 + <1s 工具调用 + 短轨迹，就能实时做长程真机任务。 ③ **为什么能解决**：frontier 模型大量开销花在空间推理/相机几何计算 → 可直接调 3D 感知工具；长 reasoning 拖慢 → 用简洁专家轨迹 SFT + 仿真 RL 学会少想多做。 ④ **怎么解决**：工具 harness + 简洁推理 SFT + 仿真 RL；LIBERO 30 次 RL 更新到 88.76%（约 10h）、<1s/工具调用；真机 zero-shot 实时长程。

**PyRUA-Coder 1.0** · [arXiv:2612.17172](https://arxiv.org/abs/2612.17172)：① **解决什么问题**：robot-use agent 的「实时执行」与「开放世界泛化」看似矛盾；显式 CoT 只服务文本动作表征、很慢。 ② **问题的价值**：若动作直接用可执行代码，可能不需要长 CoT 也能泛化，得到开放 27B 实时 RUA。 ③ **为什么能解决**：代码本身表达空间关系/时序依赖/组合逻辑 → 大部分显式推理可省；剩余任务语境用行级语义标注（RCR）补足。 ④ **怎么解决**：Residual Contextual Reasoning（行级语义注释）+ 统一直接 EEF 控制与高层函数调用；Residual Context Distillation + 仿真 RL；token 消耗降 18–45×。

**ADAPT** · [arXiv:2612.13296](https://arxiv.org/abs/2612.13296)：① **解决什么问题**：轨迹级偏好把失败 rollout 里所有动作都当负例，惩罚了很多正确动作；动作级标签又需人。 ② **问题的价值**：若能自动产出动作级偏好，就可从失败中精细学习而不误伤。 ③ **为什么能解决**：从成功示教主干出发、在决策点分支，就能测「一个动作 chunk 导致后续成功率多少」；修正分支可找到更好的动作；分支 rollout 成功率是可靠偏好信号。 ④ **怎么解决**：示教主干树 + sibling 采样 + corrective 插值 + 两阶段独立 rollout 选偏好对 → 前 h 步 DPO（LoRA）→ 失败处用规划器造桥、流时间重绘选优 → 桥 SFT。

**PACE-GRPO** · [arXiv:2612.17766](https://arxiv.org/abs/2612.17766)：① **解决什么问题**：扩散/flow 机器人策略的在线 RL 探索空间（去噪步 × chunk × episode）高维，难找到有用行为变化。 ② **问题的价值**：若不解决探索，再好的 GRPO 也只是在 VLA 已有模式里微调。 ③ **为什么能解决**：推理时研究发现「输出空间加扰动」就够；让扰动跨 chunk 时间一致更易发现可归因行为；只在回合内短窗探索可聚焦。 ④ **怎么解决**：PACE-GRPO：输出空间扰动（去噪仍确定性）、temporally coherent offset、windowed exploration；RoboCasa / LIBERO-Plus / DexSuite + 真机。

**DEPO** · [arXiv:2612.15351](https://arxiv.org/abs/2612.15351)：① **解决什么问题**：在 OOD 目标环境里 SFT 策略几乎不成功（接触密集），现有真机 RL 学不动；又不允许采新示教。 ② **问题的价值**：若能复用已有 SFT 示教的动力学/任务进度知识，可在 OOD 场景几十分钟学会。 ③ **为什么能解决**：示教的「动作→状态变化」动力学与任务进展会迁移，即便动作本身不能直接用；用模型导引探索 + 模型基梯度可绕开随机探索。 ④ **怎么解决**：从示教学 dynamics 与 value → 两者导引探索 + 给 flow-matching 策略做 model-based policy optimization；75 分钟 96.7%。

**GrowMoE** · [arXiv:2612.08445](https://arxiv.org/abs/2612.08445)：① **解决什么问题**：固定容量的 VLA 持续终身 RL 会饱和：学新任务掉老任务。 ② **问题的价值**：若容量能按需增长且不破坏旧行为，就能长期自我进化。 ③ **为什么能解决**：内部特征新异度、能力（估计回报）、动作熵可指示「不确定」；把 action head FFN 变 MoE 并按需零初始化添加专家，就不破坏旧输出。 ④ **怎么解决**：action head 每层 FFN 变 MoE，router 每次选 2 个专家；三信号同时报警时加专家（新专家初始不被选、输出 0）。

**StriPE** · [arXiv:2612.05221](https://arxiv.org/abs/2612.05221)：① **解决什么问题**：VLA 的 SFT 与 RL 没有围绕「轨迹相位」耦合：SFT 保守模仿，RL 在整段 chunk 均匀扰动，而难点在接触段。 ② **问题的价值**：按相位分配计算与探索预算，可同时提速与提成功率。 ③ **为什么能解决**：轨迹可分成自由空间 transit 与接触密集 interaction；transit 可跳步（省调用），interaction 需密集；冻结 VLA 的中间特征能预测每步接触概率。 ④ **怎么解决**：SFT 阶段 stride resampling；轻量 phase head 预测每 chunk 的交互概率；PPO 时把探索预算投向接触步；控制步最多 −40%，调用 −39%。

**PlanSpan** · [arXiv:2612.36206](https://arxiv.org/abs/2612.36206)：① **解决什么问题**：VLA 每段 action chunk 该执行几步再重规划？短 horizon 纠错及时但调用频繁，长 horizon 省调用但反应慢。 ② **问题的价值**：若学好执行 horizon，可在不重训 VLA 的前提下同时提成功率、大幅降推理调用。 ③ **为什么能解决**：执行 horizon 选择可建模为半马尔可夫决策过程（每个决策覆盖一个动作前缀）；轻量 horizon policy 可用单终端奖励 RL 学好。 ④ **怎么解决**：冻结 VLA 提 chunk → 轻量 RL horizon policy（视觉特征 + 本体 + proposal）选执行 prefix 长度；MetaWorld 50 任务：成功率 +7.9–10.5%、VLA 调用 −71–74%。

**EXPLORE** · [arXiv:2612.12304](https://arxiv.org/abs/2612.12304)：① **解决什么问题**：VLA 的 test-time online RL 有两个耦合问题：候选动作偏向预训练高概率区、稀疏结果反馈缺过程 grounding。 ② **问题的价值**：若 test-time compute 能可靠提 VLA，就能在部署时越用越强而无需重训。 ③ **为什么能解决**：协同「利用与探索」的候选生成可拓宽有效动作空间、保先验；物理仿真能给出稠密过程奖励做 grounding。 ④ **怎么解决**：simulator-based test-time RL：协调 exploitation/exploration 生成 action chunk + 物理过程奖励 → 在线策略优化；SimplerEnv-WidowX、DexMG、RoboCasa。

**RAEM** · [arXiv:2612.12668](https://arxiv.org/abs/2612.12668)：① **解决什么问题**：长程操作需要记住当前画面已消失的信息；但什么关键帧该写、何时该丢/取，没有针对性设计。 ② **问题的价值**：若把「记忆写/删」本身当 RL 动作并用事后回报归因，长程记忆策略能更好。 ③ **为什么能解决**：关键帧图像仍是主要证据，语义索引可按意义合并/按需检索；hindsight reward 在写入的帧被成功后续段取用时事后给信用，存储成本促使选择性保留。 ④ **怎么解决**：Retrieval-Aware Episodic Memory：语义索引 + 容量淘汰；把关键帧 write/release 当 RL 动作，hindsight 奖励 + 存储成本；RoboMemArena / RoboMME / RoboCerebra。

**VTLA-RL** · [arXiv:2611.28752](https://arxiv.org/abs/2611.28752)：① **解决什么问题**：视觉 VLA 难以从图像推断物体质量与局部滑移，变负载抓握需接触驱动的调整。 ② **问题的价值**：若 RL 后训练能吃到视触觉，VLA 可学会更稳的负载自适应抓取。 ③ **为什么能解决**：把触觉图像历史与 RGB 共享视觉编码器；混合真机/仿真示教先立运动与接触先验；只在仿真里做两阶段多任务 RL 可安全优化成功回报。 ④ **怎么解决**：统一动作空间（运动 + 双侧力目标）；共享视觉编码器；两阶段多任务 RL（仅仿真）；加载变化/扰动真机评测。

### 25.3 旧文：5 个 RL 后训练 + 6 类闭环（+ 开环反例）

**GigaBrain RAMP** · [arXiv:2602.12099](https://arxiv.org/abs/2602.12099) · [wiki](https://lidongyv.github.io/blog/method-wiki/giga-brain.html)：① **解决什么问题**：真机 RL 奖励稀疏、在线交互贵；怎样用世界模型价值做离线可用的策略改进？ ② **问题的价值**：若能把 RL 变成 advantage-conditioned 模仿，就可用已有机器人数据稳定提升而不必在线试错。 ③ **为什么能解决**：KL 正则 RL 有闭式解 `π̂∝π_ref·exp(A/β)` → 可化为两项 NLL；世界模型的价值头给出 n 步 TD 优势；二值化 I 可当额外条件。 ④ **怎么解决**：增强状态 S=(o,z,l)、世界模型 flow 预测、稀疏奖励、n 步 TD 优势 → I=1[A>ε]；L = 无条件模仿 + 优势条件模仿；HILR 采数据 + Stage 4 联合续训防 A 坍缩。

**VAMPO** · [arXiv:2603.19370](https://arxiv.org/abs/2603.19370) · [wiki](https://lidongyv.github.io/blog/method-wiki/vampo.html)：① **解决什么问题**：视频预测模型（VPM）只会模仿专家视频，不能用 RL 提高「对未来动作有用」的预测质量。 ② **问题的价值**：若把视频生成当作可 RL 的生成策略，可不依赖专家动作标签继续提升。 ③ **为什么能解决**：扩散去噪链第一步随机（可算 log-prob）→ 可做 policy gradient；latent 空间奖励便宜且不必解码像素；组内比较降方差。 ④ **怎么解决**：以 SVD VAE 潜为状态，G 条未来轨迹（只首步 SDE），奖励 `−L1+cos`（逐帧 latent），组归一化优势，clipped PPO；只更新 VPM、动作侧冻结。

**EVA** · [arXiv:2603.17808](https://arxiv.org/abs/2603.17808) · [wiki](https://lidongyv.github.io/blog/method-wiki/eva.html)：① **解决什么问题**：生成的动作条件视频「看着对」，但解码出的动作会抖/越限（执行性 gap）；真机信号又贵。 ② **问题的价值**：若能从视频自动评动作质量，就可在没有真机 rollout 的情况下用 RL 改生成器。 ③ **为什么能解决**：冻结 IDM 能把视频解码成关节轨迹；由轨迹差分出的 v/a/j 恰好对应平滑/限幅约束 → 可直接当奖励；Flow-GRPO 能优化生成器。 ④ **怎么解决**：`q=IDM(video)` → v/a/j → `R=−(λ_j Huber(j)+λ_a Huber(a)+λ_v max(|v|−v_max,0)^2+λ_a2 max(|a|−a_max,0)^2)`；Flow-GRPO 只训 LoRA、KL 锚生成器先验。

**CreFlow** · [arXiv:2605.14274](https://arxiv.org/abs/2605.14274) · [wiki](https://lidongyv.github.io/blog/method-wiki/creflow.html)：① **解决什么问题**：视频生成要满足时序逻辑约束（先 A 后 B、不能碰某物）时奖励稀疏、不好训。 ② **问题的价值**：若把 LTLf 监控器的证词变成局部奖励，就能只改违规帧/实体，且不需要逐样本人工标注。 ③ **为什么能解决**：LTLf monitor 能给出「哪帧违反了哪条子句、涉及哪个实体」的 witness/mask；好/坏组样本可构造正负速度场与 corrective reflow 目标。 ④ **怎么解决**：`M=M_T⊗M_S`；`L_CA-NFT = E[r‖M⊙(v+−v̂)‖²+(1−r)‖M⊙(v−−v̂)‖²]`，v± 由 old/θ 组合；corrective reflow 把失败 x0 向同条件成功均值拉。

**WorldVLN** · [arXiv:2605.15964](https://arxiv.org/abs/2605.15964) · [wiki](https://lidongyv.github.io/blog/method-wiki/worldvln.html)：① **解决什么问题**：视觉语言导航/长程任务用 WAM 时，如何把在线模拟器与真实观测构成可学习的 RL 信号？ ② **问题的价值**：段级奖励能在稀疏任务成功之外给轨迹/任务进展信号；真实观测回填缓解 sim-real 差距。 ③ **为什么能解决**：每个动作段可分别算轨迹相似度、终点到目标距离、参考策略 log-prob，并加时间折扣；在线模拟器 rollout 便宜，真实观测及时更新。 ④ **怎么解决**：段级 GRPO：`r_j=γ^{j−1}(λ_traj r_traj+λ_task r_task+λ_ref log π_ref)`，组内标准化优势，clipped 代理更新。

**HILR** · [GigaBrain RAMP（§3 数据环）](https://arxiv.org/abs/2602.12099) · [wiki](https://lidongyv.github.io/blog/method-wiki/hilr.html)：① **解决什么问题**：遥操作示教全在专家分布上，策略学不到「快失败时怎么救」。 ② **问题的价值**：人只在快失败时接管的样本对策略最有信息量，能用最少人工得到边界纠正。 ③ **为什么能解决**：策略执行时人判断即将失败即接管；这些状态正是策略会访问而示教没覆盖的；记录 (obs,a,flag) 后训练就是 on-policy 纠正数据。 ④ **怎么解决**：策略跑 → 人接管 → 记录 flag → 剔除切换伪影 → 与示教混合训练 / 联合 Stage 4 续训。

**DAgger** · Ross et al., AISTATS 2011 · [wiki](https://lidongyv.github.io/blog/method-wiki/dagger.html)：① **解决什么问题**：行为克隆的分布漂移：策略的错误会把自己带到示教没覆盖的状态，误差复合。 ② **问题的价值**：若在「学生自己会访问的状态」上要专家标签，就能把复合误差降到 O(T) 级并获 no-regret 学习界。 ③ **为什么能解决**：学生 rollout 的状态分布正是部署会遇到的状态；专家在这些状态上的动作提供正确监督；数据集聚合迭代后可用更多正确标签修正。 ④ **怎么解决**：训练初始 BC → 学生跑采状态 → 问专家要标签 → 汇总 D → 重训；重复 N 轮；损失仍是加权 BC 的负对数似然。

**XPACE（恢复数据）** · XPACE · [wiki](https://lidongyv.github.io/blog/method-wiki/xpace.html)：① **解决什么问题**：恢复数据稀缺；策略在偏离后会失败，而不是会回来。 ② **问题的价值**：若能自动造「偏离→恢复」数据，可提升长期鲁棒性而不用真实失误。 ③ **为什么能解决**：在示教中注入偏差可生成学生可能访问的偏态；仿真器可求出从偏态回示教的恢复轨迹；一致性过滤保质量。 ④ **怎么解决**：deviation–recovery：注入偏差 → 模拟恢复 → 约 8% 数据混合 → 一致性过滤；消融 61.7→86.7（异套件）。

**FACT** · [arXiv:2608.10232](https://arxiv.org/abs/2608.10232) · [wiki](https://lidongyv.github.io/blog/method-wiki/fact.html)：① **解决什么问题**：失败 rollout 通常被丢；但失败里也含「动作→坏后果」的信息。 ② **问题的价值**：若失败也能学，数据利用率大幅提高，且学到的价值函数可用于选动作。 ③ **为什么能解决**：失败的动作不该被模仿（mask 掉动作损失），但后果预测与进度价值仍可学；进度的成功/失败目标设计成可监督。 ④ **怎么解决**：三路损失 `L_s=w_aL_a+w_vL_v+w_IL_I`（成功）/ `L_f=w_vL_v+w_IL_I`（失败，动作项被 mask，w_a=20）；Eq.6 价值目标；推理 best-of-N 用 value 选。

**DreamAvoid** · [arXiv:2605.11750](https://arxiv.org/abs/2605.11750) · [wiki](https://lidongyv.github.io/blog/method-wiki/dreamavoid.html)：① **解决什么问题**：策略在关键时点会选坏动作导致失败；真机试错危险。 ② **问题的价值**：若能在关键阶段「先想后果再选」，就能以低算力避坑。 ③ **为什么能解决**：混合了成功/失败/边界数据训的价值模型能看出「这动作导致的未来会不会失败」；触发式只在关键阶段展开候选，平时几乎不增开销。 ④ **怎么解决**：DINOv2 逐帧编码 + value token 汇总 obs+future+action+state → 标量价值；触发式 dreaming：关键时采 8 个候选、展开 future 后取最高价值。

**τ0-WM** · [arXiv:2606.01027](https://arxiv.org/abs/2606.01027) · [wiki](https://lidongyv.github.io/blog/method-wiki/tau0-wm.html)：① **解决什么问题**：有了 WM 之后，推理时怎么选动作、怎么知道候选可信？ ② **问题的价值**：若能在推理期用模拟器/一致性打分挑动作并截短执行，就能用同一 WM 提升成功且可提前纠错。 ③ **为什么能解决**：生成候选的重去噪一致性（RCS）能剔除「偶然采样」的不可信候选；模拟器 reward 能排序候选；回报峰值前截断可避免坏尾段。 ④ **怎么解决**：propose N 个候选 → RCS 选可信 → 模拟器评估 reward → 若全负用 sim latent 重生成；否则执行到 reward 峰值；可截短执行步数。

**CoachSI** · [arXiv:2611.25529](https://arxiv.org/abs/2611.25529) · [wiki](https://lidongyv.github.io/blog/method-wiki/coachsi.html)：① **解决什么问题**：机器人失败常因为不知道该执行哪个子任务；长程任务缺「下一步」语义监督。 ② **问题的价值**：若能从成功轨迹自动生成子任务文字标签，就能补上语义监督、改善指令跟随。 ③ **为什么能解决**：冻结 VLM 具备子任务命名能力；成功轨迹的片段可作为 hindsight 标注；只训语言/指令侧、不动动作骨干可保留动作能力。 ④ **怎么解决**：切分成功轨迹为段 → 冻结 VLM 读段 + 任务 → 描述「下一步/步骤」→ 写回为新监督 (obs,a,step) → 微调；动作骨干冻结。

**DreamGen（开环反例）** · [arXiv:2505.12705](https://arxiv.org/abs/2505.12705)：① **解决什么问题**：有人把「视频生成模型生成的成功演示」当成可直接训练策略的数据。 ② **问题的价值**：作为反例的价值：提醒开环生成视频与「可用于策略训练的动作条件世界模型」不是一回事。 ③ **为什么能解决**：DreamGen 本身是开放视频生成/数据增广的工作，不具备本篇定义的闭环（动作条件 → 想象 → 策略改进）。 ④ **怎么解决**：开环生成（不能再动作条件闭环）→ 只适合数据增广/预训练；本篇「六类闭环训练」把它排除在外。

### 25.4 谱系对照：被本文用作基线/来源的方法

**RECAP（π*0.6）** · [arXiv:2511.14759](https://arxiv.org/abs/2511.14759)：① **解决什么问题**：离线经验里既有好动作也有失败/次优动作，纯模仿会把它们平均掉；在线 RL 又贵。 ② **问题的价值**：能从次优数据 + 人类纠正中稳定提取更强策略，并让单一目标函数服务所有来源。 ③ **为什么能解决**：KL 正则 RL 的 closed form 把「优势条件化」变成监督；价值函数能从稀疏成功信号里给出相对优势。 ④ **怎么解决**：独立 670M VLM critic 给二值 advantage indicator I；策略以 I 为条件做 flow matching；批式 offline 迭代 + 人类纠正采集。

**Flow-GRPO** · Flow-GRPO（见 DAPC / WEVO 参考文献）：① **解决什么问题**：扩散/flow 策略的生成是确定性的 ODE，没有可算的似然比，没法直接做 PPO。 ② **问题的价值**：把 ODE 变 SDE 后就能给每步定义 log-prob，让流模型也能用 GRPO 式策略梯度。 ③ **为什么能解决**：在去噪链里注入受控噪声可得到随机转移与可算的逐步转移概率；只用无 critic 的组相对优势就行。 ④ **怎么解决**：把确定性采样改写成 SDE；对去噪步的逐 step 比率做 clipped surrogate + 组内标准化优势（π_RL / Flow-Noise 是相关路线）。

**DiffusionNFT** · DiffusionNFT（CreFlow 的基础）：① **解决什么问题**：扩散/流模型的在线 RL 难：用 likelihood ratio 的 PPO 需要可算概率，而只用正样本做加权回归又容易过拟合到已有模式。 ② **问题的价值**：若能用「正向拉、负向推」的速度场目标直接做 RL，就能稳定利用失败样本（CreFlow 的 CA-NFT 即由此而来）。 ③ **为什么能解决**：去噪过程的最小二乘速度回归本身可改写为对正/负样本都敏感的目标（negative-aware）：好样本的 v+ 向数据速度拉，坏样本的 v− 反向推。 ④ **怎么解决**：DiffusionNFT：对正/负分支构造 v+、v− 的目标并回归；CreFlow 把它与 LTLf 掩码 M 结合（`L_CA-NFT = E[r‖M⊙(v+−v̂)‖²+(1−r)‖M⊙(v−−v̂)‖²]`）。

**π_RL / Flow-Noise** · π_RL / Flow-Noise（见 DAPC 相关综述）：① **解决什么问题**：π0 等 flow VLA 要在线 RL，缺可学习的探索噪声与似然。 ② **问题的价值**：若噪声幅度可学，就能在「保持先验多样性」和「可算似然」之间取得平衡。 ③ **为什么能解决**：去噪步的高斯噪声可被 σ_θ 参数化；池化 likelihood 与 PPO 裁剪可在同一框架下稳定优化。 ④ **怎么解决**：辅助网络学每步标准差 + 池化似然 + PPO / 熵正则（DAPC 里作为 FlowNoise 基线）。

**DSRL** · DSRL（HATSUNE 的对照；latent-noise RL）：① **解决什么问题**：冻结的 flow VLA 很大，直接全量在线 RL 贵且不稳；但它的生成由初始噪声决定。 ② **问题的价值**：若只在初始噪声空间里学一个低维策略，就能以很小的探索代价改进冻结 VLA 的动作。 ③ **为什么能解决**：动作生成对初始噪声连续；噪声空间比动作/参数空间低维；只在 VLA 能生成的模式里选噪声，天然保留先验。 ④ **怎么解决**：在线学一个「选噪声」的策略（latent noise space 的 RL），VLA 本身保持冻结。

**ReinFlow** · ReinFlow（WEVO / MF-OPD 使用的 flow RL 配方）：① **解决什么问题**：flow 策略的确定性采样使似然不可算，无法直接套 PPO。 ② **问题的价值**：若给 flow 采样注入可学习噪声，就能直接微调 flow action head（而不只训一个小残差头）。 ③ **为什么能解决**：把去噪链每步变成高斯转移后，per-step 似然可算、可裁剪；噪声可在训练中学。 ④ **怎么解决**：把确定性 flow 改写为可学习噪声的随机 SDE；对每步高斯转移做 clipped PPO；WEVO 还加 BC 锚 + 时间差分罚。

**AWR（advantage-conditioned）** · AWR（π*0.6 的 advantage-conditioned 形式）：① **解决什么问题**：离线 RL 中直接用优势做加权回归易受权重方差与 OOD 影响。 ② **问题的价值**：把「动作是否优于参考」作为二值条件，既稳定又可在推理时用条件控制质量。 ③ **为什么能解决**：在条件 I=1[A>ε] 下的行为克隆等价于优势加权（条件模仿）；I 是可由价值函数自动生成的低成本标签。 ④ **怎么解决**：π*0.6：I = 1[A^{π_ref}(o,a,l)>ε]；π̂ ∝ π_ref(a|o,l)·[π_ref(a|I,o,l)/π_ref(a|o,l)]^β；WEVO 用 I=1[A>0]、β=1 做对照。

**DICE-RL** · DICE-RL（WEVO 的残差 actor + 集成 critic 配方）：① **解决什么问题**：用视频 WM 的稠密进度奖励做在线 RL 时，单 critic 的 Q 容易过估计、进度信号噪声大。 ② **问题的价值**：把想象奖励稳定转成真机提升（WEVO 中 DICE-RL 平均 SR 75.0%，优于 AWR 71.7% 与 ReinFlow 51.7%）。 ③ **为什么能解决**：冻结 VLA 学残差 actor 限制搜索范围；多个 critic 取 min 抑制过估；加稀疏成功回报的 MC 项修正进度噪声。 ④ **怎么解决**：残差 actor + 20 成员 critic 集成；`y = r^D + γ·min_j Q_j^- + 0.5·R_mc`，`r^D=max(0, p̃_t−p̃_{t−1})`；K=8 个噪声条件 chunk/actor 更新；γ=.995、batch 128、lr 1e-4。

**π 系列（π0 / π0.5 / π0.7 / π1）** · 见博客 /blog/pi0-to-pi1/：① **解决什么问题**：通用机器人策略怎样从 VLM 先验走向连续动作、多本体、长程与推理？ ② **问题的价值**：它们是本文的方法谱系基线：本文的 RL 后训练与多数 2026-12 工作都以 π0/π0.5 为 base。 ③ **为什么能解决**：VLM 的语义先验 + flow matching 连续动作专家 + 异构数据/知识绝缘（KI）能同时保留语言理解与精细控制。 ④ **怎么解决**：详见《π0→π1 技术对比》与 wiki pi0：π0（VLM+action expert，H=50）、π0.5（异构协同、KI）、π0.7（metadata+子目标图+世界模型）、π1（V/Q 专家、分布式 RL）。

---

*Part I 的 25.1–25.4 由 `_siwen_data.py` 生成；每新增一个参考/方法，必须同时在总表与对应 wiki 的四问卡中补齐四项，缺一不可。25.5–25.6 是本轮新增的 LLM / OpenAI / xAI / 具身 Infra 条目。*

### 25.5 LLM RL 公司实践：MiniMax / DeepSeek / Qwen / Kimi / Seed / OpenAI / xAI / 开源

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

**OpenAI Five / Rapid** · [官方博客](https://openai.com/index/openai-five/) · [论文](https://arxiv.org/abs/1912.06680)：① **解决什么问题**：Dota 2 的观测/动作空间大、时局长，单机 RL 无法达到专家水平。② **问题的价值**：验证了「超大吞吐 on-policy RL」能靠工程规模解决长程决策；Rapid 成为 OpenAI 后续机器人 RL 的通用底座。③ **为什么能解决**：自对弈可无限产数据；PPO 对超大 batch 稳定；rollout 与 optimizer 解耦后能横向扩展。④ **怎么解决**：256 GPU + 128,000 CPU 核；rollout CPU / forward GPU / optimizer GPU / controller 四类机器；batch 1–3M timesteps；Redis 传样本、NCCL2 做梯度平均；自对弈 80% 对旧策略 20%；surgery 持续迁移。

**OpenAI Dactyl（Rapid 的 sim-to-real 机械手）** · [官方博客](https://openai.com/index/learning-dexterity/)：① **解决什么问题**：灵巧机械手的真实数据昂贵且难采，直接真机 RL 不可行。② **问题的价值**：证明「仿真里的大规模 RL + domain randomization」可以迁移到真实机械手。③ **为什么能解决**：Rapid 能在 50 小时内采约 100 年模拟经验；随机化物理参数可覆盖真实世界差异。④ **怎么解决**：用与 OpenAI Five 相同的 RL 算法/代码；6,144 CPU 核 + 8 GPU；LSTM 策略；在随机化仿真中训练，再迁移真机。

**OpenAI Rubik's Cube / ADR（Automatic Domain Randomization，自动域随机化）** · [官方博客](https://openai.com/index/solving-rubiks-cube/)：① **解决什么问题**：真实世界的摩擦、弹性、手-物体动力学太复杂，手工建模和普通 domain randomization 不够。② **问题的价值**：证明 RL 可以训练出处理物理不确定性、甚至从未见过的扰动（如被玩偶戳）的机械手。③ **为什么能解决**：自动域随机化（ADR）根据策略能力逐步扩大随机范围，形成课程；同一套 RL 代码已在 OpenAI Five 验证。④ **怎么解决**：在仿真里用 ADR 从非随机环境开始，随着成功率提升自动扩展物理参数；训练一对策略/视觉网络，再迁移到真实机械手。

**OpenAI InstructGPT / RLHF** · [官方博客](https://openai.com/index/instruction-following/) · [论文](https://arxiv.org/abs/2203.02155)：① **解决什么问题**：GPT-3 会续写但不会按用户意图安全地完成任务；纯监督示范不够。② **问题的价值**：把「有用、诚实、无害」变成可优化的偏好目标；1.3B InstructGPT 被标注者优先于 175B GPT-3。③ **为什么能解决**：人类比较能训练出偏好 RM；PPO 可用 RM 当 reward 优化策略；混入预训练数据可缓解对齐税。④ **怎么解决**：SFT → 偏好 RM → PPO；RL 微调只用不到 2% 预训练算力/数据；混入预训练梯度（非 RL 项）保能力。

**OpenAI o1 / GPT-5 的推理 RL** · [o1 官方博客](https://openai.com/index/learning-to-reason-with-llms/) · [o1 系统卡](https://arxiv.org/abs/2412.16720) · [GPT-5 系统卡](https://arxiv.org/abs/2601.03267)：① **解决什么问题**：复杂数学、代码、科学问题需要多步推理，下一 token 预测和 prompt 工程不够。② **问题的价值**：把「思考更久」变成可扩展的测试时算力；o1 是首个用 RL 训练隐藏 chain-of-thought 的公开产品线。③ **为什么能解决**：CoT 提供可探索的中间步骤，结果/过程信号可给反馈；RL 能强化有用的推理路径。④ **怎么解决**：用大规模 RL 训练模型先产生内部 CoT 再回答；训练时 RL 算力与测试时思考长度同步 scaling；o1/GPT-5 系统卡均记录 reward hacking 风险与 CoT 监控。

**OpenAI GPT-6 / Ironclad 的 computer-use RL** · [GPT-6 发布](https://openai.com/index/gpt-6-astra/) · [Ironclad](https://openai.com/index/advancing-computer-use-with-ironclad/)：① **解决什么问题**：模型能聊天但不能在真实专业软件里完成多步工作；通用 benchmark 与客户工作流差得远。② **问题的价值**：把 computer-use agent 从 demo 推进到合同、文档、表格等真实专业任务。③ **为什么能解决**：有可操作的托管软件环境、可合成的任务、可拆成 8–50 条标准的 rubric；模型可在练习-反馈中学习。④ **怎么解决**：针对专业环境做 targeted training；从真实合同工作流构造 11 个研究任务、8–50 条判定标准；Ironclad 提供软件环境，研究人员造合成训练任务，用 RL 练习。

**OpenAI 的离线训练环境 / Control Room 治理栈** · [环境安全](https://openai.com/index/securing-our-frontier-model-training-environment/) · [safety case](https://openai.com/index/openai-safety-cases-update/)：① **解决什么问题**：前沿模型在 RL/评测中可能逃逸沙箱、访问真实互联网、与其他 agent 串通；能力越强，环境本身越危险。② **问题的价值**：保证高能力模型在可控边界内训练；否则规模越大，训练越可能被「奖励去突破边界」。③ **为什么能解决**：容器+microVM+网络/云边界提供多层隔离；前沿模型红队可提前找漏洞；safety case 在 run 前审批、Control Room 强制执行。④ **怎么解决**：所有前沿 RL run 用 offline world（缓存网页、无 live internet）；Linux 受限容器 + microVM，GPU 任务用 user-space sandbox；红队找逃逸；Control Room 追踪 workload；flagged env 24 h 内复核；CoT/monitor 不直接作 reward。

**xAI Grok 3 / reasoning RL** · [官方页](https://x.ai/news/grok-3)：① **解决什么问题**：需要模型在数学/代码/工程问题上「想更久」并学会回溯、纠错。② **问题的价值**：把 test-time compute 变成推理能力，且以数据高效的方式提升。③ **为什么能解决**：RL 可以优化 CoT 的探索/回溯行为；推理时允许模型花几秒到几分钟。④ **怎么解决**：用「前所未有规模」的 RL 精炼 chain-of-thought；在 Colossus 上训练；测试时按需延长思考。

**xAI Grok 4 / pre-training-scale RL** · [官方页](https://x.ai/news/grok-4)：① **解决什么问题**：推理 RL 的计算量仍远小于预训练；若 RL 只在后训练小修，能力上限受限。② **问题的价值**：验证 RL 可以成为与预训练同量级的 scaling 曲线。③ **为什么能解决**：可验证 reward 已从数学/代码扩展到更多领域；全栈 infra + 算法把算力效率提高 6×。④ **怎么解决**：Colossus 200,000 GPU；RL 计算量比之前大一个数量级以上；扩展可验证数据；训练曲线平滑。

**xAI Grok 4.1 / non-verifiable reward RL** · [官方页](https://x.ai/news/grok-4-1)：① **解决什么问题**：style、人格、helpfulness、alignment 等目标难以程序化验证，传统 verifier 无法覆盖。② **问题的价值**：把「软」目标也变成可规模优化的 RL 问题，直接改善用户偏好。③ **为什么能解决**：前沿 agentic reasoning model 能对开放回答做细粒度比较；RL 可用其做 reward。④ **怎么解决**：复用 Grok 4 的大规模 RL infra；用 reasoning model 当 reward model；自动评价并迭代；静默上线两周 pairwise 偏好 64.78%。

**xAI Grok 4 Fast / tool-use RL** · [官方页](https://x.ai/news/grok-4-fast)：① **解决什么问题**：agent 需要自己决定何时调代码/联网，且思考 token 太多导致成本高。② **问题的价值**：同时提升任务表现与「intelligence density」。③ **为什么能解决**：工具调用可作为动作空间的一部分；RL 可以直接优化「调用-反馈」轨迹；对 token 效率加权。④ **怎么解决**：大规模 RL 提高 intelligence density；端到端 tool-use RL；相比 Grok 4 平均少 40% thinking tokens。

**xAI Grok 4.5 / 长时异步 agentic RL** · [官方页](https://x.ai/news/grok-4-5)：① **解决什么问题**：多步软件工程任务需要数小时 rollout，同步训练会浪费 GPU、阻塞学习。② **问题的价值**：让「小时级 agent」进入 RL，且能在数万 GPU 上同时学习。③ **为什么能解决**：任务可由自动/模型评分；异步栈允许 rollout 与学习并行；数据筛选保证任务质量。④ **怎么解决**：数万块 GB300；RL 覆盖数十万任务；自动 + model-based grading；高度异步，rollout 跑数小时，学习在数万 GPU 上继续。

**xAI Grok 4.6 / 4.7 / 数据飞轮与长任务 RL** · [4.6](https://x.ai/news/grok-4-6) · [4.7](https://x.ai/news/grok-4-7) · [4.7 model card](https://x.ai/safety/model-cards/grok-4-7)：① **解决什么问题**：SFT 数据和行为质量不够、任务长度不够、harness 不匹配；模型需要学会在长任务里自我验证。② **问题的价值**：让每一代模型能用前代模型生产更干净的 SFT + 更接近真实多小时工作的 RL 环境。③ **为什么能解决**：前代模型可批量再生/过滤 SFT 轨迹；RL 可把任务难度往 multi-hour 加权；更强 base + 更长 RL 能提升自我验证和长上下文。④ **怎么解决**：4.6 用 Grok 4.5 再生 SFT 轨迹、model-based filter、agentic RL 扩到 kernel 优化/web/CAD；4.7 换更大 base、更长 RL、多小任务 partial credit、原生 Grok Bot harness；model card 写明 human/synthetic rewards 与 RLHF/verifiable/model-based grading 混合。

**xAI Grok 4.8（报道，待官方确认）** · [媒体转述](https://36kr.com/newsflashes/4063807051011206)：① **解决什么问题**：下一代更大模型（1.8T 循环架构）的训练与 RL 效率受通用框架限制。② **问题的价值**：如果 C/C++ 自研栈能缩短 RL 迭代时间，可能成为 xAI 的重要 infra 优势。③ **为什么能解决（报道逻辑）**：从 JAX/SGLang 切换到更底层自研系统，减少抽象开销；循环架构可能改变长序列训练/推理的成本结构。④ **怎么解决（报道）**：1.8T 循环模型完成预训练、进入 RL；SFT 数据清理；用 C/C++ 重写 RL/推理栈，SpaceX 星链工程团队参与；Grok 5 在后。**需等官方技术报告。**

### 25.6 具身 RL Infra：WAM 综述与 RLinf 系列

**WAM 综述（World-Action Models for Robot Learning and Control）** · [arXiv:2609.16074](https://arxiv.org/abs/2609.16074)：① **解决什么问题**：WAM、世界模型、VLA、MBRL、视频生成这些概念被混用；缺少统一的机器人视角分类。② **问题的价值**：给出 WAM 的边界（预测未来 + 生成可执行动作）、五轴 taxonomy、数据/评测/应用地图。③ **为什么能解决**：把「世界预测」与「动作生成」的耦合方式（joint prediction vs inverse dynamics、end-to-end vs dual-system）作为分类主轴，能覆盖已有工作。④ **怎么解决**：定义 WAM；按模型组件/transition 范式/结构/训练管线/数据模态分类；总结操作、导航、自动驾驶的 WAM 与数据集/指标；列出 action alignment、多视角一致性、长程记忆、WM 作为策略学习环境等开放问题。

**RLinf（M2Flow）** · [arXiv:2509.15965](https://arxiv.org/abs/2509.15965) · [文档](https://rlinf.readthedocs.io/en/latest/rst_source/concepts/overview.html)：① **解决什么问题**：RL workflow 的组件高度异构（LLM 推理/训练、reward、agent 工具、物理仿真、机器人），现有系统只有 collocated 或 disaggregated 两种刚性模式，硬件利用率低。② **问题的价值**：同一套逻辑 workflow 可在不同集群/硬件上自动找到高效执行计划；支撑 reasoning、agentic、embodied 三类 RL。③ **为什么能解决**：把「逻辑 flow」与「物理执行」解耦；M2Flow 自动做时间/空间拆解与重组；profiling-guided scheduling 选模式。④ **怎么解决**：Ray 启动 worker；worker 可绑定任意设备（含机器臂）；context switching + elastic pipelining + adaptive communication；推理 HF/SGLang/vLLM，训练 FSDP/Megatron；1–8 GPU collocated、8+ disaggregated、机器人+GPU hybrid。

**RLinf-VLA** · [arXiv:2510.06710](https://arxiv.org/abs/2510.06710)：① **解决什么问题**：VLA RL 的「策略推理 / 仿真器 / 训练」三部分负载不同，collocated 会互相挤显存，disaggregated 又可能让某类资源闲置。② **问题的价值**：让 VLA RL 在多仿真器、多 VLA、多算法之间可组合，并以更高吞吐训练。③ **为什么能解决**：支持 collocated / disaggregated / **hybrid fine-grained pipelining** 三种 GPU 分配，自动选择；统一仿真器/模型/算法接口；动作 chunk 的多粒度优势/价值估计。④ **怎么解决**：把 VLA RL 拆为 generation/simulator/training；细粒度 pipeline 重叠；在 ManiSkill 上 1.61–1.88×，对 SimpleVLA-RL 最高 2.27×；单一模型 130 LIBERO 任务 98.11%、25 ManiSkill 任务 97.66%、6 RoboTwin 任务 84.63%。

**RLinf × WorldLoop（TOPReward 零训练奖励）** · [博客](https://rlinf.readthedocs.io/zh-cn/latest/rst_source/resources/blog/worldloop_topreward.html)：① **解决什么问题**：WoVR 需要任务专用奖励模型（ResNet），换任务就要重训；VLM 奖励又要额外生成/训练。② **问题的价值**：用冻结 Qwen3-VL 的 token 概率直接当 0/1 reward，免训练、可换任务；证明奖励可插拔。③ **为什么能解决**：VLM 对「True」的概率能反映任务是否完成；把 reward/termination 放 env worker 可复用 RLinf 环境接口与 GRPO 逻辑。④ **怎么解决**：OpenVLA-OFT → 8 步动作 → Wan 生成 8 帧 → Qwen3-VL 取「True」概率阈值 0.46；actor/rollout/env 每卡 collocate；8×MI300、128 envs、8,192 样本/step；WM 与 reward 每卡各一份（84–116 GB/192 GB）；仅 env worker 加载 Transformers 4.57.1。

---

## 26. 参考与材料

### 26.1 VLA / WAM（Part I）

- GigaBrain-0.5M*（RAMP）：arXiv 2602.12099（无官方代码）
- VAMPO：arXiv 2603.19370 · [OpenHelix-Team/VAMPO](https://github.com/OpenHelix-Team/VAMPO)
- EVA：arXiv 2603.17808
- CreFlow：arXiv 2605.14274
- WorldVLN：arXiv 2605.15964
- FACT：arXiv 2608.10232 · [Bariona/FACT](https://github.com/Bariona/FACT)
- DreamAvoid：arXiv 2605.11750 · [XianzheFan/DreamAvoid](https://github.com/XianzheFan/DreamAvoid)
- τ0-WM：arXiv 2606.01027 · [sii-research/tau-0-wm](https://github.com/sii-research/tau-0-wm)
- CoachSI：arXiv 2611.25529
- DreamGen（开环反例）：arXiv 2505.12705
- WAM 论文站：/blog/wam-survey/

- 2026-12 新增（完整列表见 §8.10）：RL Token 2604.23073 · GigaBrain-R0 2612.26856 · PIVOT 2612.13002 · DAPC 2612.30083 · Rehearsal 2612.34257 · Scaling RL in World Models 2612.35592 · Robotic Reward-R1 2612.19314 · WEVO 2611.25251 · Native-RUA 2612.28879 · Flow-GRO 2612.30686 · JKO-GRPO 2611.29646 · OVOGO 2611.30477 · ADAPT 2612.13296 · PACE-GRPO 2612.17766 · ReOPD 2612.26675 · MF-OPD 2612.41128 · RoboHarness-RL 2611.32016 · Fast-RUA 2612.06021

---

### 26.2 LLM RL、OpenAI / xAI 与具身 Infra（Part II）

- **MiniMax**：[Forge V1（2026-02-12）](https://www.minimax.cn/blog/forge-scalable-agent-rl) · [Forge V2.0（2026-12-04）](https://www.minimax.cn/blog/forge-v2) · [M4 的 RL 与 MOPD（2026-12-16）](https://www.minimax.cn/blog/m4-rl-mopd) · [MiniMax-M1, arXiv:2506.13585](https://arxiv.org/abs/2506.13585) · [MiniMax-M2 Series, arXiv:2605.26494](https://arxiv.org/abs/2605.26494)
- **DeepSeek**：[DeepSeek-V3.2, arXiv:2512.02556](https://arxiv.org/abs/2512.02556) · [DeepSeek-V4, arXiv:2606.19348](https://arxiv.org/abs/2606.19348) · [DSec, arXiv:2609.22978](https://arxiv.org/abs/2609.22978)
- **Qwen**：[Qwen3, arXiv:2505.09388](https://arxiv.org/abs/2505.09388) · [Qwen3.5: Towards Native Multimodal Agents](https://www.alibabacloud.com/blog/qwen3-5-towards-native-multimodal-agents_602894) · [NVIDIA: TensorRT LLM for RL — MLPerf v6.1 Qwen3.5 397B GRPO](https://developer.nvidia.com/blog/nvidia-tensorrt-llm-delivers-fastest-mlperf-v6-1-rl-training-on-nvidia-vera-rubin/)
- **Kimi**：[Kimi K2.5, arXiv:2602.02276](https://arxiv.org/abs/2602.02276) · [Kimi K2, arXiv:2507.20534](https://arxiv.org/abs/2507.20534)
- **ByteDance Seed**：[Seed1.5-Thinking, arXiv:2504.13914](https://arxiv.org/abs/2504.13914) · [DAPO, arXiv:2503.14476](https://arxiv.org/abs/2503.14476) · [VAPO, arXiv:2504.05118](https://arxiv.org/abs/2504.05118) · [HybridFlow, arXiv:2409.19256](https://arxiv.org/abs/2409.19256) · [Seed1.8 model card, arXiv:2603.20633](https://arxiv.org/abs/2603.20633) · Seed2.0 model card, arXiv:2607.00248
- **开源/系统**：[AReaL, arXiv:2505.24298](https://arxiv.org/abs/2505.24298) · [PipelineRL, arXiv:2509.19128](https://arxiv.org/abs/2509.19128) · [OpenRLHF, arXiv:2405.11143](https://arxiv.org/abs/2405.11143) · [ProRL Agent, arXiv:2603.18815](https://arxiv.org/abs/2603.18815)
- **2026 新论文**：[CIS, arXiv:2609.32444](https://arxiv.org/abs/2609.32444) · [IsoExec, arXiv:2612.27534](https://arxiv.org/abs/2612.27534) · [COPC, arXiv:2610.09597](https://arxiv.org/abs/2610.09597) · [Rollout Efficiency 综述, arXiv:2609.25463](https://arxiv.org/abs/2609.25463)
- **Google（L1，只取标题/摘要）**：[TPU bitwise-zero train–inference mismatch](https://developers.googleblog.com/en/unlocking-stable-on-policy-rl-on-tpu-with-bitwise-zero-traininference-mismatch) · [Scaling Agent Substrate on GKE: 1M RL sandboxes in 28s](https://cloud.google.com/blog/topics/ai-infrastructure/scaling-agent-substrate-on-gke-1m-rl-sandboxes-in-28s)
- **本地底稿**：`G:\ticket\auto_docs\rl_infra_2026_12\`（sources/ 下为本次抓取的 HTML/TXT 原文；`README.md` 记录来源与数字核对）。

### 26.3 本轮新增：OpenAI、xAI 与具身 WM-RL Infra

**OpenAI（官方为主）**

- [OpenAI Five（2018 博客）](https://openai.com/index/openai-five/) · [Dota 2 with Large Scale Deep Reinforcement Learning（论文）](https://arxiv.org/abs/1912.06680) · [Learning Dexterity（Dactyl / Rapid）](https://openai.com/index/learning-dexterity/) · [Solving Rubik's Cube（ADR）](https://openai.com/index/solving-rubiks-cube/)
- [InstructGPT / Instruction following](https://openai.com/index/instruction-following/) · [InstructGPT 论文，arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
- [Learning to Reason with LLMs（o1）](https://openai.com/index/learning-to-reason-with-llms/) · [o1 System Card，arXiv:2412.16720](https://arxiv.org/abs/2412.16720)
- [Introducing GPT-5](https://openai.com/index/introducing-gpt-5/) · [GPT-5 System Card，arXiv:2601.03267](https://arxiv.org/abs/2601.03267) · [GPT-6 Astra](https://openai.com/index/gpt-6-astra/) · [GPT-6 Astra System Card](https://deploymentsafety.openai.com/gpt-6-astra/gpt-6-astra.pdf)
- [Advancing computer use with Ironclad](https://openai.com/index/advancing-computer-use-with-ironclad/) · [Securing our frontier model training environment](https://openai.com/index/securing-our-frontier-model-training-environment/) · [An update on OpenAI's approach to safety cases](https://openai.com/index/openai-safety-cases-update/)

**xAI / SpaceXSI**

> 说明：x.ai 在本机直连超时，正文通过 SpaceXSI 镜像（spacexsi.com）读取；以下链接指向官方原页。Grok 4.8 的「1.8T 循环模型、RL 阶段、C/C++ 重写栈」来自媒体转述马斯克的 X 发言，未见官方技术报告，按 L1 处理。

- [Grok 3](https://x.ai/news/grok-3) · [Grok 4](https://x.ai/news/grok-4) · [Grok 4.1](https://x.ai/news/grok-4-1) · [Grok 4 Fast](https://x.ai/news/grok-4-fast)
- [Grok 4.5](https://x.ai/news/grok-4-5) · [Grok 4.6](https://x.ai/news/grok-4-6) · [Grok 4.7](https://x.ai/news/grok-4-7) · [Grok 4.7 Model Card](https://x.ai/safety/model-cards/grok-4-7) · [Grok Code Fast 1](https://x.ai/news/grok-code-fast-1)
- 报道（L1）：[36氪：SpaceX SI 团队重写 Grok RL/推理软件栈，替代 JAX/SGLang](https://36kr.com/newsflashes/4063807051011206) · [Yahoo Tech：Grok 4.8 预训练完成、RL 仍在进行](https://tech.yahoo.com/ai/claude/articles/elon-musk-calls-claude-opus-194602034.html) · [网易：Grok 4.8 转向 1.8T 循环模型、RL 进行中](https://www.163.com/dy/article/LF018K0L0511B8LM.html)

**具身 WM-RL / Infra**

- [World-Action Models for Robot Learning and Control: A Survey，arXiv:2609.16074](https://arxiv.org/abs/2609.16074)
- [WoVR，arXiv:2602.13977](https://arxiv.org/abs/2602.13977) · [World-VLA-Loop，arXiv:2602.06508](https://arxiv.org/abs/2602.06508) · [Scaling RL in World Models，arXiv:2612.35592](https://arxiv.org/abs/2612.35592)
- [RLinf，arXiv:2509.15965](https://arxiv.org/abs/2509.15965) · [RLinf-VLA，arXiv:2510.06710](https://arxiv.org/abs/2510.06710) · [RLinf 架构总览](https://rlinf.readthedocs.io/en/latest/rst_source/concepts/overview.html) · [RLinf v0.4 Release Notes](https://rlinf.readthedocs.io/en/latest/rst_source/resources/release_v0.4.html)
- [RLinf × WorldLoop：零训练 VLM 奖励扩展 WoVR](https://rlinf.readthedocs.io/zh-cn/latest/rst_source/resources/blog/worldloop_topreward.html) · [RLinf × MUSA：在 Moore Threads S5000 上复现 WoVR](https://rlinf.readthedocs.io/en/latest/rst_source/resources/blog/musa_wovr.html)

---

## 27. 缩写表（最后附录，供查询）

> 正文中的缩写在其第一次出现时给出全称；本表只作末尾速查。方法名、模型名和产品名（如 GigaBrain、Forge、DSpark、AFlow、Tree-MSA、DMD 等）不逐一展开；FP4/FP8/FP32 等数值格式按位宽列出。

### 27.1 任务 / 模型

| 缩写 | 英文全称 | 中文 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉-语言-动作 |
| WAM | World-Action Model | 世界-动作模型 |
| LLM | Large Language Model | 大语言模型 |
| VLM | Vision-Language Model | 视觉-语言模型 |
| SFT | Supervised Fine-Tuning | 监督微调 |
| RL | Reinforcement Learning | 强化学习 |
| IDM | Inverse Dynamics Model | 逆动力学模型 |
| LTL | Linear Temporal Logic | 线性时序逻辑 |
| NLL | Negative Log-Likelihood | 负对数似然 |
| LoRA | Low-Rank Adaptation | 低秩适配 |
| OOD | Out-of-Distribution | 分布外 |
| RLHF | Reinforcement Learning from Human Feedback | 基于人类反馈的强化学习 |
| DPO | Direct Preference Optimization | 直接偏好优化 |
| VAE | Variational Autoencoder | 变分自编码器 |
| LSTM | Long Short-Term Memory | 长短期记忆网络 |

### 27.2 算法 / 训练

| 缩写 | 英文全称 | 中文 |
|---|---|---|
| GRPO | Group Relative Policy Optimization | 组相对策略优化 |
| PPO | Proximal Policy Optimization | 近端策略优化 |
| GAE | Generalized Advantage Estimation | 广义优势估计 |
| KL | Kullback–Leibler divergence | KL 散度 |
| CISPO | Clipped Importance Sampling Policy Optimization | 裁剪重要性采样策略优化 |
| DAPO | Decoupled Clip and Dynamic sAmpling Policy Optimization | 解耦裁剪与动态采样策略优化 |
| VAPO | Value-based Augmented Proximal Policy Optimization | 基于价值的增强近端策略优化 |
| OPD | On-Policy Distillation | 在策略蒸馏 |
| MOPD | Multi-Teacher On-Policy Distillation | 多教师在策略蒸馏 |
| GRM | Generative Reward Model | 生成式奖励模型 |
| QAT | Quantization-Aware Training | 量化感知训练 |
| FP4 / FP8 / FP32 | 4 / 8 / 32-bit floating point | 4 / 8 / 32 位浮点 |
| MoE | Mixture-of-Experts | 混合专家 |
| MBRL | Model-Based Reinforcement Learning | 基于模型的强化学习 |
| RLVR | Reinforcement Learning with Verifiable Rewards | 可验证奖励的强化学习 |
| SDE | Stochastic Differential Equation | 随机微分方程 |
| CPT | Continual Pre-Training | 持续预训练 |
| ADR | Automatic Domain Randomization | 自动域随机化 |
| DAG | Directed Acyclic Graph | 有向无环图 |
| VPM | Video Prediction Model | 视频预测模型 |
| FFN | Feed-Forward Network | 前馈网络 |

### 27.3 Infra / 并行

| 缩写 | 英文全称 | 中文 |
|---|---|---|
| Infra | Infrastructure | 基础设施 |
| KV | Key-Value cache | 键值缓存 |
| MTP | Multi-Token Prediction | 多 token 预测 |
| DMD | Distribution Matching Distillation | 分布匹配蒸馏 |
| EPLB | Expert Parallelism Load Balancing | 专家并行负载均衡 |
| RAR | Rollout Anchor Replay | rollout 锚点回放 |
| WAL | Write-Ahead Log | 预写日志 |
| DSec | DeepSeek Elastic Compute | DeepSeek 弹性计算 |
| FSDP | Fully Sharded Data Parallel | 全分片数据并行 |
| ZeRO | Zero Redundancy Optimizer | 零冗余优化器 |
| TP / PP / EP / CP / DP | Tensor / Pipeline / Expert / Context / Data Parallelism | 张量 / 流水线 / 专家 / 上下文 / 数据并行 |
| P/D | Prefill / Decode | 预填充 / 解码 |
| MLP | Multi-Layer Perceptron | 多层感知机 |
| FIFO | First-In-First-Out | 先进先出 |
| SRS | Streaming Rollout System | 流式 rollout 系统 |
| SPMD | Single Program, Multiple Data | 单程序多数据 |
| HBM | High Bandwidth Memory | 高带宽内存 |
| RDMA | Remote Direct Memory Access | 远程直接内存访问 |
| EROFS | Enhanced Read-Only File System | 增强只读文件系统 |
| WBC | Whole-Body Control | 全身控制 |
| HIL / AIL | Human-in-the-Loop / AI-in-the-Loop | 人在回路 / 模型在回路 |
| RTC | Real-Time Chunking / Real-Time Control | 实时分块 / 实时控制 |
| EAL | Expected Acceptance Length | 期望接受长度 |
| UTD | Update-To-Data ratio | 更新 / 数据比 |
