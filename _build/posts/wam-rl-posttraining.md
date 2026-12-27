---
title: "从 SFT 到闭环：VLA 与 WAM 的 RL 后训练怎么做（实现版）"
title_en: "From SFT to Closed Loop: RL Post-training for VLA and WAM (Implementation Notes)"
summary: "按「输入输出物理意义 → 变量表 → 逐步骤注释 → 公式及物理意义」重写 RL 后训练：GigaBrain RAMP、VAMPO、EVA、CreFlow、WorldVLN，以及六类闭环实现的官方代码级拆解（FACT / DreamAvoid / τ0-WM 为仓库源码）。2026-12-27 更新 §8：最新 RL 训练在 VLA / Robotics（RL Token / GigaBrain-R0 / PIVOT / DAPC / Rehearsal / Scaling WM-RL / Reward-R1 / WEVO / Native-RUA，9 篇新 wiki）。"
summary_en: "RL post-training rewritten with physically-grounded inputs/outputs, variable tables, step-by-step comments, and formula semantics. Covers GigaBrain RAMP, VAMPO, EVA, CreFlow, WorldVLN and six closed-loop implementations. Updated 2026-12-27 (section 8): latest RL training for VLA / robotics — RL Token, GigaBrain-R0, PIVOT/TRFO, DAPC, Rehearsal, Scaling WM-RL, Reward-R1, WEVO, Native-RUA (9 new wiki pages)."
tags: ["RL", "后训练", "闭环训练", "VLA", "WAM", "代码"]
tags_en: ["RL", "Post-training", "Closed-loop", "VLA", "WAM", "Code"]
toc: "true"
---

> 阅读约定：每段代码前有 **输入/输出（物理意义）** 与 **变量表**；代码内用 `① ② ③` 标步骤，每步带「物理：…」注释；用到公式时给出公式 + 公式的物理意义。`[论文 §X]`=小节，`[代码 path]`=官方仓库文件；无源码的标「依论文重建」。

---

> **2026-12-27 更新**：新增 §8「最新 RL 训练在 VLA / Robotics」，并新增 9 篇 2026-12 的 wiki 精读：[RL Token 家族](/blog/method-wiki/rl-token.html)、[GigaBrain-R0](/blog/method-wiki/gigabrain-r0.html)、[PIVOT / TRFO](/blog/method-wiki/pivot.html)、[DAPC](/blog/method-wiki/dapc.html)、[Rehearsal](/blog/method-wiki/rehearsal.html)、[Scaling WM-RL](/blog/method-wiki/scale-wm-rl.html)、[Robotic Reward-R1](/blog/method-wiki/reward-r1.html)、[WEVO](/blog/method-wiki/wevo.html)、[Native-RUA](/blog/method-wiki/native-rua.html)。 本页已启用**侧边目录**（窄屏折叠在文首）；每篇 wiki 新增「30 秒速览」与「实现规格（复现清单）」表格。

## 0. TL;DR

- VLA/WAM 的 SFT 有四个硬伤：**分布漂移**、**长程复合误差**、**执行性 gap**、**指令接地差**。RL 后训练针对它们，而不是「再多采点数据」。
- 奖励几乎不直接来自真机执行，而是五种代理：**世界模型价值 / IDM 动作平滑 / LTL 逻辑验证 / 专家潜距离 / 稀疏 episode 成功**。
- 算法两大族：**GRPO**（组归一化优势，无 critic）与 **KL-RL 闭式解 → 加权 NLL**（advantage-conditioned）。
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
| 出处 | 论文 §3.2.1–3.2.2（Eq.2/3/5/6/7/8）；**无官方代码，依论文重建**；谱系：RLHF/DPO → RECAP（特例）。 |
| 优势与代价 | 优势：离线日志可用、无 critic；代价：依赖价值精度，β/γ/n/ε/α 未给。 |

**变量表**

| 变量 | 形状 | 物理意义 |
|---|---|---|
| `o_t` | `[3,H,W]` | t 时刻主视角 RGB |
| `p_t` | `[d]` | 本体（关节角/夹爪） |
| `a_t` | `[H_a,d_a]` | 动作块（H_a 步，d_a 维） |
| `l` | token ids | 语言指令 |
| `success` | bool | episode 是否成功（遥操作日志） |
| `z_t` | `[H′,W′,C′]` | 当前帧 VAE 时空潜 |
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

**输入 / 输出（物理）**：输入=专家视频（SVD VAE 潜 `[B,F,C,H,W]`）+ SFT 后的视频预测器 VPM；输出=后训练 VPM（动作侧冻结）。

**变量表**

| 变量 | 形状 | 物理意义 |
|---|---|---|
| `z0` | `[B,F,C,H,W]` | 初始噪声（F 帧未来） |
| `traj` | `[G,B,F,C,H,W]` | G 条「想象出的未来」 |
| `logp` | `[B,C]` | 首步 SDE 的对数概率（策略梯度用） |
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

**输入 / 输出（物理）**：输入=生成视频 + 冻结 IDM；输出=生成器 LoRA 的梯度。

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
| Eq.(2) | `p(o',v\|o,l,a)` | 给动作，预测它会带来的画面与进度 |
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

**实现细节**：Wan2.2-5B 初始化；动作 FFN `2e-4`、骨干 `2e-5`；`H=48`；未来帧偏移 `[0,H/4,H/2,3H/4,H]`；20 步 flow-Euler。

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

**输入 / 输出（物理）**：输入=冻结 VLM、成功轨迹、原任务指令；输出=带「下一步该做什么」标签的轨迹。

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
| 5 | RL 教师 → on-policy 蒸馏 | 稀疏奖励的 RL 与稠密的教师信号动态混合；小模型反超教师 | ReOPD 1B 学生超 4B 教师、推理快 2.1×；MF-OPD +19.3%（仿真）/ +36.7%（真机） |
| 6 | Agentic / 偏好 / 探索 | 动作从 action chunk 变成「可执行代码 + 执行回执」；偏好树与结构化探索补数据效率 | Native-RUA RoboDojo 51.3%；ADAPT 分支成功率造偏好；PACE-GRPO 三轴扰动 |

### 8.2 精读 9 篇：速查表

| 工作（点名字进 wiki） | 一句话做法 | 关键数字 |
|---|---|---|
| [**RL Token**（04-24 / 2604.23073；12 月家族 Sight-RLT 2612.07033、ARISE 2612.05720）](https://lidongyv.github.io/blog/method-wiki/rl-token.html) | 冻结 π0.6；encoder-decoder 重建瓶颈学 `[rl]` token；小 actor-critic 在 C=10 chunk 上局部修 VLA 动作 | 关键段速度最高 3×；全任务成功率 +40%（screw）/ +60%（zip tie）；去 token → 吞吐 −50% |
| [**GigaBrain-R0**（12-16 / 2612.26856）](https://lidongyv.github.io/blog/method-wiki/gigabrain-r0.html) | 冻结 VLA + 进度分支；进度特征 z_t 喂 actor/critic；冻结 gate 选残差块；HIL 或固定 GPT-6 Astra 的 AIL | 5 任务均值 98.0%（N=10）；首次 10 连成功 27–49 episodes；RTC 消融 80→98% |
| [**PIVOT / TRFO**（12-08 / 2612.13002）](https://lidongyv.github.io/blog/method-wiki/pivot.html) | 示教 + 纠正 + 自主 rollout → 512-bin 分布式价值 → 带符号优势流匹配：正优势加权模仿，负优势信任域拒斥 | Zip Tie 49→86%、Paper Box 60→82%、Sachet 32→76%、Laundry 56.2→70.9 items/h |
| [**DAPC**（12-18 / 2612.30083）](https://lidongyv.github.io/blog/method-wiki/dapc.html) | 一个 chunk 优势分给 K 个去噪步：Static `(τ+1)/K`；Learned 用去噪 critic 的 τ-Bellman 残差 | π0 / LIBERO；Object 上 Learned 98.2–99.0% vs Static 77.8%；Long 82.2% vs 74.6% |
| [**Rehearsal / Saros / RIMPO**（12-21 / 2612.34257）](https://lidongyv.github.io/blog/method-wiki/rehearsal.html) | 5,000h 多本体视频世界模型；rubric 给短想象分支打分；critic 只当起点 baseline，做 clipped PPO | RoboCasa 39.4→59.7；RoboDojo 9.3→14.1；2,000h 经验 62.3→87.4%（200 任务）；94.2% 扩展效率 |
| [**Scaling RL in World Models**（12-21 / 2612.35592 v2 12-23）](https://lidongyv.github.io/blog/method-wiki/scale-wm-rl.html) | Omni 世界模型 + agent 自动造 1,024 任务 / 16,384 场景 + 自回归 MoE VLA 的 PPO | 228 未见真机任务 41.58→70.70%；WM 与真机 r=0.99；insertion r=−0.651 |
| [**Robotic Reward-R1**（12-11 / 2612.19314 v2 12-16）](https://lidongyv.github.io/blog/method-wiki/reward-r1.html) | Qwen3-VL 8B：SFT 预热 + GRPO（G=8）→ 先 CoT 再 5 级进度分 | RoboArena MAE .992→.694；零样本成功检测 87.5/93.8/71.9%；clip 33 帧@512px 召回 83% |
| [**WEVO**（11-18 / 2611.25251）](https://lidongyv.github.io/blog/method-wiki/wevo.html) | 人形全身 VLA：GR00T N1.7 + SONIC–MuJoCo WBC + DreamDojo 视频 WM；SARM 进度增量奖励；DICE-RL | 真机 23.3→75.0%；Real RL 48.3%；Sim RL 10.0%；DICE-RL vs AWR 75.0 vs 71.7 |
| [**Native-RUA**（12-17 / 2612.28879）](https://lidongyv.github.io/blog/method-wiki/native-rua.html) | Qwen3.5-9B 写可执行 Python 子目标（2D→标定 3D 锚→原语→回执）；CPT→SFT→多轮在线 GRPO + 巩固 SFT | RoboDojo 51.3%；RoboTwin 2.0 随机化 55.6%；LIBERO 三套平均 84.4%；官方仓库 |

### 8.3 实现规格对照：复现先看这张表

| 方法 | 基座 / 训练对象 | 数据（论文给的） | 核心损失 / 优化 | 关键超参（论文给的） | 代码 |
|---|---|---|---|---|---|
| RL Token | π0.6 冻结；只训小 actor-critic（+ 离线 `[rl]` token） | 每任务 1–10h 示教；400–1,000 episodes / 15min–5h 在线 | TD3 式 off-policy actor-critic：`−Q+β‖a−ã‖²`；50% reference dropout；2 个 Q 集成 | C=10；UTD=5；2 critic/actor 更新；stride 2（≈25 样本/秒）；2 层 MLP 256 / 3 层 512 | 未公开 |
| GigaBrain-R0 | GigaBrain-0.7 冻结 + 冻结进度头；只训残差 actor + twin critics | 成功示教（量未给）；在线 warmup | RTC 流匹配离线；在线 TD3 风格：多步回报 + 用基础 VLA 命令窗 bootstrap；gate=0 不回传 actor | 256 进度 bin；门控 c_t∈{0,1}；H_a、γ、n、λ 未给；N=10/任务 | 仓库 404 |
| PIVOT / TRFO | π0.5；value = 共享 prefix KV 的 Gemma decoder + e_V；只训 value + action expert | 每任务 353–842 episodes / 5.2–8.6h | 502-bin 类别 CE + 两 bin 投影；TRFO：`sg(w)·ℓ_θ`，正 `w=Â`，负 `w=Â·max(0,1−ℓ_θ/(ηℓ_ref+ε))` | H=40；γ=.998；η=1.1；α=.2；b∈[−5,5]；K=512；Polyak .005；UTD≈1@30Hz；σ=15；lr 2.5e-5；约 40k 步/轮 | 无 |
| DAPC | π0（SFT）；去噪 critic + temporal value head | LIBERO（32 env；固定 reset 池） | 逐步 PPO：`ρ_τ=exp(ℓ_θ,τ−ℓ_p,τ)`，`β_τ=exp(ℓ_p,τ−ℓ_b,τ)`；信用 `c_τ=w_τA` 或 `αA+(1−α)(y_τ−V_τ)` | K=4；chunk 5；batch 2048（micro 64）；2 rollout epochs × 4 PPO epochs × 400 更新；lr 5e-6/1e-4；PPO ε=.2；γ=.99；λ=.95 | 无 |
| Rehearsal / RIMPO | Wan2.2-TI2V-5B → Saros；VLM rubric 判官；VLA 策略 | CPT 5,000h；评测 RoboCasa 2,500 / RoboDojo 4,200 轨迹；规模化 2,000h / 200 真机任务 | rubric 适用掩码加权平均当分支 return；A_σ=R_σ−V_ψ(x_{σ,0})；branch 内共享 A；Flow-GRPO 似然比的 clipped PPO | 短分支长度、ε、lr、batch、critic 结构**未给**；SGLang 服务 WM+reward | 无 |
| Scaling WM-RL | Omni 统一多模态 WM（冻结）；MoE VLM → 自回归 VLA | WM：Mecka 2,613h + UMI 4,417h（成功+失败）+ 真机 2,525h；RL：1,024 任务 / 16,384 场景 | 离散 return bins 的 CE + 标量读出；GAE(γ=.994, λ=.95)；token 级 PPO：`min(ρÂ, clip(ρ)Â)`，只在实际执行动作 token | rollout 256→16,384 轨迹/轮；horizon 16 交互×4 动作；policy lr 2e-6，value 1e-5；ε=.2；WM 17,000 步 + DMD 25→4 步 | 无 |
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

### 8.7 主线 D：奖励与信用——从「套件内分类器」到「可迁移裁判」

- **Robotic Reward-R1**：GRPO 的奖励只是「answer 分是否等于标注」（Eq.2），组内全对/全错无梯度；CoT 消融：512px/33 帧下关 CoT 准确率 87.5→75.0、recall 不变。接进 WoVR（RLinf，Wan2.2 视频 WM + OpenVLA-OFT）做策略优化：20 步 ×2 seeds，最终 60.0% vs 套件内分类器 60.3%（base 58.8%）——**持平，且想象成功率比仿真涨得多**，再次说明「优化奖励 ≠ 优化任务」。
- **Rehearsal rubric**：任务准则（sub-skill 进展/效果）+ 质量准则（对齐、稳定、平滑）；准则「是否适用」由上下文条件决定，不适用不罚；权重跨分支固定；生成有 rubric agent + 验证 agent + 人审。
- **VLM judge 防 reward hacking（2612.33811）**：oracle judge 下小惩罚就能压制 hacking；让 VLM 输出分数（非二值）+ 给上下文和工具；用 frontier judge 的判决训小任务专用 judge，成本 <1/100。
- **ESC（2612.09598）**：把可验证的中间里程碑在完成时刻给奖励，对失败轨迹的「部分成功」也给信用；LIBERO-Long π0.5 +6.8%、RoboTwin 2.0 平均 +6.0%。
- **ReFocus（2611.32639）**：把任务拆成 DAG 的子任务、用 DAG progress reward 诊断瓶颈；在瓶颈段开「自适应练习窗」做局部 RL；LIBERO-Long 97.8%、RoboCasa365 51.3%（π0.5: 90.6 / 39.3）；真机 BreadBaker 95% vs 30%。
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

## 9. 参考（旧 + 新增 2026-12）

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
