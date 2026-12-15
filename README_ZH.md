# StructRank-BO（中文说明）

**面向极低样本蛋白质定向进化的 3D 结构引导多先验排序一致贝叶斯优化框架**

> 专为高成本、低通量湿实验（**≤ 10 轮、总样本 ≤ 100**，主协议 N<sub>0</sub> = 8 + 8 × 8 = 72 个突变体）打造的结构+序列多模态主动学习优化框架。在 10 个真实湿实验适应度景观（629,825 个突变体：7 个 Caltech SSMuLA 组合库 + 3 个 ProteinGym 全长多突变 DMS）上与原版及多模态增强版 `TobitGE-BO`、`StdGP-UCB`、`RankMLP`、`AdaLead` 等 15 个基线同台公平对标，并同时提供极强竞争力的 **零 GPU (`Geo+Seq`)** 模式。
>
> *English documentation: [`README.md`](README.md)*

<p align="center">
  <img src="results/figures/fig0_workflow_overview.png" width="100%" alt="StructRank-BO 系统框架总览"/>
</p>

---

## 与 `TobitGE-BO` 的核心区分度

| 对比维度 | `TobitGE-BO`（参考对标基线） | **`StructRank-BO`（本项目）** |
| :--- | :--- | :--- |
| **目标通量设定** | 中高通量（N<sub>0</sub> = 32 + 4 × 32 = 160） | **极低样本小批量（≤ 10 轮、N ≤ 100，主协议 N<sub>0</sub> = 8 + 8 × 8 = 72）** |
| **模态与物理先验** | 单模态纯序列（ESM-2 650M + Georgiev） | **3D 结构 + 序列三路多模态**：ESM-2 (650M) + 纯 PyTorch **ProteinMPNN (`v_48_020`) 与精确 3D 成对上位性张量 <i>J</i><sup>MPNN</sup><sub>pq</sub>** + PDB 3D C<sub>β</sub> 接触与埋藏物理（附零 GPU `Geo+Seq` 模式） |
| **上位性与测定似然** | 参数化 Box-Cox-Tanh 扭曲 + Tobit 左右删失似然 | **零扭曲参数的 60/40 分层 ESS 头部加权排序一致 GP**（对任意单调全局上位性 <i>g(y)</i> 与逐轮非线性漂移 <i>g<sub>r</sub>(y)</i> 实现浮点 `0.0` 严格数学不变性） |
| **先验融合机制** | 固定线性均值 m(x) = β<sub>0</sub> + β<sub>1</sub> z̃<sub>ESM2</sub> | **零点无壁垒非负 ARD 门控（μ<sub>0,m</sub> = a<sub>m</sub>², τ<sub>m</sub> = b<sub>m</sub>²）+ 上尾 Softplus 协方差**（杜绝 N = 8 共线符号翻转和致死区方差爆炸，自动将负迁移先验如 `T7` 上的 ESM-2 收缩至精确 `0.000`） |
| **上位性核结构** | 线性主效应 + 各向同性欧氏 Matérn-5/2 核 | **3D 接触图调制上位性核 <i>K</i><sub>contact</sub>(<i>A</i><sub>pq</sub>(σ<sub>d</sub>))** + 加性零点 ARD 模态残差核（严格嵌套 `Geo+Seq` 子模型，可反演 3D 关键上位性残基对） |
| **批量采集策略** | 静态 β 的 `GP-BUCB-PE` | **剩余预算感知信息导向 `k-DPP`（`H-IDPP`）**：槽位 0 锁定纯利用锚点，槽位 1…B−1 通过 `O(B²M)` 增量 Cholesky 条件行列式比与随轮衰减 (β<sub>t</sub>, γ<sub>t</sub>) 实现质量-多样性联合最优 |

---

## 核心实验结果速览（3,633 次真实湿实验闭环战役）

1. **9 蛋白统一极低样本主榜（Suite 1 + Suite 2，共 1,440 次战役，N = 72）**：
   - **`StructRank-BO (Multimodal)` 全面排名总榜第 1**：Grand Max **`0.6554`**、Grand Top-10 **`0.4362`**、Grand Hit-80% **`35.6%`**，显著超越原版 `TobitGE-BO (ESM-2)`（`0.6123` Max / `0.3813` Top-10，p = 0.0086）、多模态增强版 `TobitGE-BO (Multimodal)`（`0.6093` / `0.4236` / `25.6%` Hit-80%）、`StdGP-UCB (Multimodal)`（`0.6017` / `0.4159` / `17.8%` Hit-80%）、`RankMLP`、`AdaLead` 等全部基线。
   - **零 GPU 冠军 `StructRank-BO (Geo+Seq)`**：仅凭 3D PDB 几何与序列编码即达到 Grand Max **`0.6246`**、Grand Top-10 **`0.4197`**、全长 ProteinGym Hit-80% **`60.0%`**，在无 GPU 条件下反超 GPU 版的 `TobitGE-BO (ESM-2)` 与 `StdGP-UCB (Multimodal)`。
2. **多轮湿实验测定压力测试（Suite 3，共 1,280 次战役，4 种恶劣测定环境）**：
   - 在**逐轮非线性单调漂移**、**LOD=0.05 + 上限=0.35 双向删失**、**10% 重尾离群值 + 15% 异方差噪声**以及**全复合压力**下，`StructRank-BO (Within-Round)`（Max `0.6675` / Top-10 `0.5260`）与 `StructRank-BO (Multimodal)`（Max `0.6572` / Top-10 `0.5165` / **Hit-80% `48.4%`**）包揽总榜前两名，达标率领先 `TobitGE-BO (Multimodal)`（`29.7%`）与 `TobitGE-BO (ESM-2)`（`26.6%`，p = 0.0018）约 **+19~22 个百分点**。
3. **九阶段受控消融与 3D 生物物理机理验证（Suite 4）**：
   - Top-10 指标沿 `StdGP (Seq)` (`0.2989`) → `+ RankGP` (`0.3321`) → `+ 3D Contact Kernel` (`0.3420`) → `+ H-IDPP + Geo` (`0.4083`) → `+ Multimodal Equal` (`0.4591`) → **`Full StructRank-BO` (`0.4803`, Max `0.6322`)** 单调跃升。
   - 仅从 64 个样本即自主学习到各蛋白主导模态（`T7` 上将反相关 `ESM-2` 权重自动关断至 `0.000`；`avGFP` 主导 3D ProteinMPNN `0.574`；`TrpB4` 主导序列 ESM-2 `0.416`），并精准反演出已知 3D 上位性核心边（`GB1 G41–V54` 4.7 Å、`TrpB4 V227–S228` 5.9 Å）。
4. **全档极低样本预算扫描（Suite 5，N ∈ {44, 56, 72, 82, 96}，600 次战役）与理论数值审计**：
   - 在 44–96 样本、7–10 轮的全部极小预算下稳定领先（N = 82 10 轮领先 `TobitGE (Multimodal)` `+0.0812` Top-10；N = 96 达标率 Hit-80% 达 `50.0%`，为其两倍）。
   - 三次幂、指数、对数、Sigmoid 强单调扭曲下预测差异严格为 **`0.0`**（float64 精度）；单核拟合仅需 `0.18s–0.34s`（6–9 步阻尼牛顿收敛）。

<p align="center">
  <img src="results/figures/fig3_grand_unified_summary.png" width="96%" alt="9 蛋白极低样本综合基准对比"/>
</p>
<p align="center">
  <img src="results/figures/fig5_wetlab_stress_tests.png" width="94%" alt="多轮湿实验恶劣工况压力测试"/>
</p>

---

## 快速复现与湿实验命令行使用

```bash
pip install -r requirements.txt
pip install -e . --no-deps

# 运行全部 11 项数学定理、不变性与端到端单元测试
pytest -v tests/

# 一键完整复现（下载数据与 3D PDB -> GPU 提取多模态特征 -> 5 大基准套件 -> 8 张 300 DPI 图表）
python scripts/run_all.py --workers 8 --n_seeds 10

# 湿实验推荐工具：导入你自己的多轮实验表格，直接输出下一轮 B=8 推荐突变体及 ARD 模态权重
python scripts/recommend_next_round.py --dataset GB1 --observed_csv my_rounds.csv --batch_size 8
```

详细数学证明、完整表格与图表请参阅 [`docs/technical_report.md`](docs/technical_report.md) 与 [`README.md`](README.md)。
