# STS2 Fool A10 — Pure-RL & Search Engineering (`v0.114.0`, Format-29)

面向 **《杀戮尖塔 2》（Slay the Spire 2, Beta `v0.114.0`）** 角色 **愚者（The Fool）进阶 10（A10）** 的纯自博弈强化学习（100% No-SL，零手写牌组/怪物/血量启发式规则）与测试时树搜索工程仓库。

基于上游 [AlphaDefect](https://github.com/QiyueChen/AlphaDefect)（MIT License）的实体 Transformer 架构（`obs_format=29`、双遍回灌 `recycle`、非对称特权 Critic、`Muon + Adam + EMA`）与原版无头引擎 `Sts2Headless.dll`，通过大批量去里程碑续训（DR #271）、三幕 Boss 课程、纯主线宽跨度策略池蒸馏（DR #273）及多价值头集成，在统一严格作者口径下将愚者 A10 盲测通关率从 **`29.0%` 提升至 `50.0%`（跨 400 颗独立盲测种子稳定 `48.5%`）**，纯无搜索贪心胜率翻倍至 **`42.0%–47.5%`**。

---

## 核心盲测战绩（统一作者口径）

> 统一评测控制：`obs_format=29 / FP32 / TF32=OFF / strip_priv=True / loop_cut=True / stall_turns=20 / route_summary=True`（100% No-SL，零引擎报错）。

### 1. `Fresh-200` 盲测集（`seeds/fresh_200_seeds.json`，200 颗独立种子）

| 模型 | 推理模式 | 胜场 / 200 | 胜率（95% Wilson CI） | 相对旧基线 `R1` | 均层 | Act 1/2/3 阵亡 |
|---|---|---:|---:|---|---:|---|
| `r1_incumbent` | Greedy (`sims=0`) | 42/200 | 21.0% (`15.9–27.2%`) | 基线 | — | — |
| `r1_incumbent` | Boss,Elite `32-sim` | 58/200 | 29.0% (`23.1–35.6%`) | 基线 | — | — |
| `soup_s3_postramp` | Greedy (`sims=0`) | **87/200** | **43.5%** (`36.8–50.4%`) | **`+22.5 pp`** | — | — |
| `student_s4_dr273_pure16` | Greedy (`sims=0`) | **86/200** | **43.0%** (`36.3–49.9%`) | **`+22.0 pp`** | 43.17 | — |
| `student_s3_dr273_pool16` | Boss,Elite `32-sim`（单网） | **98/200** | **49.0%** (`42.2–55.9%`) | **`+20.0 pp`** | 43.70 | `20 / 18 / 64` |
| 🏆 **`s3_pool16_vens`** | Boss,Elite `32-sim` + 4 Stage-3 EMA 价值头 | **100/200** | **50.0%** (`43.1–56.9%`) | **`+21.0 pp`** | **43.87** | `19 / 17 / 64` |

### 2. `Dual200` 同源配对盲测集（`FE11431000`–`FE11431199`，200 颗独立种子 + 全量卡牌遥测）

| 模型臂 | 推理模式 | 胜场 / 200 | 胜率（95% Wilson CI） | 均层 | F48 过关率 | F49 过关率 | 同源净胜差（精确 McNemar p） |
|---|---|---:|---:|---:|---:|---:|---|
| `v25000_greedy`（历史基线） | Greedy (`sims=0`) | 57/200 | 28.5% (`22.7–35.1%`) | 41.37 | 75.4% | 56.4% | 基线 1 |
| `f29_32sim`（历史基线） | Boss,Elite `32-sim` | 67/200 | 33.5% (`27.3–40.3%`) | 41.94 | 78.7% | 60.4% | 基线 2 |
| **`god50_greedy`**（`student_s4_dr273_pure16`） | Greedy (`sims=0`) | **84/200** | **42.0%** (`35.4–48.9%`) | 42.77 | **86.1%** | **67.7%** | 零搜索反超旧 32-sim **`+8.5 pp`** |
| 🏆 **`god50_32sim_vens`**（`s3_pool16_vens`） | Boss,Elite `32-sim` + 4 价值头 | **94/200** | **47.0%** (`40.2–53.9%`) | **44.49** | **85.3%** | **70.7%** | vs 旧贪心 **`+37 局 (+18.5 pp, p=1.7e-5)`**<br>vs 旧 32-sim **`+27 局 (+13.5 pp, p=0.0028)`** |

- **跨 400 颗完全独立盲测种子汇总**：`s3_pool16_vens` 合计 **`194 / 400 = 48.5%`**；纯无搜索 `student_s4_dr273_pure16` 在额外 200 颗 `CF-200` 盲测集上更是取得 **`95 / 200 = 47.5%`**（跨 600 颗盲测种子稳定 `44.2%`）。
- **三幕三 Boss 过关率（`god50_32sim_vens` vs 旧 `f29_32sim`）**：
  - **女王 (`QUEEN_BOSS`)**：`71.2% → 75.8%`（旋律体系 `77.3%`）
  - **实验体 (`TEST_SUBJECT_BOSS`)**：`70.0% → 82.5%`（旋律 `82.6%` / 箭矢 `80.0%`）
  - **永世沙漏 (`AEONGLASS_BOSS`)**：`70.7% → 76.7%`（旋律 `76.5%` / 箭矢 `100.0%`）

---

## 关键工程经验（从 29% 到 50% 的 6 项核心杠杆）

1. **大批量 + 去里程碑纯胜率奖励（DR #271）**：`eff_mb=16,384 (8192×2)`、`lr=3.75e-5 / muon_lr=7.5e-5`、`milestone_from=31450 / ramp=500`（收敛后 `ms_scale == 0.0`），解冻 `hl_detach=False`。
2. **三幕 Boss 课程拉升**：`boss_fraction=0.70`、`boss_act_probs=[0.12, 0.23, 0.65]`、`max_steps_combat=1000`，将算力从已 98%+ 解决的前期普通房转移至 Act 3 连续双 Boss。
3. **Silent DR #17 EMA 热重启**：将 EMA 权重平滑回灌主网络同时完整保留优化器状态与动量。
4. **严格 DR #273 纯主线宽跨度池蒸馏**：仅优化 `KL(teacher_avg || student) + 0.5 * MSE(v_student, v_origin)`（严禁混入弱短训 `aux` 教师、严禁添加 `hl_kl` / `aux_mse`），本地单遍 16 师目标缓存实现 **12× 蒸馏提速**。
5. **零成本 Weight Soup 与 4 价值头叶子集成**：`soup_s3_postramp` 显著拔高纯贪心表现；`--value-ckpts` 在 `32-sim` 搜索中进一步收敛叶子估值方差。
6. **诚实的边际效应边界**：在当前 20M 参数单线轨迹上，Stage 4（`v33,200 → v36,200`，再训 3.93 亿步）虽进一步推高了纯贪心（`43.0%–47.5%`）与均层，但 32-sim 上限已进入边际递减平台（单网 `45.5%` vs Stage 3 `49.0%`）。

---

## 仓库目录结构

```text
├── README.md
├── LICENSE                         # MIT License
├── THIRD_PARTY_LICENSES.md         # 上游 AlphaDefect MIT 声明与游戏资产免责声明
├── AGENTS.md                       # 强化学习工程规范与负知识约束
├── configs/
│   ├── stage2_train_config.json    # Stage 2 大批量训练配置
│   ├── stage3_dr271_train_config.json  # Stage 3 DR #271 破局训练配置
│   ├── stage4_continue_train_config.json
│   └── weights_manifest.json       # Release 权重与遥测包完整 SHA-256 清单
├── data/
│   └── catalog_v114.json           # v0.114.0 愚者全卡池纯文本元数据（不含游戏图素）
├── seeds/
│   ├── fresh_200_seeds.json        # Fresh-200 独立盲测种子
│   ├── cf_200_seeds.json           # CF-200 封存盲测种子
│   └── dual200_seeds_FE11431000_1199.json  # Dual200 同源配对种子
├── src/fool_card_eval/             # Format-29 实时卡牌遥测钩子与分析模块
├── scripts/
│   ├── run_god50_card_eval.py      # Format-29 统一口径并发卡牌评测器（支持 greedy & 32-sim + vens）
│   ├── analyze_god50_card_eval.py  # 视频级 4 类分析包生成器（卡榜/流派Boss/同种子翻盘）
│   ├── fool_r1_dashboard.py        # 本地/云端实时训练监控看板
│   ├── sts2_coach_server.py        # 本地 AI 参谋服务
│   └── training/                   # Stage 2–5 训练、DR #273 蒸馏与评测编排脚本
└── results/
    ├── fresh200/                   # Fresh-200 完整配对检验报告
    └── god50_dual200_analysis/     # 可直接喂给视频渲染器的 JSON/CSV 完整分析包
```

---

## Release 模型权重（见 GitHub Releases `v1.0.0`）

为保持 Git 仓库轻量，`.pt` 权重与大体积遥测压缩包通过 **GitHub Releases** 分发，完整哈希见 [`configs/weights_manifest.json`](configs/weights_manifest.json)：

| 文件 | 大小 | 角色 |
|---|---:|---|
| `student_s3_dr273_pool16.pt` | 78.6 MB | 单网 32-sim 冠军（`49.0%` Fresh-200），同时是 `s3_pool16_vens` 主策略网 |
| `value_heads_s3_ema4.zip` | 314.3 MB | 4 个 Stage-3 EMA 价值头（`ema_v032000/32400/32800/33200`），与上项组合构成 **`50.0% / 47.0%` 总冠军** |
| `student_s4_dr273_pure16.pt` | 78.6 MB | 纯无搜索贪心冠军（`43.0%` Fresh-200 / `47.5%` CF-200 / `42.0%` Dual200） |
| `soup_s3_postramp.pt` | 78.6 MB | Weight Soup 贪心冠军（`43.5%` Fresh-200 / `42.5%` CF-200） |
| `telemetry_god50_dual200.zip` | 1.5 MB | `FE11431000`–`FE11431199` 双臂 400 局 0 报错完整 `telemetry.jsonl` |

---

## 快速复现

1. **准备环境**：Python 3.12+（PyTorch CUDA）、.NET 9.0 Runtime，以及您本地正版 Steam 渠道的《杀戮尖塔 2》`v0.114.0` 游戏目录与 `Sts2Headless.dll`（本仓库**不分发任何游戏本体二进制或美术资源**）。
2. **下载 Release 权重**至本地 `models/` 并对照 `SHA256SUMS.txt` 校验。
3. **运行同源卡牌评测与视频数据包生成**：
   ```powershell
   # 纯无搜索贪心（200 种子，约 15 分钟）
   python scripts/run_god50_card_eval.py --arm god50_greedy --ckpt models/student_s4_dr273_pure16.pt --sims 0 --shards 12 --limit 200

   # 50% 完整生产模式（32-sim + 4 价值头，6x4 并发约 85 分钟）
   python scripts/run_god50_card_eval.py --arm god50_32sim_vens --ckpt models/student_s3_dr273_pool16.pt `
     --value-ckpts models/value_heads/ema_v032000.pt,models/value_heads/ema_v032400.pt,models/value_heads/ema_v032800.pt,models/value_heads/ema_v033200.pt `
     --sims 32 --shards 6 --procs 4 --limit 200

   # 生成全部视频级分析包
   python scripts/analyze_god50_card_eval.py --primary-arm god50_32sim_vens --extra-arms god50_greedy
   ```

---

## 致谢与免责声明

- 核心实体网络架构、无头接口协议与多项训练/蒸馏决策（DR #17 / #135 / #271 / #273 / #275 / #278）致敬上游开源项目 **AlphaDefect**（MIT License，见 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)）。
- 本仓库仅包含研究与评测代码、纯文本统计结果与种子清单，**不包含** Mega Crit《杀戮尖塔 2》的任何版权程序集、贴图或音频资产，亦不含任何密钥或凭证。
