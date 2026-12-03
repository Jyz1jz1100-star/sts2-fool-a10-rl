# STS2 A10 强化学习工程规范（2026-11-30 生效）

本项目当前处于 **《杀戮尖塔 2》（v0.114.0+）A10 大规模自博弈强化学习与测试时搜索** 阶段，核心基座为原版无头引擎 `Sts2Headless.dll` 与 `AlphaDefect` 实体 Transformer 架构（`obs_format=29`、双遍回灌 `recycle`、非对称特权 Critic、`Muon + Adam + EMA`）。

根目录下的 `MASTER_TASK.md`、`ASSET_INDEX.md`、`ACTIVE.md`、`STATUS.md` 及 `docs/archive/AGENTS.legacy_20261111.md` 均为早期 `CombatSolver` 阶段的历史档案，**严禁再将其作为当前执行指令或沿用旧时代的局部微创补丁惯性**。

## 四条核心准则

1. **先查上游墓碑账本（Negative Knowledge First）**
   - 设计任何训练、蒸馏、搜索或奖励改动前，必须先核查 `vendor/alphadefect-public-ref/docs/`（重点读 `13_lessons_learned.md`、`25_live_fool_search_and_engine.md`、`26_ironclad_and_necrobinder.md`）与作者生产配置。
   - 对上游已证伪废弃的方案（如 `Schedule-Free` 优化器、`Search-KL` 稀疏高噪标签蒸馏、`explore_probs` 局外强迫随机探索、冻结主干仅微调输出头、移除特权 Critic、人为牌组打分奖励塑形等），未经用户明确特批**严禁重启**。

2. **长训前强制硬件吞吐探顶（Mandatory Throughput Roofline Gate）**
   - 冒烟测试的小并发配置严禁直接转入正式训练，严禁在脚本中硬编码锁死低并发参数。
   - 任何预计运行 >30 分钟的训练或大规模评测启动前，必须先做短时并发/凑批压测（实测 `SPS`、CPU 利用率、GPU 利用率与显存水位），确认打满硬件瓶颈后再启动长训。**算力严重空转等同于工程故障**（独立审计环节必须同步核查吞吐效率）。

3. **科研极简主义，拒绝形式合规内卷（No Compliance Theater）**
   - 尊重强化学习统计规律：保持核心训练代码干净，依靠充足样本量（大批量、长周期更新）与独立冻结种子上的**同源配对评测（Paired Seed Evaluation）**下结论。
   - **严禁**编写冗余的防御性胶水代码（如动辄数百行的多重 SHA-256 死锁校验、繁琐审批登记 JSON），**严禁**为“表现持续忙碌”而频繁中断健康长训去搞几十步的短视微操或重复造轮子重写训练器。

4. **安全与隔离红线**
   - 严禁读取回显、写入日志或提交 `.env.local` 等敏感凭证；严禁误杀用户无关进程或健康运行中的训练进程。
   - 保持 `reference/`、旧阶段默认产物（如 `configs/active_native.json` 铁甲 `R198` 配置）及外部目录（`G:\qoder\*`、`G:\GPT6\sts2`）只读不污染，保留第三方开源许可证（MIT）。
