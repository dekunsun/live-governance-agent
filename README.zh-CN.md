# live-governance-agent — 治理策略巡检与异常归因助手（可演示原型）

[English](README.md) · **中文**

对应 PRD《治理策略巡检与异常归因助手》（见 [docs/PRD.md](docs/PRD.md)）。模拟一个成熟的直播治理平台，在上面搭一个只读的对话式 agent：
**异常归因**、**策略健康巡检**、**Case 证据包**，带评估报告。全部数据合成，不含任何真实内部信息。

**状态**：原型、评估、后训练实验全部完成（2026-10-19）；文档于 2026-10-21 合并为一份 PRD 项目总结版 + 研发附件。2026 年 12 月：当前版本已重跑并公开逐题记录和权重（已完成）；评分器校准研究进行中。

## 后训练研究一览

这个原型同时是一项小规模的后训练研究：4B 开源模型能否把"调工具做异常归因"学到平台自己的标准，靠哪个手段做到。数字全部来自合成数据。

- **设置**：带埋入问题的合成世界；规则引擎写参考答案和示范；8 项检查的确定性评分器既是考试，也是强化学习的奖励。测试题来自模型没训练过的世界：194 道归因题、150 道策略调整题。
- **结果**：Qwen3-4B 不训练 3.6%，LoRA 微调后 94%–96%；前沿 API 模型不训练，在同一 harness 和评分器下是 61%–81%。
- **什么起了作用**：先修 harness，再改示范（每次改动 10–30 个百分点，成本不到 1 美元），强化学习放最后（1–2 个百分点）。下图是每一步数据改动落在它针对的那类题上。
- **证据**：当前版本于 2026-12-07 用两个种子重跑：归因 184/194、187/194，策略调整 147/150、147/150。逐题记录在 [reports/runs/4b_current/](reports/runs/4b_current/)，两份权重在 [Hugging Face](https://huggingface.co/DekunSun/live-governance-agent-qwen3-4b-lora)。
- **评分器审计**：脚本探针测"不做事也能过"的情况：固定答案能过 194 题中的 48 题；主因答对、再把平台上所有编号都填上，194 题全过。[预登记的研究](reports/verifier_audit/PREREGISTRATION.md)在 100 题抽样上测量误拒和误收，并检验四条修订规则。人工盲评其中 30 题的核心子集（因判题人时间有限，在任何标注产生之前修订）；标注进行中。
- **轨迹审计**：逐步读当前版本的做题过程。两个种子共 17 道错题全部落在同一类题上（问申诉推翻数上升、没有指定场景）：这类题的参考答案遵循一条提示词里没写的惯例，并且用掉 14 次调用上限中的 13 次。831 条示范里有 64 条先写“明显异常”再提交“没有异常”，模型照着学了。另有 10 个答案的结论写了过程中没查过的场景，其中 7 个被判通过。随后按审计把示范笔记改对、重训两个种子：那种矛盾笔记消失了，但通过率没有提高（弱题 16 道里对 8 和 7 道，对照是 6 和 9 道），因为笔记背后的那一步判断依赖工具返回里看不到的量。见[轨迹审计（英文）](reports/trace_audit/README.md)。
- **怎么推进的**：每个阶段的问题、唯一改动、结果和决定，见[项目说明（英文）](docs/program-brief.en.md)。

![消融：每一步数据改动之后各类题的通过率](docs/images/results-ablation.png)

<sub>柱高是各种子的平均通过率，黑点是单个种子。图用的是 10 月的运行记录。</sub>

## 总结

1. **【做了什么】**
   - a. 在直播治理平台之上设计了一个**只读的会话式助手**：一句话提问 → 按 playbook 调平台工具查证据 → 带证据编号的证据包，第一档只给证据、结论由人下，之后才给结论建议 → 人下结论 / 确认 / 修改 / 推翻 → 经人裁决的结论进训练样本池。策略修改只出草稿走审批，资金类动作只标注"需要财务审批"。
   - b. 做了一个可运行原型（合成平台 + 规则引擎 + 开源 4B 模型），把"自动出题 → 确定性评分 → 微调 → 强化学习 → 评测"整条链路跑通。
2. **【结果（原型，合成数据）】**

   | 项 | 结果 | 说明 |
   |---|---|---|
   | 规则引擎版 | 标准答案题全对，幻觉 0 | 作为教师与参考答案 |
   | 4B 模型，不训练 | 归因 3.6%，策略调整 16% | 失败集中在工具调用方式上，还没到判断环节 |
   | 4B 模型，微调后（当前版本） | 归因 94%–96%，策略调整 91%–98%，幻觉 0 | 194 + 150 题，两个随机种子。12 月重跑：归因 184、187（共 194），策略调整 147、147（共 150），[逐题记录](reports/runs/4b_current/) |
   | 8B 模型，同样数据 | 归因 96% | 只比 4B 多对 4 题 |
   | 前沿模型不训练（API 基线） | 归因 Sonnet 5.5 零样本 79%、少样本 81%，Qwen3.5-397B 零样本 61%；幻觉都是 0 | 同一 harness 与评分器；差在平台口径（累计口径、升级依赖抽样、公会题不需日期），不是工具使用；4 条示范只多对 4 题 |
   | 强化学习（GRPO，3 种子） | 归因 +4 / +1 / 0 题，策略调整 +3 / +7 / +17 题 | 收益远小于改示范 |
   | 费用 | GPU 累计约 36 美元，API 约 13 美元；一次训练约 1 小时、不到 1 美元 | GPU：报告账目 26 美元，之后的运行约 6 美元，12 月重跑 2 美元，示范修正实验 2 美元 |


   ![归因排行榜](docs/images/results-board-light.png)

3. **【结论】** 先修交互层、再补示范、最后才是强化学习，三者性价比差一个数量级；在这个任务上 4B 够用；单次运行有 ±8 题的波动，门槛按多种子中位数定。数字只衡量"与规则引擎一致"，真实数据上的验证是上线前的门槛。评分器有已知缺口（只查必需编号在不在，不查有没有多填；升级判断取决于规则引擎当时抽到哪些 case），正在[评分器校准研究](reports/verifier_audit/PREREGISTRATION.md)里测量。前沿模型不训练直接做（79%–81%）达不到微调 4B（94%–96%），差的是平台口径不是能力。原型同时说明治理平台可以做成带标准答案的训练环境（工具 + 任务 + 评分器），这是它对模型侧的价值：可直接使用的环境比裸数据更有用。
4. **【待决定】** 最简 / 推荐 / 最完整三个方案选一个（对照表在 [PRD 的总结](docs/PRD.md)）；由哪个团队试点；外部验证集由谁标注。研发细节在附件 [原型技术说明](docs/technical-one-pager.md)；全部实验数字在 [后训练报告](reports/posttrain_report.md)。

文中的策略、市场、公会、数字均为合成数据；凡写 xxx / xx 的是上线前按真实基线确定的值，带"原型"字样的数字来自合成世界。

给非技术读者：模拟的策略库和数据各有一份白话说明，见 [docs/simulated-strategy-library.md](docs/simulated-strategy-library.md) 和 [docs/simulated-data.md](docs/simulated-data.md)。

```
live-governance-agent/
  data/generate.py          合成数据 + 埋入的 11 个问题（见文件头注释）
  data/out/                 生成结果（sessions / hit_logs / appeals / qa_samples / metrics / strategies / change_log）
  gov_platform/tools.py     模拟平台工具（10 个读工具 + 1 个只出草稿的写工具），JSON schema，返回带 ref_id
  gov_platform/validator.py 校验层：agent 引用的策略/变更/指标/session id 必须真实存在
  agent/playbooks/          异常归因、健康巡检两份 playbook（既是文档，也是 LLM 的 system prompt）
  agent/run.py              两个引擎（rules / llm）+ 护栏（升级规则写死）+ 完整 trace
  app/app.py                Streamlit 对话界面：卡片、证据、「在平台打开」、可展开 trace
  eval/golden_set.json      37 个标准答案场景 + 巡检期望发现
  eval/run_eval.py          评估：准确率、幻觉、陷阱、口径、一致性、小市场升级、巡检误报/漏报、成本延迟、全量扫描误报率
  reports/eval_report.md    评估结果表 + 失败分析
  reports/runs/4b_current/  当前版本 12 月重跑的逐题记录（两个种子 + 未训练基座）
  reports/runs/4b_demo_fix/ 示范修正后续实验的逐题记录（结果为负）
  reports/external/         前沿 API 模型基线的逐题记录
  reports/verifier_audit/   评分器校准研究：预登记、探针结果、抽样、判题页、v1 与 v2 判定
  reports/trace_audit/      当前版本的轨迹审计：错在哪类题、笔记和调用里看到什么、建议的改动
  eval/trace_audit.py       审计用的检查，同时跑在模型的做题记录和示范上
  eval/verifier_probes.py   评分器探针：不做事能过多少题
  eval/verifier_sample.py   按预登记抽样（eval/verifier_core.py：30 题核心子集）；eval/verifier_second_rater.py 是自动第二评分员
  reports/posttrain_report.md  后训练原型报告（第 0 节总览）：基线、Harness v1/v2、SFT、补数据、8B、GRPO 三种子、P2S 示范修复、对照、外部 API 模型基线
  demo/                     合作方演示页与流程动画的源码（见 demo/README.md）；feedback_to_tasks.py 把合作方反馈转成待标注的新题
  docs/program-brief.en.md  把后训练工作当作一个项目来讲（英文）：阶段、决定、预算、出过的问题
  docs/diagrams/            docs/images/ 里图表和示意图的源码
  docs/PRD.md               PRD 项目总结版 v3.5（总结 → 背景与 use case → 目标与指标 → 方案与 feature list → 边界 → 评估 → 上线 → 数据飞轮 → 原型验证 → 风险；附录：交互流程、功能需求）
  docs/technical-one-pager.md   PRD 附件：原型技术说明，研发视角，按三条主线组织：评测（定义什么是好）、Agent 架构（编排、路由、多轮）、模型知识与提示（基准、口径知识库 RAG 设计、提示迭代）；另有带闸门的在线学习设计；背景、目标、结论以 PRD 为准
  docs/simulated-*.md       模拟策略库、模拟数据的白话说明（给合作方）
  posttrain/                后训练原型：多世界环境、任务、评分器、LoRA SFT、GRPO 与评估
  posttrain/grader_v2.py    评分器的候选修订规则，每条可单独开关；harness.py 里的 v1 评分器不动
  posttrain/gpu/            GPU 运行的 pod 作业和控制脚本（Runpod），权重上传 Hugging Face
  tests/test_llm_mock.py    用假 client 测 Claude tool-use 回路（校验层拦截幻觉 id 后要求重提）
  tests/test_grader.py      锁住评分器已有规则的单元测试（规则只能追加，不能改）
  Makefile                  make check：评分器测试、参考解法回放、测试集校验和、演示页可重建性
  eval/external/            外部验证集目录（标注模板见 docs/external-validation-template.md；真实标注不入库）
```

> 目录用 `gov_platform/` 而不是 PRD 里写的 `platform/`，因为 `platform` 是 Python 标准库模块名，会被遮蔽。

## 证据与权重

- **当前版本的逐题记录**：[reports/runs/4b_current/](reports/runs/4b_current/)。每道测试题一行，含完整对话和评分器的各项检查；包括未训练基座和两个微调种子，另有训练日志和 pod 运行的 commit。
- **权重**：Hugging Face 上的 [DekunSun/live-governance-agent-qwen3-4b-lora](https://huggingface.co/DekunSun/live-governance-agent-qwen3-4b-lora)，`seed1/` 和 `seed2/` 两个目录，基座 `Qwen/Qwen3-4B`，LoRA r=16。
- **前沿 API 模型基线**：[reports/external/](reports/external/)，Claude Sonnet 5.5（零样本、4 条示范）和 Qwen3.5-397B 的逐题记录。
- **轨迹审计**：[reports/trace_audit/](reports/trace_audit/README.md)。两个种子和 831 条示范的逐条检查，计数在 `audit.json`。
- **评分器审计**：[reports/verifier_audit/](reports/verifier_audit/)。预登记、探针结果、全部 970 个（题目，运行）组合的 v1 与候选 v2 判定、100 题抽样、人工判题的 30 题核心子集和判题页。
- **缺失的部分**：10 月小模型运行的逐题记录和权重当时只存在会话磁盘上，已经丢失。那些运行的数字在报告里；当前版本的公开证据是 12 月的重跑。

## 一图看懂

策略 owner 一句话提问，助手调用治理平台查数、下钻、查变更，给出结论卡片；人可以确认、修改或推翻，修改和确认都会记成训练样本。[动画版（28 秒）](docs/media/assistant-flow.mp4)

![助手产品流程示例：一次完整对话](docs/images/assistant-flow-example.png)

更多分步截图见 [PRD 附录 A](docs/PRD.md)。

## 运行

```bash
pip install -r requirements.txt
python data/generate.py                      # ~10s，生成 10 万条 session
python -m agent.run -q "美国昨天误杀申诉涨了，帮我看看"   # 命令行归因（rules 引擎，离线）
python -m agent.run --health                 # 策略健康巡检
python -m agent.run --case LS-0101617        # case 证据包（头部主播误杀 case，id 见 data/out/_embedded_problems.json）
python eval/run_eval.py --engine rules       # 标准答案集评估 → reports/eval_results_rules.md
python eval/run_eval.py --engine rules --sweep   # 全量扫描误报率 → eval/sweep_rules.json
streamlit run app/app.py                     # 界面
```

### 两个引擎

| 引擎 | 是什么 | 何时用 |
|---|---|---|
| `rules` | 确定性 playbook 执行器：按 playbook 固定顺序调工具，用写死的规则分类主因 | 离线演示、回归基线、给 LLM 引擎当「裁判」对照 |
| `llm` | Claude（`claude-opus-5-5`）tool-use 回路：playbook 是 system prompt，平台工具是 tools，最后必须用 strict 的 `submit_card` 提交卡片 | 真实的对话体验；需要 `ANTHROPIC_API_KEY` |

两者共用：工具层、校验层、护栏（样本不足 / 头部主播 / 数据缺失 → 强制升级）、trace 格式、评估脚本。
这也是 PRD 里「AI / 规则 / 人工」决策框架的落地：playbook 里能写清楚的步骤用确定性代码，模糊的意图理解和叙述交给 LLM，
高影响决策留给人。

```bash
export ANTHROPIC_API_KEY=...
python -m agent.run -q "美国昨天误杀申诉涨了" --engine llm
python eval/run_eval.py --engine llm --repeats 5    # 同一输入跑 5 次看一致性；会记录 token 和成本
```

## 5 分钟演示脚本

1. **（30s）背景一句话**：policy、业务治理运营、公会治理、风险策略都在问「指标为什么变了」。平台把它做成公共能力 + agent，先只读。
2. **（60s）主场景**：界面输入「美国昨天误杀申诉涨了，帮我看看」。
   看卡片：市场整体平稳 → 下钻到诈骗场景 → S-102 贡献 100% → 同期 C-006 模型升级 → `score_drift` PSI、超阈值比例 ×3.3 → 抽检精确率 0.82→0.56 → 15 个抽样 case。
   点开 trace：每一步查了什么、依据是什么；每条证据有 ref_id。因为抽样里有头部主播，护栏自动标「需人工确认」。
3. **（45s）陷阱与公会**：「ID 10月4日处罚量涨了」→ 流量 ×1.58、处罚率 ×0.99 → 结论是流量驱动，不是策略问题。
   这是归因最常见的错误，playbook 第二步就是先分解 `sessions × rate`。
   「巴西刷量昨天处罚涨了」→ 同期没有任何变更，增量集中在一个公会 → 转公会治理，不动策略。
   「G-US-001 健康分最近为什么扣分」→ 扣分来自 S-102，而 S-102 正受模型漂移影响 → 扣分可能不合理，暂缓处置、重校后回补。
4. **（45s）边界**：「肯尼亚昨天误杀申诉涨了」→ 日均 15 场、计数个位数 → 不下结论，强制升级，并提示同期有全局变更可对照。
   「昨天误杀申诉涨了」（没说市场）→ 先澄清，不猜。「US 昨天误杀率涨了」→ 三种口径冲突，选定一个并写明分母。
5. **（45s）巡检**：点「运行巡检」→ 6 条待处理：S-104/S-121 重叠 100%/90%、S-102 漂移、BR 赌博召回 0.76→0.33 但举报不降（绕过）、
   S-108 依赖已下线特征的僵尸策略、S-119 条件过窄；S-112/S-126 标为预期内变更而不是告警。
6. **（45s）评估页**：`reports/eval_report.md`——先看失败模式再看准确率；门槛写死；全量扫描 672 个无埋点组合的误报率；
   以及这版评估的局限（规则引擎是照着埋入问题写的，LLM 引擎的数字需要有 key 的环境跑）。
7. **收尾**：这是我的假设，想听你们现在做到了哪一步、口径归谁定、审批边界在哪。

## 设计要点（对照 PRD）

- **agent 不新建能力，只编排平台已有能力**：所有分析都通过 `gov_platform/tools.py` 的 11 个工具；agent 看不到隐藏的真实标签，只能用 QA 抽检和申诉结果估计 precision / recall。
- **结论必须引用证据**：每个工具结果带 `ref_id`；`Validator` 检查卡片里出现的每个 id；LLM 引擎引用了不存在的 id 会被打回重提一次，仍失败则标记校验失败并升级。
- **写操作只出草稿**：`draft_change` 按影响面和可逆性分级（低：一人确认；中：策略 + 运营；高：只出建议），写到 `drafts/`，不生效。
- **升级规则写死在代码里**：样本不足、头部主播、数据缺失、口径冲突——不依赖模型记得。
- **全球化**：主干统一，市场只是参数；小市场（日均 < 150 场）自动更保守；评估按市场拆开看。
- **可观测**：每次运行的 trace（工具调用、参数、结果摘要、护栏决定、token 和成本）写到 `traces/`。

## 埋入的问题（data/generate.py）

每个 session 还带 `guild_id`（51 个公会，约 55% 的 session 属于某个公会），归因可以下钻到公会维度；每个公会有逐日机构健康分；处罚动作含资金侧梯度（延迟结算 / 冻结收益 / 关闭礼物）。

| # | 问题 | 位置 | 应被谁发现 |
|---|---|---|---|
| P1 | 模型升级后分数上移，固定阈值误杀 | scam_fraud，C-006 2026-10-13，S-102 | 归因 + 巡检 |
| P2 | 对抗绕过导致召回下降 | BR gambling，2026-10-08 起，S-115 | 归因（最近下降）+ 巡检 |
| P3 | 两条策略重叠、重复处罚 | S-104 / S-121 | 巡检 |
| P4 | 僵尸策略 | S-108（依赖已下线特征 C-007）、S-119 | 巡检 |
| P5 | 陷阱：处罚量涨只是流量涨 | ID 2026-10-03/04 +45% | 归因 |
| P6 | Policy 更新 + 策略同步调整（预期内） | GB hate_harassment，C-003 → C-004，S-112 v3 | 归因（不算异常） |
| P7 | 新策略上线 | ID minor_safety，S-126，C-005 | 归因 |
| P8 | 头部主播误杀 case | US 2026-10-15，S-102 | case 证据包 + 升级 |
| P9 | 单一公会集中刷量（无任何策略/模型变更） | BR spam_bot，G-BR-002，2026-10-13 起 | 归因：下钻到公会，转公会治理而不是改策略 |
| P10 | 机构健康分：G-BR-002 因真实违规跌入「警告约谈」档；美国公会因 S-102 漂移被不合理扣分 | 机构健康分日表 | 归因：真实违规 vs 不合理扣分；巡检：越档清单 |
| P11 | 资金侧处置：S-114 / S-129 冻结收益、S-125 延迟结算；S-129 与 S-102 同受模型漂移影响 | 处罚表 financial_action / frozen_amount | 归因卡片给出冻结金额和解冻建议；草稿需结算知会 |
