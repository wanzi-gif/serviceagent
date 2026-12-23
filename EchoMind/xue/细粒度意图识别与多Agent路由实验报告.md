# 细粒度意图识别与多 Agent 路由：实验设计与结果

> 本文对应代码：`core/intent_recognizer.py`、`agents/agent_orchestrator.py`，评测代码：`evaluation/intent_fusion.py`、`evaluation/routing.py`、`evaluation/collaboration.py`。
> 文中所有数字均来自 `evaluation/results/` 下的 JSON 产物，未做手工调整。

## 结论摘要

**E1 意图识别融合**：在 75 条单意图样本（17 个意图类）上，仅 LLM 的 Accuracy 为 90.67%、Macro-F1 0.8971，三路融合为 92.00%、0.9108，仅 Pattern 为 52.00%，仅 Embedding 为 45.33%；易混对误判率从 10.1% 降到 8.7%，平均耗时只多 102.7 ms（三路并行）。融合在 75 条上净修正 1 条（L10「提交表单时一直报错」由大类 `technical` 修正为 `technical_crash`）、零回归，但当 LLM 以 0.86～0.96 的置信度给出错误细类时融合无法翻盘，说明真正起作用的是「LLM + Pattern」两路，Embedding 只是零成本兜底而不是精度来源。

**E2 复合问题路由**：在 49 条样本（29 单意图 + 20 复合）上直接评估 `collaboration_enabled=True` 的路由器，整体 Primary Accuracy 85.71%、Supporting Precision 72.73% / Recall 40.00%、Exact Route Match 75.51%、Over-routing 8.16%、主辅角色颠倒 6.12%；其中单意图 29 条的主 Agent 与完全匹配率都是 100%，问题全部落在复合句（Primary 65%、Exact 40%）。12 条失败可归为三类机制缺陷：4 条复合句被压成单标签 `other` 而触发澄清、5 条辅助 Agent 漏召（词表缺「闪退」「密码错误」「多扣了」等口语表达）、3 条主辅颠倒（打分按关键词数量而非用户句序），因此复合路由的短板是辅助召回，而不是模型理解能力。

**E3 主辅协作效果**：在 20 条复合样本上对比 Primary-only 与 Primary + Supporting 两臂（两臂共用同一份意图识别结果，20/20 条主 Agent 完全相同），复合问题的确定性完整回答率从 75% 升到 90%（净 +3 条：K08、K10、K13、K16、K18 补齐，K02、K19 反而丢项），子诉求漏答率从 25% 降到 10%、必答项覆盖率从 87.5% 升到 92.5%；代价是平均延迟从 12.5 s 涨到 38.6 s（3.09×）、P95 从 22 s 涨到 134 s、输入/输出 Token 分别增加到 2.04× / 2.52×，且只有 13/20 条真正启用了辅助 Agent，其中 2 条因 Composer 合并丢项而退化。结论是协作能补齐单 Agent 漏掉的子诉求，但收益依赖辅助召回与合并策略，属于该付才付的条件能力；质量维度（LLM Judge）因上游中转降级本轮未重跑，待补。

## 一、实验总览

把「细粒度意图识别 + 多 Agent 路由」拆成三个互相独立的问题，分别对应三个实验：

| 实验 | 要回答的问题 | 测试数据 | 对照 / 实验组 | 主要指标 | 结论一句话 |
|---|---|---|---|---|---|
| E1 | Pattern、Embedding、LLM 三路融合是否提升意图识别 | 单意图标注集 75 条，17 个意图类 | A 仅 LLM / B 仅 Pattern / C 仅 Embedding / D 三路融合 | Accuracy、Macro-F1、每类 P/R/F1、易混类误判率、耗时 | 融合比单 LLM 高 1.33pp，收益集中在「LLM 只给大类 + 关键词能定到细类」的样本上 |
| E2 | 复合问题是否被正确分配给多个 Agent | 49 条（29 单意图 + 20 复合），复合样本标注主/辅 Agent | 不需要对照，直接评估 `collaboration_enabled=True` 的路由器 | Primary Accuracy、Supporting P/R/F1、Exact Route Match、Over-routing | 单意图路由 100% 正确，复合问题 Exact Route Match 仅 40%，短板在辅助 Agent 召回 |
| E3 | 主辅协作是否真的减少复合问题漏答 | 与 E2 相同的 20 条复合样本 | A Primary-only（`collaboration_enabled=False`）/ B Primary + Supporting | 复合完整回答率、子诉求漏答率、覆盖项数、Judge 分数、延迟、Token | 完整率 75%→90%（净 +3 条），漏答率 25%→10%，延迟 3.09×、Token 2～2.5× |

三点方法说明：

1. **E2 不设「只选主 Agent」对照组。** 只选主 Agent 时辅助 Agent 被强制关闭，此时判断「路由是否应该选辅助 Agent」没有意义；Primary-only 是 E3 的回答效果基线，不是 E2 的路由对照。
2. **E1 的四组共享同一份单路输出。** 每条样本只触发一次三路调用（LLM / Embedding / Pattern），四组分别取对应分支结果或投票结果，因此四组的差别只在「融合策略」，不在输入、模型、Prompt、温度。
3. **主 Agent 的标注规则统一为「用户第一句陈述的主诉求」。** 复合句里先说的诉求记为主 Agent，后说的记入辅助 Agent，避免同一批数据上主观改标注。

## 二、实验环境与共享条件

| 项目 | 设置 |
|---|---|
| 模型 | `deepseek-v4.1-flash`（OpenAI 兼容中转，经本地 Anthropic↔OpenAI shim `evaluation/relay_shim.py` 转译） |
| 意图识别温度 | 0.1，Few-shot Prompt（每类取 1 条模板） |
| Judge 温度 | 0.0 |
| Embedding | 仓库内置字符 n-gram 哈希向量（256 维）+ 余弦相似度；远端无 Embedding 服务时自动走本地向量 |
| 知识库 / RAG | 未接入：E3 两臂均关闭共享检索工具（`set_shared_tools({})`），保证条件一致 |
| Skills | `skills/` 目录，`max_prompt_chars=5000` |
| 会话隔离 | 每个样本独立 `conv_id`，避免记忆串味 |

两个影响读数的事实，先说明清楚：

- shim 会把 `max_tokens` 抬到最小值 1600：推理模型在 256 token 预算下会把额度耗在 reasoning 上、正文为空。E1 中仍有 1 条（A06）首次调用返回空响应，重试一次后成功；E2 的 49 条中出现 1 次同类空响应，由兜底分支接管。
- 延迟绝对值包含本地 shim 的转译开销（多一次本地 HTTP 跳转），因此横向对比有效，绝对值不宜直接当作线上性能。

## 三、E1：意图识别三路融合

### 3.1 测试集

75 条单意图样本，17 个意图类，每条只含一个业务诉求。

| 维度 | 分布 |
|---|---|
| 样本数 | 75 |
| 难度 | easy 40 / hard 35 |
| 带易混标注 | 69 条（标注了「最容易被误判成的邻近类」） |
| 类别覆盖 | payment_issue 9、billing 6、technical_login 6、technical_crash 6、refund 5、request 5、human_handoff 5、complaint 5、account 5、account_security 5、order_status 4、logistics 4、invoice 4、greeting 2、query 2、feedback 1、technical 1 |

重点覆盖的易混对：`payment_issue` vs `billing`、`technical_login` vs `technical_crash`、`refund` vs `request`、`human_handoff` vs `complaint`、`account` vs `account_security`、`order_status` vs `logistics`、`invoice` vs `billing`。

### 3.2 四组配置

| 组 | 配置 |
|---|---|
| A 仅 LLM | 只取 `_llm_recognize` 的输出，失败记 `other` |
| B 仅 Pattern | 只取 `_pattern_recognize`，无关键词命中即 `other` |
| C 仅 Embedding | 只取模板相似度 argmax（不做阈值过滤，因此不会输出 `other`） |
| D 三路融合 | 线上默认：`_vote` 加权投票，LLM 0.7 + Embedding 0.2 + Pattern 0.1，并对「大类 + 细粒度关键词」做一次偏置修正 |

### 3.3 结果总表

| 方案 | Accuracy | Macro-F1 | 易混对误判率 | 平均耗时 | P95 耗时 |
|---|---:|---:|---:|---:|---:|
| A 仅 LLM | 90.67% | 0.8971 | 7/69 = 10.1% | 6040.0 ms | 13593.0 ms |
| B 仅 Pattern | 52.00% | 0.5386 | 32/69 = 46.4% | 0.2 ms | < 1 ms |
| C 仅 Embedding | 45.33% | 0.4516 | 38/69 = 55.1% | 3.2 ms | 16.0 ms |
| D 三路融合 | **92.00%** | **0.9108** | **6/69 = 8.7%** | 6142.7 ms | 14109.0 ms |
| D − A | +1.33 pp | +0.0137 | −1 条 | +102.7 ms | +516.0 ms |

分难度看，融合的增益只体现在 hard 子集：

| 方案 | easy（40） | hard（35） |
|---|---:|---:|
| A 仅 LLM | 97.50% | 82.86% |
| B 仅 Pattern | 70.00% | 31.43% |
| C 仅 Embedding | 65.00% | 22.86% |
| D 三路融合 | 97.50% | 85.71% |

### 3.4 每类 P/R/F1（A vs D）

| 类别 | n | A 仅 LLM P / R / F1 | D 融合 P / R / F1 |
|---|---:|---|---|
| payment_issue | 9 | 1.000 / 0.889 / 0.941 | 1.000 / 0.889 / 0.941 |
| billing | 6 | 0.750 / 1.000 / 0.857 | 0.750 / 1.000 / 0.857 |
| technical_login | 6 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| technical_crash | 6 | 1.000 / 0.500 / 0.667 | **1.000 / 0.667 / 0.800** |
| refund | 5 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| request | 5 | 1.000 / 0.600 / 0.750 | 1.000 / 0.600 / 0.750 |
| human_handoff | 5 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| complaint | 5 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| account | 5 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| account_security | 5 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| order_status | 4 | 1.000 / 0.750 / 0.857 | 1.000 / 0.750 / 0.857 |
| logistics | 4 | 0.800 / 1.000 / 0.889 | 0.800 / 1.000 / 0.889 |
| invoice | 4 | 0.800 / 1.000 / 0.889 | 0.800 / 1.000 / 0.889 |

### 3.5 融合真正起作用的样本

| Case | 消息 | 期望 | 仅 LLM | Pattern | 融合 | 说明 |
|---|---|---|---|---|---|---|
| L10 | 提交表单时一直报错 | technical_crash | technical（0.82） | technical_crash（0.50） | **technical_crash**（0.627） | LLM 只给定到大类，Pattern 命中「报错」，触发 `_vote` 中的「大类被细粒度关键词修正」分支 |

反向破坏 0 条：没有任何样本是「LLM 对、融合错」。

### 3.6 融合仍未纠正的 6 条

| Case | 消息 | 期望 | 仅 LLM | Pattern | 融合 | 融合置信度 | 归因 |
|---|---|---|---|---|---|---:|---|
| P06 | 账单上的金额和套餐价格不一致 | payment_issue | billing（0.86） | other | billing | 0.602 | LLM 高置信度判为泛账单，Pattern/Embedding 均无有效信号 |
| L11 | App 卡在启动页进不去 | technical_crash | technical（0.90） | other | technical | 0.630 | 关键词表没有「卡死/启动页」，LLM 只到大类 |
| L12 | 后台接口返回 502，页面白屏 | technical_crash | technical（0.92） | other | technical | 0.644 | 关键词表缺 502、白屏 |
| R09 | 帮我把发票改成电子版 | request | invoice（0.96） | invoice | invoice | 0.789 | 标注本身有歧义：动作是 request，对象含 invoice |
| R10 | 帮我暂停这个月的自动续费 | request | billing（0.86） | request | billing | 0.602 | 同上：动作 vs 对象优先级未定义 |
| O02 | 订单发货了吗 | order_status | logistics（0.92） | order_status | logistics | 0.644 | 标签边界模糊，发货状态与物流信息重叠 |

### 3.7 结论

1. **融合是正收益，但不是「必然大幅提升」**：75 条上只净修正 1 条（90.67% → 92.00%，Macro-F1 0.8971 → 0.9108），零回归。
2. **收益位置可预测**：只在「LLM 输出大类 + 关键词能命中细粒度词」时生效（L10 的 `technical` → `technical_crash`）。当 LLM 以 0.86～0.96 的置信度给出错误细类时，0.7 的权重使融合无法翻盘（P06/L11/L12/R10/O02）。
3. **三路中真正有效的是两路**：Pattern 单路只有 52.00%，但作为 0.1 权重的细粒度偏置不可替代；Embedding 单路 45.33%，相似度中位数 0.301，75 条里有 23 条（次）超过 0.5、且绝大多数是与模板近同文的短句，改写句的区分度不足——在全部 75 条上，0.2 的 Embedding 权重没有改变任何一条结论。它是「零成本兜底」，不是精度来源。
4. **耗时几乎免费**：三路并行，融合相对单 LLM 只多 102.7 ms（Pattern 同步 + 投票），P95 多 516 ms。

## 四、E2：复合问题的 Agent 路由

### 4.1 测试集

49 条 = 29 条单意图 + 20 条复合意图。复合样本逐条标注：

| 字段 | 含义 |
|---|---|
| `expected_intents` | 允许的意图集合（同一句可被合理标为细类或大类） |
| `expected_primary` | 用户第一诉求对应领域 Agent |
| `expected_supporting` | 需要参与的辅助 Agent 集合（顺序无关） |
| `kind` | `single` / `compound` |

覆盖组合：technical + billing、billing + technical、account_security + technical、invoice + technical、refund + technical 等。

### 4.2 评估设置

只跑「意图识别 + `plan_route`」，不执行 Agent 生成回答，因此路由质量与回答质量完全解耦。运行配置为线上默认：`collaboration_enabled=True`。

指标定义：

- `Primary Accuracy` = 主 Agent 选对样本数 / 总数
- `Supporting Precision` = 正确选中的辅助 Agent 数 / 系统选出的辅助 Agent 总数（衡量「乱叫 Agent」）
- `Supporting Recall` = 正确选中的辅助 Agent 数 / 标注需要的辅助 Agent 总数（衡量「漏叫 Agent」）
- `Exact Route Match` = 主 Agent 正确**且**辅助集合完全一致的样本数 / 总数
- `Over-routing Rate` = 选出了任何无关 Agent 的样本数 / 总数

### 4.3 结果总表

| 指标 | 数值 |
|---|---:|
| 样本数 | 49 |
| 意图识别准确率 | 91.84% |
| Primary Accuracy | 85.71% |
| Supporting Precision | 72.73% |
| Supporting Recall | **40.00%** |
| Supporting F1 | 0.5161 |
| 辅助 Agent 混淆矩阵 | TP 8 / FP 3 / FN 12 |
| Exact Route Match | 75.51% |
| Over-routing Rate | 8.16% |
| 漏选 Agent 率 | 18.37% |
| 主辅角色颠倒率 | 6.12% |
| 平均耗时 | 6228.0 ms |
| P95 耗时 | 21953.0 ms |

按类型拆分：

| 类型 | 样本数 | Primary Accuracy | Exact Route Match |
|---|---:|---:|---:|
| 单意图 | 29 | **100%** | **100%** |
| 复合意图 | 20 | 65.00% | 40.00% |

结论先行：单意图路由已经完全可用（29/29），全部问题集中在复合句——**主 Agent 还能对 65%，但辅助 Agent 只召回了标注需求的 40%**。

### 4.4 逐题路由明细（20 条复合）

| Case | 消息 | 期望主 | 期望辅 | 实际主 | 实际辅 | 完全匹配 | 多选 | 漏选 | 角色颠倒 |
|---|---|---|---|---|---|---|---|---|---|
| C01 | 登录报 401，同时这个订单被重复扣款了 | technical | billing | technical | billing | 是 | — | — | 否 |
| C02 | 退款一直没到账，而且 App 登录一直报 401 | billing | technical | billing | technical | 是 | — | — | 否 |
| C03 | 退款失败，而且 App 一直闪退 | billing | technical | billing | — | 否 | — | technical | 否 |
| C04 | 应用崩溃打不开，同时上个月发票还没开 | technical | billing | technical | billing | 是 | — | — | 否 |
| C05 | 订单被重复扣款，同时登录一直报 401 | billing | technical | general | — | 否 | general | billing, technical | 否 |
| C06 | 我想开发票，另外登录时提示密码错误 | billing | technical | billing | — | 否 | — | technical | 否 |
| C07 | 扣了两次钱，而且 App 一直闪退 | billing | technical | general | — | 否 | general | billing, technical | 否 |
| C08 | 登录报 401，而且上个月发票还没收到 | technical | billing | technical | billing | 是 | — | — | 否 |
| C09 | 系统报 500 错误，而且账单多扣了钱 | technical | billing | general | — | 否 | general | billing, technical | 否 |
| C10 | 验证码收不到无法登录，同时退款没到账 | technical | billing | technical | billing | 是 | — | — | 否 |
| C11 | 发票没收到，App 也一直闪退 | billing | technical | billing | — | 否 | — | technical | 否 |
| C12 | 订单扣了两次钱，另外 App 登录报 401 | billing | technical | billing | technical | 是 | — | — | 否 |
| C13 | 登录提示密码错误，而且这个月被多扣了一笔钱 | technical | billing | technical | — | 否 | — | billing | 否 |
| C14 | 退款申请被拒绝了，而且 App 一直闪退 | billing | technical | technical | billing | 否 | — | — | **是** |
| C15 | 发票一直没开出来，系统还报 500 错误 | billing | technical | billing | technical | 是 | — | — | 否 |
| C16 | App 崩溃打不开，同时这个订单重复扣款了 | technical | billing | billing | technical | 否 | — | — | **是** |
| C17 | 账号被盗了，同时登录一直报 401 | billing | technical | billing | technical | 是 | — | — | 否 |
| C18 | 退款还没到账，而且后台一直报 500 错误 | billing | technical | general | — | 否 | general | billing, technical | 否 |
| C19 | 系统报 500 错误，另外帮我补开发票 | technical | billing | billing | technical | 否 | — | — | **是** |
| C20 | 扣款金额和套餐不一致，另外 App 一直闪退 | billing | technical | billing | — | 否 | — | technical | 否 |

12 条未完全匹配，正好对应 75.51% 的 Exact Route Match。

### 4.5 失败归因（3 类机制问题，12 条）

| 失败类型 | 条数 | 样本 | 机制原因 |
|---|---:|---|---|
| 复合句被压成单标签 → 触发澄清 | 4 | C05、C07、C09、C18 | Prompt 只要求输出**一个** `intent`，复合句无法落位，LLM 返回 `other`（置信度 0.434～0.49）< 0.5 阈值，`_needs_clarification` 直接走澄清分支，主 Agent 退化为 general |
| 辅助 Agent 漏召 | 5 | C03、C06、C11、C13、C20 | `_collaboration_targets` 依赖硬编码词表：technical 词表没有「闪退」「密码错误」，billing 词表只有「扣款」而没有「多扣了一笔钱」。关键词不中 → 辅助候选为空 → 回退打分阈值（≥0.45）也过不去 |
| 主辅角色颠倒 | 3 | C14、C16、C19 | 意图融合只保留一个标签，主 Agent 由该标签的领域分（0.75）加关键词命中数决定，而**不看句序**。用户第一诉求在 tech 侧、但第二个诉求的关键词更多时，主辅被对调 |

值得单独记录的一点：C03/C11/C20 三条「主 Agent 正确、辅助漏召」都是同一个词表缺陷（缺「闪退」）导致的；补 5～6 个词即可覆盖其中大部分。这类问题不需要换模型，属于可精确修复的工程缺陷。

### 4.6 结论

1. **单意图路由不是瓶颈**：29 条单意图样本上 Primary Accuracy 与 Exact Route Match 都是 100%，说明「意图 → 领域」映射和升级路由本身是可靠的。
2. **复合路由的短板是辅助召回而非主 Agent**：Supporting Recall 40% 远低于 Precision 72.73%，即系统「不乱叫 Agent，但经常漏叫」；漏召主要来自词表覆盖，不是模型判断。
3. **复合句的意图表示需要结构化**：4 条澄清失败说明「单标签 + 关键词补充」的表达力不足，应改为让模型直接输出子诉求数组。
4. **主辅顺序需要显式建模**：3 条角色颠倒说明当前打分对句序不敏感，与「用户第一诉求优先」的标注规则不一致。
5. **路由本身很便宜**：只做识别 + 决策，平均 6.2 s、P50 3.8 s，相对一次完整回答可忽略。

## 五、E3：Primary-only 与主辅协作效果

### 5.1 两臂设置

| 项目 | A 组 Primary-only | B 组 Primary + Supporting |
|---|---|---|
| 协作开关 | `collaboration_enabled=False` | `collaboration_enabled=True` |
| 执行 Agent | 只执行主 Agent | 主 Agent + 辅助 Agent 并行，再由 Composer 合并 |
| 路由输入 | 每条用例的意图识别只执行一次，结果同时喂给两臂 | 同上 |
| 主 Agent 一致性 | 20/20 条两臂的主 Agent 完全相同（已逐条比对） | 同上 |
| 会话 | 每条样本独立 `conv_id`，两臂互不共享记忆 | 同上 |
| 模型 / Skills / 工具 | 相同；RAG 关闭 | 相同；RAG 关闭 |

成本口径：Token 与 LLM 调用数只统计「回答生成阶段」。意图识别在用例级只算一次、两臂共用，计入任一臂都会让增量失真，因此不计入。

裁判口径：单次 LLM Judge（temperature 0）。首轮有 9 条样本因推理模型把输出预算耗在 reasoning 上而返回空/截断 JSON，提高输出预算补评后两臂 20/20 全部有评分。**本次词表修正后重跑裁判时，上游中转进入降级状态**（返回兜底文案 `chatcmpl-soft-…`），40 条里 38 条取不到 JSON，因此 §5 的裁判维度本轮未取数，`collaboration_results.json` 中的 `judge_*` 字段当前为失败态；服务恢复后执行 `python -m evaluation.collaboration --rejudge` 即可补齐（回答文本未变，只补裁判）。

### 5.2 结果总表

| 指标 | A Primary-only | B Primary + Supporting | B − A |
|---|---:|---:|---:|
| 复合问题完整回答率（确定性） | 75.00% | **90.00%** | **+15.00 pp** |
| 必答项覆盖率（覆盖率均值） | 87.50% | **92.50%** | +5.00 pp |
| 子诉求漏答率 | 25.00% | **10.00%** | **−15.00 pp** |
| 平均延迟 | **12468.0 ms** | 38559.3 ms | +26091.3 ms（3.09×） |
| P95 延迟 | **22360.0 ms** | 133891.0 ms | +111531.0 ms |
| 平均输入 Token / 条 | **5462.0** | 11125.2 | +5663.2（2.04×） |
| 平均输出 Token / 条 | **1248.5** | 3142.0 | +1893.5（2.52×） |
| 平均 LLM 调用 / 条 | **1.8** | 3.7 | +1.9 |
| 平均工具调用 / 条 | **0.85** | 1.6 | +0.75 |
| 实际启用辅助 Agent 的样本 | 0 / 20（被强制关闭） | 13 / 20 | — |
| Judge 完整率 / 综合分 | 待重跑 | 待重跑 | — |

20 条样本上的总量差异：输入 Token 约 +113 264，输出 Token 约 +37 870。

指标口径说明：每个子诉求的 `coverage_groups` 就是该业务场景的**必答信息项**（例如重复扣款必须给出订单号、金额、支付渠道、人工核验路径），全部命中才算该子诉求完整；因此「必答项覆盖率」与「业务规则通过率」在本实验中由同一套分组构造，差别只是前者按项求均值、后者按条判全通过。

本轮数字与上一版的差异：上一版把「报 500 错误」「密码错误/验证码收不到」两类诉求套用了按「闪退」「401」写的词表，导致 6 条样本被误判为不完整（55%/60%）。修正后为「服务端 500」和「密码/验证码登录」各建一套必答项，同一条回答文本重算得到 75%/90%，判定依据与用户实际问法一致。

### 5.3 逐题对比

| Case | 辅助 Agent 实际启用 | A 确定性完整 | B 确定性完整 | A 漏项 | B 漏项 | 延迟变化 |
|---|---|---|---|---|---|---:|
| K01 | billing | 是 | 是 | — | — | +18218 ms |
| K02 | technical | 是 | **否** | — | A | +11578 ms |
| K03 | 未启用 | 是 | 是 | — | — | −2954 ms |
| K04 | billing | 是 | 是 | — | — | +158250 ms |
| K05 | technical | 是 | 是 | — | — | +126516 ms |
| K06 | 未启用 | 是 | 是 | — | — | +37969 ms |
| K07 | 未启用 | 是 | 是 | — | — | −36859 ms |
| K08 | billing | 否 | **是** | E | — | +9484 ms |
| K09 | technical | 是 | 是 | — | — | +44703 ms |
| K10 | billing | 否 | **是** | G | — | +20234 ms |
| K11 | 未启用 | 是 | 是 | — | — | −2078 ms |
| K12 | technical | 是 | 是 | — | — | +17610 ms |
| K13 | 未启用 | 否 | **是** | C | — | −2125 ms |
| K14 | 未启用 | 是 | 是 | — | — | −2391 ms |
| K15 | technical | 是 | 是 | — | — | +12422 ms |
| K16 | technical | 否 | **是** | B | — | +5390 ms |
| K17 | technical | 是 | 是 | — | — | +42796 ms |
| K18 | technical | 否 | **是** | H | — | +36625 ms |
| K19 | technical | 是 | **否** | — | H, E | +27094 ms |
| K20 | 未启用 | 是 | 是 | — | — | −657 ms |

漏项编号含义：A = 401 登录故障，B = 崩溃/闪退排查，C = 重复扣款核验，D = 退款到账，E = 发票开具，F = 账号被盗处置，G = 密码/验证码登录，H = 500 服务端错误。

### 5.4 收益与代价拆解

1. **净改善 3 条**：完整回答率 75% → 90%，即 5 条由不完整变完整（K08、K10、K13、K16、K18），2 条反向退化（K02、K19）。
2. **4 条改善确实来自协作**：K08（发票）、K10（密码登录）、K16（崩溃排查）、K18（500 处理）在 B 臂启用了对应辅助 Agent，补齐的正是辅助领域那一项必答信息。
3. **但 K13 是在未启用辅助 Agent 的情况下变完整的**：两臂路由完全相同、只有生成随机性，说明单条级差异不能全部记在协作头上；反过来 K02、K19 两条退化也都启用了辅助 Agent——K02 丢掉 401 侧内容，K19 同一条里 500 与发票两项都没命中，属于 Composer 合并后把某一侧压缩掉。
4. **13 条启用辅助的样本里 4 补齐 / 2 丢项 / 7 持平**，收益方向为正但不稳定；剩余漏项全部是「某个子诉求的必答信息项缺失」（如 K02 缺 401 表述、K19 缺 500 排查步骤与发票信息），不是整块领域没覆盖。
5. **代价是确定性的**：输入 Token 2.04×、输出 Token 2.52×、LLM 调用 1.8 → 3.7、平均延迟 3.09×、P95 从 22 s 涨到 134 s（K04 单条 169.6 s）。

### 5.5 结论

1. **修正词表后，协作的完整性收益是明确的**：完整回答率 75% → 90%（+15pp，净 +3 条），子诉求漏答率 25% → 10%，必答项覆盖率 87.5% → 92.5%。方向与设计预期一致：把被漏掉的子诉求交给对应领域 Agent 处理，确实能补上单 Agent 漏掉的必答信息。
2. **收益不是单向的**：13 条真正启用辅助 Agent 的样本里，4 条补齐、2 条反而丢项，取决于 Composer 是否完整保留两侧内容；另有 1 条（K13）在路由完全相同的情况下靠生成随机性变完整，说明 20 条规模下单条差异有噪声，结论应看 3 条以上的净变化而不是单例。
3. **成本是 3 倍量级**：延迟 3.09×、P95 6 倍、输入 Token 2.0×、输出 Token 2.5×、LLM 调用 +1.9 次。若在线场景对首字延迟敏感，这个代价需要有选择地付。
4. **质量维度暂缓下结论**：Judge 重跑被上游服务降级阻塞（§5.2 说明），修正词表前的上一轮结果是 A 0.9275 / B 0.8919，仅可作参考——它是在旧「401/闪退」子诉求定义下评的。服务恢复后补跑 `--rejudge` 再定。
5. **工程结论**：协作应当作为条件能力而不是默认路径——先修 E2 暴露的辅助召回缺陷（40%），否则 7/20 复合样本根本不会启用协作；同时给 Composer 加子诉求清单校验，避免 K02、K19 式的合并丢项。

## 六、最终汇总表

| 方案 | Primary Accuracy | Supporting Recall | Exact Route Match | 复合问题完整回答率 | 子诉求漏答率 | Judge 综合分 | 平均延迟 | Token 增量（每条） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Primary-only（A） | 85.71% | 不适用（强制关闭） | 不适用 | 75.00% | 25.00% | 待重跑 | 12468.0 ms | 基线 |
| Primary + Supporting（B） | 85.71% | 40.00% | 75.51% | 90.00% | 10.00% | 待重跑 | 38559.3 ms | 输入 +5663.2 / 输出 +1893.5 |
| 协作收益（B − A） | — | — | — | **+15.00 pp** | **−15.00 pp** | — | +26091.3 ms（3.09×） | 输入 2.04× / 输出 2.52× |

读表须知：

- `Primary Accuracy`、`Supporting Recall`、`Exact Route Match` 来自 **E2 路由实验**（29 单 + 20 复合，共 49 条）；两臂共用同一份路由输入，因此 A/B 两行的路由指标相同。
- `复合问题完整回答率`、`子诉求漏答率`、延迟、Token 来自 **E3 协作实验**（20 条复合样本 × 2 臂）；`Judge 综合分` 因上游中转降级本轮未重跑（见 §5.2）。
- 路由指标和回答效果指标必须分列：E2 里「辅助召回 40%」是路由缺陷，E3 里「完整率 +15pp」是协作收益，两者不是同一件事，也不能用某个端到端平均分同时代表。

一句话总结三个实验：

> 融合让意图识别从 90.67% 到 92.00%（+1 条样本）；单意图路由已经 100% 正确，复合路由的瓶颈是辅助 Agent 召回（40%）；把辅助 Agent 真正接上后，复合问题的确定性完整回答率从 75% 提升到 90%（净 +3 条），代价是 3.09 倍延迟与 2～2.5 倍 Token，且 13 条启用协作的样本里有 2 条因合并丢项而退化。

## 七、局限与威胁效度的因素

1. **样本量**：复合集 20 条，低于建议的 30～50 条，单项指标（尤其 Exact Route Match）的置信区间较宽；单意图集 75 条覆盖 17 类，`feedback`/`greeting`/`query`/`technical` 每类仅 1～2 条，这些类的 F1 解释力有限。
2. **单模型、单次采样**：只测了 `deepseek-v4.1-flash`，temperature 0.1 单次调用，未做重复采样与方差估计，也未与其它模型对照。
3. **RAG 未接入**：两臂统一关闭共享检索工具，回答质量只反映 Prompt + Skills，不代表接入知识库后的系统表现；引入检索后两臂差距可能变化（辅助 Agent 可能因检索而更容易补齐子诉求）。
4. **转译开销**：经本地 shim 在 Anthropic 与 OpenAI 协议之间转译，延迟绝对值偏高，只用相对比较。
5. **确定性覆盖是下界**：`coverage_groups` 是词表匹配，措辞不同即判为未覆盖，因此「覆盖不足」的数量会高于真实漏答。本次已修正两类错配（把「500 错误」从「闪退」词表、把「密码错误/验证码」从「401」词表中拆出），修正后 A/B 臂分别是 75%/90%；残留偏差仍存在，与 Judge 判定不一致的样本需人工仲裁。
6. **标签歧义**：`request` vs `invoice`/`billing`、`order_status` vs `logistics` 本身边界模糊，P06/R09/R10/O02 这类样本的「错误」部分是标注歧义，不应全部归因于模型。
7. **成本口径**：E1/E2 只记录延迟，未统计 Token；Token 增量只来自 E3。
8. **裁判维度待补**：修正子诉求定义后重跑裁判时，上游中转（`sub.wanzhao.top`）进入降级状态，返回统一兜底文案 `chatcmpl-soft-…`，40 条里 38 条取不到 JSON。因此 `collaboration_results.json` 的 `judge_*` 字段当前为失败态，报告中 Judge 综合分标注为「待重跑」；服务恢复后执行 `python -m evaluation.collaboration --rejudge` 即可补齐，回答文本与延迟/Token 数据不受影响。

## 八、可落地的改进方案（本次未改代码）

1. **补词表**（改动最小、收益最直接）：technical 侧补「闪退、白屏、卡死、启动页、502、密码错误、登不上」；billing 侧补「多扣了、重复扣、退钱、到账」。可覆盖 E2 中 5 条漏召里的 4 条。
2. **意图结构化输出**：让识别模型一次输出 `{intents: [...], primary: ..., supporting: [...]}`，替代「单标签 + 关键词补充」，从根上解决复合句落位到 `other` 的问题（E2 的 4 条澄清失败）。
3. **引入句序权重**：主 Agent 选择加入「首个诉求优先」或识别显式排序词（「分别处理」「都帮我看看」「先说…然后…」），修正 3 条角色颠倒。
4. **辅助 Agent 阈值化触发**：从「关键词命中即候选」改为「领域分 ≥ 0.3 且与主领域不同」，减少对词表的硬依赖。
5. **融合权重分段**：当 LLM 只输出大类且 Pattern 命中细粒度词时，把 Pattern 权重临时提到 0.5（L10 已证明有效）；同时用 few-shot 覆盖 `payment_issue` / `technical_crash` 这类高置信度误判（P06、L11、L12）。
6. **低置信度复合句策略**：`other` 且置信度 0.4～0.5 时不整句澄清，改为「部分澄清 + 保守双派发」，避免 4 条 C05/C07/C09/C18 式的直接退化。

## 九、复现方式

```bash
# 0) 启动协议转译 shim（Anthropic 客户端 ↔ DeepSeek OpenAI 兼容接口）
python -m evaluation.relay_shim            # 监听 127.0.0.1:18080

# 1) E1 三路意图融合
python -m evaluation.intent_fusion
# 2) E2 复合问题路由（49 条）
python -m evaluation.routing
# 3) E3 主辅协作（20 条 × 2 臂）
python -m evaluation.collaboration          # 中断后可加 --resume 复用已完成样本
python -m evaluation.collaboration --recompute  # 改了子诉求词表后，用已存回答重算覆盖并重跑裁判
python -m evaluation.collaboration --rejudge  # 只补评裁判失败的样本并回填
```

产物：

| 文件 | 内容 |
|---|---|
| `evaluation/results/intent_fusion_results.json` | E1 四组汇总、每类 P/R/F1、混淆矩阵、75 条逐题输出 |
| `evaluation/results/routing_results.json` | E2 汇总、按类型拆分、49 条逐题路由 |
| `evaluation/results/collaboration_results.json` | E3 两臂汇总、20 条逐题回答与覆盖、Judge 分数、Token 与延迟 |
