# Phase 2 验证记录

结论：CPU JAX 的状态到动作移植通过约定的对拍门槛。3017 个不重复决策，
所有整数字段、关系码、转移码和 bf16 输入标量完全相同；精确特征最大相对
误差 1.115e-7；动作一致 3017/3017，非近平局分歧和近平局分歧均为零。

原始逐张量统计及夹具 SHA-256 在 [phase2-parity.json](phase2-parity.json)。
参考源码固定为 Epsilon `6a3698f`，阶段 1 为 `1007606`。Java jar 的 SHA-256
由再生成脚本校验。推理权重沿用外部 v760 文件，不加入源码包。

## 状态接口和实现位置

完整定义见 [state-schema.md](state-schema.md)。单席单决策用 int32/bool 的
固定数组：round[15]、scores[4]、hand[34]、hand_red[3]、riichi/ippatsu[4]、
initial_indicator[2]、events[128,10] 加 head/count、melds[4,4,5]、
legal[32,5] 加 count。摸牌从最后一个己方 DRAW 得到；合法动作保留引擎顺序。
公开日志保留整局，环可以物理回绕，不允许覆盖本局旧事件。

| 文件 | 行数 | 内容与 Java 对应 |
| --- | ---: | --- |
| epsilonjax/state.py | 281 | Observation、EventTable、TileCounts、SuitCanonicalizer；固定状态、计数、链接、安全牌与花色规范化 |
| epsilonjax/actions.py | 191 | AfterHand、PostCallDiscards、Twins、Prior；鸣后打牌、赤牌、代表、BASE、p0 和引擎动作映射 |
| epsilonjax/shape.py | 101 | HandShapeAnalyzer、ShapeTableLoader；表校验、向听、34 次有效牌 gather、闭式 HIT_WITHIN |
| epsilonjax/scoring.py | 359 | HandScoreEvaluator、WinningHandFacts、DecompositionFacts、YakuRules、FuCalculator、ScoreMath |
| epsilonjax/features.py | 300 | SeatFacts、ScoreLadder、WaitProjection、WinFacts、HanchanProgression、WinPointDeltas、PaoRules |
| epsilonjax/tokenizer.py | 368 | Tokenizer、InputSchema、InputWriter；全部字段、AGE、码、精确特征、掩码与布局 |
| epsilonjax/relations.py | 62 | RelationClass 与 23 种 MahjongTileRelation |
| epsilonjax/precision.py | 9 | Java 显式 double 算术所需的局部 fp64 上下文 |
| epsilonjax/policy.py | 23 | 可 jit/vmap 的 decide：状态到分数、合法下标和 engine_id |
| tools/java/StateExport.java | 102 | 导出独立状态数组；输入不含 HostBatch 特征或和了投影 |
| tools/java/ScoreProbe.java | 58 | 独立 Java 等待评分探针，基本点/翻/符 |
| tools/java/Export.java | 238 | 扩展原导出器，完整半庄与每决策导出 |
| tools/make_state_edges.py | 309 | 可再生成的罕见分支公开历史 |
| tools/regenerate_fixtures.py | 137 | 编译、校验和、分层小样本/完整半庄/罕见样本再生成 |
| tools/java/MjaiRequest.java | 71 | 原 MJAI 状态重建和引擎顺序，支持原始临时振听事实 |
| tools/check_state_parity.py | 243 | 分层统计、逐字段检查、近乎平分计数和来源去重 |
| tests/test_state_parity.py | 171 | 状态对拍、环回绕、外部 vmap、容量桶、评分与端到端接口 |

运行时设备部分包含全部分词、关系/转移编码、手形分析、役符分解与评分、
等待投影、点棒移动、效用、网络及选择。分解枚举使用每门最多 4 个、字牌
最多 1 个局部分解的完整 4×4×4×1 直积，另加七对/国士分支，无截断。
评分遍历等待 × 默听/立直 × 荣和/自摸 × 普通/赤。没有 NumPy 评分回退、
pure_callback、Java 运行时或私有评估器依赖。

主机工作仅为输入检查/组批、一次性表和权重读取、夹具与报告 I/O。
HIT_WITHIN 和 p0 用局部 fp64 对应 Java double，网络及 exact 输出保留 fp32。
6,751,626 字节的原始手形表随包分发，原 CRC32 受校验；LGPL-3 和 MIT 文本、
来源和修改说明保留在 NOTICE、LICENSES 和源码头。

## 数据和每层结果

大样本由 jar 自带 GameEngine 和四个 HeuristicPlayer 席位，以种子 760–763
打完四个半庄，取得全部 2974 个引擎决策。另含 8 个原录制请求和 35 个
罕见分支请求，共 3017 个唯一来源。它验证输入/策略数值一致性，不代表
已经做了学习策略的 512 半庄强度/顺位分布检验。

| 决策层 | 数量 | 整数/码逐元素完全相同 | exact 逐位相同率 | exact 最大绝对/相对误差 | 最大分数误差 | 动作一致 | 近平局 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| TURN | 2382 | 100% | 99.9610% | 9.537e-7 / 1.115e-7 | 9.537e-6 | 2382/2382 | 1589 |
| RESPONSE | 601 | 100% | 99.9730% | 4.769e-7 / 1.096e-7 | 3.875e-7 | 601/601 | 57 |
| CHANKAN | 1 | 100% | 100% | 0 / 0 | 0 | 1/1 | 0 |
| POST_CALL_DAHAI | 33 | 100% | 99.9490% | 1.193e-7 / 1.002e-7 | 6.427e-8 | 33/33 | 17 |

exact 的容差内通过率每层均为 100%；逐位相同率按实际静态填充数组统计。
所有 bf16 输入标量逐位相同。近平局定义为 Java fp32 原始合法动作前二名
间距 < 2e-3，共 1663 次，包含双胞胎造成的同分；其中分歧 0 次。
其它分歧 0 次。masked padding 的关系码不属于有效 token 对，未计入码比较。

小夹具共 59 行、55 个不同来源（原 24 行和新增 35 行有 4 个共同来源），
约 270 KiB。大语料保留在忽略的 .cache 中，脚本可以重新产生。
评分探针覆盖 589 个转移等待、1762 个方法/立直/赤牌组合；每一组合的
基本点、翻、符全部与 Java 完全相同，包括无役的零值输出。

罕见用例明确覆盖暗杠、加杠、大明杠、赤牌抢杠、岭上与延迟翻宝牌、
宝牌揭示后紧跟鸣牌的链接、chi/pon 多转移与食替、普通/赤牌选取、
双胞胎、双立直/一发前后、舍牌/同巡/立直持续振听、南四和西入荣和/自摸、
三元包牌（荣和与自摸）、本场 19/供托 17 的类别饱和、九种九牌、
七对/普通形歧义、九莲/国士/绿一色/字一色、海底河底及 101 事件日志。
原始临时振听的两个专项请求通过原引擎公开 API 设置该规则事实；其它历史
由 jar 的 MJAI 重建器和原动作生成器产生输入、合法动作与参考值。

## 再现和边界

README 列出完整命令。CPU、nice 19；JAX 报告脚本只用两个可用 CPU，
Java/PyTorch 的线程数为 1，串行生成与验证，没有提交集群作业。
27 项原/新增测试及后来加入的单一策略接口测试通过；最后一次状态专项
测试为 9/9。wheel 包含手形表、GPL/NOTICE/两种第三方许可证，sdist 同时
携带测试、夹具、Java 工具和报告。

没有发现影响 token、码、规则特征容差或动作选择的 Java 不可复现分支。
exact 的少量 fp32 舍入差异如上，并非逐位浮点一致。未验证 GPU 吞吐或
GPU 数值；CHANKAN 的专项样本仍只有一个，不能视为穷尽麻将全部局面。
Java 的公开 dora 接口只给每色“见过赤指示牌”的掩码，不标记重复同色
指示牌中哪一个为赤；导出器将该可观察掩码写在相应指示牌红色栏。
此位置歧义不会进入任何事件 token 或精确特征，输入适配器可保留真实赤牌位置。
