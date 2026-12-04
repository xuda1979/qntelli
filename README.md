# qntelli · 无极量智

**qntelli（无极量智）** 是一个面向 **量子计算科学与技术** 的智能体（agent）。
它能自动编写正确的量子算法代码、设计严谨的实验工作流、执行模拟并校验结果，
目标是让**首次通过率（one-shot pass rate）≥ 50%**。当前内置黄金样例的通过率为 **100%**。

本项目是一个专用的 harness（在底层模型 SDK 契约上定制的分身）：它通过
`claude -p huanxin -m dp4` 相同的端点与凭据与模型通信，并整体重命名为
量子计算领域的智能体。

---

## 📄 交付报告（重点）

本仓库的核心交付物是一份**面向可控核聚变的量子算法案例研究**报告，
展示了 qntelli 五步流水线在聚变科学问题族上的端到端工作流，
覆盖四个可精确验证的量子算法：

> **➡️ [《面向可控核聚变的量子算法案例研究》(2026-12-04)](reports/Fusion_Case_Study_20261204.docx)**

报告文件：[`reports/Fusion_Case_Study_20261204.docx`](reports/Fusion_Case_Study_20261204.docx)
（同时提供 Operator 汇总版：[`reports/QNTelli_Operator_Report_20261203.docx`](reports/QNTelli_Operator_Report_20261203.docx)）

报告内容涵盖聚变等离子体诊断与控制中最具代表性的四类信息处理任务，
以及 qntelli 为每个任务跑通的完整五步流水线
（问题建模 → 电路生成 → 成本/正确性优化 → 代码输出 → 远程模拟独立复核）：

| 聚变子问题 | 量子算法 | 校验判据 |
|------------|----------|----------|
| 破裂/不稳定性实时识别 | Grover 搜索 | 目标标记态为测量主峰 |
| 隐藏位串/结构提取 | Bernstein–Vazirani | 测得位串 == 隐藏秘密 |
| 能谱/本征值求解 | 量子相位估计（QPE） | 估计相位匹配目标本征相位 |
| 频谱分析/变换 | 量子傅里叶变换（QFT） | 全支撑 + 均匀叠加（TVD 阈值） |

报告中的**每一条渲染结论都来自可独立复算的真实校验或领域判据**，
而不是默认字符串或对上游未校验标志的盲拷贝——这是 qntelli 的核心可信契约
（见下文「验证器可靠性约定」）。

---

## 📄 交付报告（二）：可逆算术加速器案例研究

与上文干涉算法报告互补，本仓库还交付一份**面向可控核聚变的可逆算术加速器
案例研究**，展示 qntelli 优化器自动产生、并经**穷举校验 + Pareto 支配性证明**
认证的**多类可逆算术“发明”原语**——这正是容错量子计算机模拟等离子体
（或任何哈密顿量演化）时编译预算主要消耗的地方：

> **➡️ [《面向可控核聚变的可逆算术加速器案例研究》(2026-12-04)](reports/Fusion_Reversible_Accelerators_20261204.docx)**

报告文件：[`reports/Fusion_Reversible_Accelerators_20261204.docx`](reports/Fusion_Reversible_Accelerators_20261204.docx)

报告覆盖六类聚变相关原语，每一类都跑通五步流水线并在昆仑模拟机上独立复核：

| 聚变子问题 | 可逆算术原语 | 验证判据 |
|------------|--------------|----------|
| 越限/联锁报警判定 | 阈值比较器（`less_than`） | 全输入基态作用 `f^=[x<k]` 穷举 |
| 并行通道聚合计数 | 汉明权重（`popcount`） | 全输入权重写回 + 辅助位归零 |
| 冗余传感器三取二表决 | 多数表决（`majority`） | 全输入多数函数穷举 |
| 破裂先兆模板匹配 | 汉明距离（`hamming_distance`） | 全输入逐位距离穷举 |
| 多通道置信度加权融合 | 加权阈值（`weighted_threshold`） | 全输入加权和阈值穷举 |
| 安全运行带保护逻辑 | 区间阈值（`band_threshold`） | 全输入落入 `[lo,hi]` 判定穷举 |

每类原语都满足三重认证：**穷举正确**（所有输入下数据寄存器读回 `g(x)`、辅助位
全部归零）、**Pareto 有价值**（对同契约教科书参考在 ≥1 个资源轴上严格占优且无
回退）、**结构新颖**（与所有已比较基线归一化门序列不同）。构建脚本
[`reports/build_fusion_accelerators_report.py`](reports/build_fusion_accelerators_report.py)
在构建时实跑六条流水线、重新计算证书、并在发表前用**当前验证器契约**实时复核
持久化读回，任何不符即中止构建——与干涉报告同一套可信契约。

---

## 📚 技术深度报告与交付物索引

- **交付报告清单**：[`reports/README.md`](reports/README.md) — 规范化 `.docx`/`.pdf` 交付物、构建脚本与 PDF 生成方式。
- **SOTA 电路复现报告**：[`integrated/sota_quantum_circuits/REPLICATION_REPORT.md`](integrated/sota_quantum_circuits/REPLICATION_REPORT.md)
- **MIMO-OFDM 量子储备池结果报告**：[`integrated/sota_quantum_circuits/mimo_qrc/QRC_MIMO_RESULTS_REPORT.md`](integrated/sota_quantum_circuits/mimo_qrc/QRC_MIMO_RESULTS_REPORT.md)

---

## qntelli 能做什么

- **编写量子算法代码**：支持 **Qiskit**、**PennyLane**、**Cirq** 三种框架。
- **对照解析参考进行校验并静默自纠**，直到解 PASS（「一键」（one-enter）保证：
  你只会拿到已测试、可运行的代码，或一个诚实、不虚构的失败）。
- **内置已验证算法库**（每个算法都有解析参考 + 黄金解，因此即使完全离线、
  不调用模型也能完成一键校验）：

  | 算法族 | 验证器 |
  |--------|--------|
  | Bell / GHZ | 振幅概率（n-aware，任意比特数） |
  | 量子傅里叶变换（QFT） | 均匀叠加概率 |
  | Deutsch–Jozsa | 确定的常量/平衡结论 |
  | Grover | 请求的标记态为测量主峰 |
  | 期望值（`<Z>`、EstimatorV2） | 数值在容差内 |
  | **Bernstein–Vazirani** | 测得位串 == 隐藏秘密 |
  | **Swap test** | 相等/不等态下 ancilla=1 的期望概率 |
  | **量子相位估计（QPE）** | 估计相位匹配目标本征相位 |
  | **VQE（变分本征求解）** | 收敛能量接近精确基态能量 |
  | 均匀 / 态制备（state-prep） | 均匀叠加概率 |
  | 通用 / 测试驱动（`--test-file`） | 用户提供的 harness 必须通过 |

- **跨框架一键校验**：同一个算法可在 **Qiskit**、**PennyLane**、**Cirq** 中被请求并校验。
  解析参考是 SDK 无关的（概率/能量/相位是同一物理量）；harness 会挑选 SDK 特定的黄金解、
  对非 Qiskit 代码跳过 Qiskit-only 自动改写，并给出 SDK 感知的修复反馈。
  基础 Bell/GHZ 族在三种 SDK 中均有覆盖。
- **端到端设计实验工作流**：研究问题 → 电路 → 转译与资源估算 → 执行计划 →
  测量与后处理 → 分析 → 可复现打包。
- **QAS 智能体（线路寻优）**：在深度、两比特门数、保真度约束下搜索并评估候选电路实现
  （baseline + 各级转译优化），选出满足约束的最优候选。可独立使用
  （`qas_agent.py --qasm <file> --ref '{...}'`），也接入 orchestrator 作为
  `qc.circuit.transpile` 阶段，使「线路寻优 → 仿真 → 验证 → 报告」成为 Harness 中的真实步骤。
- **可逆算术“发明”原语（`quantum/pipeline/inventions.py`）**：把优化器自动产生、
  经穷举校验 + Pareto 支配性证明认证的**可逆算术原语**接入五步流水线，作为与
  干涉算法互补的一类交付。目前覆盖六族：阈值比较器（`less_than`）、汉明权重
  （`popcount`）、多数表决（`majority`）、汉明距离（`hamming_distance`）、
  加权阈值（`weighted_threshold`）、区间阈值（`band_threshold`）。自然语言问题
  经 `model` 步路由到对应族（`inv/<族名>`），`generate` 步附带真实
  `certify_innovation` 证书，`optimize` 步**重新推导**该证书，`code` 步把可逆线路
  （X/CNOT/Toffoli）直接导出为 OpenQASM 2.0，`simulate` 步在昆仑模拟机上对基态
  作用 `x→g(x)` 做独立复核。回归测试：
  `python3 quantum/tests/test_pipeline_e2e_inventions.py`。
- **模型硬件标准（离子阱设备）**：`quantum/hardware/` 是一套供应商中立的接口，
  可连接**真实**的囚禁离子量子计算机：IonQ Forte/Aria（gpi/gpi2/zz|ms 原生门）、
  Quantinuum H2/H1/Helios（phasedx/rz/zzphase）、AQT PINE（r/rz/rxx），均为全连接。
  三个显式执行层级（simulation / emulator / qpu）从不混为一谈：emulator 层运行
  **真实供应商编译器**并离线物理采样（Quantinuum pecos H2-1E、IonQ 原生门酉采样、
  AQT 离线 sim）；QPU 提交受**凭据 AND 主动选择（opt-in）**双重门槛（绝不隐式，因为消耗额度）。
  每个作业都追加到 `quantum/hardware/jobs.jsonl`，记录 device、tier、shots、status
  与 counts 哈希以便溯源。该层接入 orchestrator 作为 `qc.hardware.bind` + `qc.hardware.execute`
  阶段，使每个实验都能在离子阱设备上收尾：

  ```bash
  python3 quantum/hardware/standard.py --devices          # 设备目录
  python3 quantum/hardware/standard.py --check            # 各厂商能力检查
  python3 quantum/hardware/standard.py --run grover --device quantinuum:h2-1e
  # 离线已验证：Grover |101> 主峰=101 @ 0.778（解析 0.78）在 Quantinuum H2-1
  # 本地 emulator（供应商编译 + pecos）上，8/8 设备×算法矩阵全绿
  # （IonQ forte/aria、Quantinuum H2-1E、AQT PINE）
  ```
- **成果交付与经验沉淀（experience harvesting）**：每次求解结果（成功**与失败**）
  都记录到只追加的知识日志 `quantum/experience/samples.jsonl`，含算法、SDK、通过/失败、
  尝试次数、校验阶段与代码哈希。这些样本喂入知识库 / 训练池（蓝图 ⑤），
  并按 (算法×SDK) 聚合通过率：`python3 quantum/experience.py --report`。
  经验沉淀是失败安全的，绝不影响求解结果。
- **跟踪一次性通过率**（目标 ≥ 50%；当前黄金样例 100%），并通过
  `qntelli-solve --self-test` 打印 **(算法族 × SDK) 通过率看板**，
  让智能体度量自身跨框架的首次校验质量。
- 内置四个量子技能：`quantum-algorithm`、`quantum-experiment`、
  `quantum-validate`、`quantum-hardware`（经模型硬件标准访问离子阱设备）。

---

## 验证器可靠性约定（审计要点）

qntelli 的一条硬性契约是：

> **每一条被渲染进报告的结论必须等于可独立复算的真值**
> （`rendered claim == independently recomputable truth`）。

为守住这条契约，本仓库做了以下工程加固（均有回归测试锁定）：

- **单一共享漂移守卫**：模拟时记录的 `ok` 与报告路径重新推导的 `ok` 由同一个
  `orchestrator._reverify_persisted_ok` 计算；四个 builder 与 `report_gen` 全部委派给它，
  消除四处拷贝漂移。
- **逐 token 的 simulate-vs-reverify 一致性**：`test_verifier_parity.py` 对 7 个 token
  在「接受」与「拒绝」两个方向上都验证两条路径给出相同结论，并在存储标志与契约矛盾时**必须抛错**。
- **本地预检（local_check）重算而非抄写**：报告的「本地预检」结论通过同一共享守卫重算，
  不再盲拷贝 `code.json` 的持久化标志。
- **硬件校验不再「空集真空通过」**：`_discussion` 中 `all(...)` 对空 `checks` 会真空为 `True`，
  曾使 QPE（标量相位、`checks={}`）误宣称「在供应商编译 emulator 上复现解析参考」。
  现以 `bool(hw_checks)` 守卫，空校验诚实标注为「在 emulator 层如实报告」，两个方向均有回归测试。
- **literature_status / certified 溯源**：`literature_status` 全部来自真实谓词
  （`qpe_succeeds` / `dj_decision_ok` / `plan.anchor.status`）；`certified` 是真实评测器
  `Verdict.valid` 的忠实副本，抽查重算与持久化值逐字段一致。

---

## 安装

```bash
./install.sh
```

该脚本会编译独立 `qntelli` 二进制、写出默认 `qntelli.env`，并把 `qntelli`
包装器安装到 `PATH`。

### 连接默认值
qntelli 与 `claude -p huanxin -m dp4` 使用相同的 provider/endpoint/API key：
- Base URL：`HUANXIN_DP4_BASE_URL`（默认 huanxin dp4 ingress）。
- API key：来自 `~/.codex/secrets/huanxin.env` 的 `HUANXIN_DP4_API_KEY`。
- 模型：`dp4`。

设置 `QNTELLI_BASE_URL`、`QNTELLI_API_KEY`、`QNTELLI_MODEL`（或编辑
`qntelli.env`）即可覆盖。

---

## 使用

```bash
qntelli --print "write a 3-qubit GHZ circuit and verify it"   # 无头模式
qntelli                                                        # 交互式
```

### 一键求解器 —— 也支持对话式

```bash
qntellisolve "write a 3-qubit GHZ and verify it"   # 一次性，返回 VERIFIED 代码
qntellisolve --interactive                          # 多轮，类似 codex / claude-code
echo "write a Bell circuit" | qntellisolve          # 管道输入
```

`--interactive`（别名 `--repl`）会开启人类在环的会话：提问即得经 harness VERIFIED 的代码，
再追问（「改成 4 比特」「转成 PennyLane」）——前序轮次作为上下文传给模型。
内置命令：`!help`、`!last`、`!clear`、`!count`、`quit`。
会话中你永远看不到半成品尝试——只有通过测试的代码（或诚实的失败信息）。

### 量子技能（会话内调用）
- **`/quantum-algorithm`** —— 编写正确、可运行的量子代码（首次通过纪律）。
- **`/quantum-experiment`** —— 设计完整、可复现的实验工作流。
- **`/quantum-validate`** —— 模拟并校验代码；跟踪通过率。

---

## 量子 harness（`quantum/`）

```
quantum/
├── pipeline/orchestrator.py      # 五步流水线：model→generate→optimize→code→simulate
├── pipeline/inventions.py        # 六族可逆算术“发明”原语：路由/证书/导出/真值表
├── report_gen.py                 # 数据驱动报告生成（逐条结论复算校验）
├── harness/qntelli_validate.py   # 校验 + 通过率 harness（Qiskit/PennyLane/Cirq）
├── hardware/standard.py          # 离子阱设备（simulation/emulator/qpu 三层）
├── experience/                   # 经验沉淀（samples.jsonl 知识日志）
├── templates/
│   ├── experiment_workflow.md     # 分阶段实验设计模板
│   └── benchmark_entanglement.py  # 可运行的端到端示例实验
├── reference/
│   └── canonical-building-blocks.md # 首次通过代码的已验证构建块
└── benchmarks/                    # results.json（通过率数据库）
```

```bash
python3 quantum/harness/qntelli_validate.py bench    # 运行内置基准套件
python3 quantum/harness/qntelli_validate.py report   # 显示跟踪的通过率
python3 quantum/harness/qntelli_validate.py run file.py --sdk qiskit
```

### 运行测试套件

```bash
bash quantum/tests/run_all_tests.sh      # 全量绿套件
python3 quantum/tests/test_report_gen.py # 报告生成 + 验证器契约
python3 quantum/tests/test_verifier_parity.py  # 逐 token 一致性
python3 quantum/tests/test_pipeline_e2e_fusion.py       # 四类干涉算法 e2e
python3 quantum/tests/test_pipeline_e2e_inventions.py   # 六族可逆算术发明 e2e
```

---

## 架构说明

harness 依赖 `@anthropic-ai/sdk` 的运行时契约（`ANTHROPIC_*` 环境变量、
`CLAUDE_CODE_*` 主机标志、`~/.claude` 主目录）。qntelli 将所有面向用户的产品品牌
重命名为 **qntelli**，同时保留底层模型 SDK 所需的这些内部运行时标识符。
`qntelli` 包装器会透明地设置它们。
