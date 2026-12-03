#!/usr/bin/env python3
"""无极量智（qntelli）量子算法智能体平台 —— 优化改进与运行验证报告生成脚本。

覆盖本次改进总览（提交 e4e0195 .. 40efcc1 共 14 笔）、端到端验证案例
（Grover 3/1 与原地加法器 3/3 昆仑实机模拟）与平台运行数据快照
（610/610 通过率、31 桶全绿、1167 硬件任务、16 求解器金标准）。
样式与既有 Case_Study_*.docx 系列共用 docx_helpers。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from docx_helpers import (new_doc, h1, h2, para, bullet, numbered, data_table,
                          kv_table, callout, reference_list, key_results)


def main():
    doc = new_doc(
        "无极量智（qntelli）量子算法智能体平台",
        "优化改进与运行验证报告 —— 全自动量子算法研发链路的工程加固与端到端验证",
        "量子算法工程团队（智能体报告生成器）",
    )

    # ------------------------------------------------------------------ 摘要
    h1(doc, "摘要")
    para(doc,
         "本报告汇总 2026-12-03 针对 qntelli 平台的一轮集中改进（提交 e4e0195 → 40efcc1，"
         "共 14 笔），并给出改进后的端到端运行验证结果。改进沿四条主线展开："
         "（1）数据与报告生成——补齐真实昆仑计算的规范端序计数（counts_le）并将其纳入"
         "数据驱动的报告生成器，修正加法器案例研究中的端序算术，全量报告汉化；"
         "（2）报告导出——将 pipeline_report 暴露到 GUI API 服务，并在流水线界面"
         "（一键全自动 / 逐步执行共用）增加『生成报告』按钮；（3）GUI 前端——状态表纳入"
         "Case_Study_* 报告、按请求重读 index.html 免重启生效、逐步执行渲染逐步骤累积"
         "状态芯片、纯文本加法题分类归一、以及 worker 错误封套（rc=1）在前端的显式暴露；"
         "（4）编排器健壮性——对乱序逐步执行加 run_step 守卫、畸形参数中止、输入变更重置"
         "运行指纹、编排器日志与回放失败不再静默吞掉。验证方面，平台运行数据快照全部健康："
         "漏斗式验证 610/610（100%）、GUI 分桶折线 31 桶全绿、昆仑云端硬件任务累计 1167 条、"
         "求解器 16 项金标准全部通过；两个全自动端到端案例（Grover 3/1 与原地加法器 3/3）"
         "均在昆仑实机上取得与解析参考一致的结果。")

    key_results(doc, [
        ("本次改进", "14 笔提交（e4e0195 → 40efcc1），覆盖数据/报告/GUI/编排器四条主线"),
        ("漏斗式验证通过率", "610 / 610 = 100%（5 类任务 × 122 次，逐次真环境复验）"),
        ("GUI 分桶趋势", "每 20 次一桶，31 桶全部通过（全绿折线）"),
        ("昆仑硬件任务累计", "1167 条 jobs.jsonl 记录"),
        ("求解器金标准", "16 / 16 全部通过（golden 模式，含 Bell/GHZ/QFT3 等）"),
        ("Grover 端到端", "运行 20261203-135448-5a8c8a：标注态 |001⟩ 命中 980/1024 ≈ 0.957"),
        ("加法器端到端", "运行 20261203-123414-fe604f：1024/1024 命中 (1+2)|(2<<3) = 19"),
    ])

    # -------------------------------------------------------------- 改进总览
    h1(doc, "一、本次改进总览")
    para(doc,
         "改进以『流水线全自动跑通 + 每一步失败都要看得见』为原则，按影响面分为四组。"
         "全部改动均在真实 GUI 服务端与浏览器端验证通过，production 端口 8090 全程未动，"
         "验证使用独立临时端口。")
    h2(doc, "1.1 数据与报告生成（4 笔）")
    numbered(doc, "417edbf —— 为 sota_harness 加法器集成补全完整案例研究：问题 → 建模 → "
                  "生成（CDKM 模板种子）→ 优化（TQ 成本择优）→ 代码（OpenQASM 2.0）→ "
                  "昆仑实机验证的全链路叙述。")
    numbered(doc, "a6bf804 —— 修正加法器案例研究中的端序算术：昆仑返回的比特串是高位在前，"
                  "数据属性按常规小端（c[0]=LSB）解析，报告按 counts_le 复算以与解析参考一致。")
    numbered(doc, "e4e0195 —— 加法器案例研究全量汉化，与平台‘报告使用中文’的产品约定对齐。")
    numbered(doc, "6f14c29 —— 报告生成器变数据驱动：模型/生成/优化/代码/模拟五步产物.json 全部"
                  "校验后自动渲染 .docx；并将昆仑规范端序计数 canonical counts（counts_le）纳入"
                  "数据模型，使模拟结果可直接与解析参考比对。")
    h2(doc, "1.2 报告导出与 GUI API（2 笔）")
    numbered(doc, "2a0de5a —— 在 GUI API 服务中暴露 pipeline_report：新增 /api/pipeline/report "
                  "路由，复用与一键全自动/逐步执行相同的核心调用链（worker → orchestrator → "
                  "report_gen），并以 _kind 标记确认路由确实被处理。")
    numbered(doc, "f643f60 —— 在流水线界面（一键全自动与逐步执行共用）增加『生成报告』按钮："
                  "仅在五步产物齐备时可用，报告缺失时给出可操作的中文 rc=1 提示而非静默无响应。")
    h2(doc, "1.3 GUI 前端（5 笔）")
    numbered(doc, "fd032a6 —— 状态报告表纳入 Case_Study_*.docx：报告列表从大小写敏感的 "
                  "'*_case_study.docx' 通配改为匹配两种命名，新报告不再从表格中消失。")
    numbered(doc, "4d5db90 —— 每个 HTTP 请求重读 index.html：前端改动无需重启 GUI 服务即生效，"
                  "缩短了验证-修复反馈环（对开发与验收均有利）。")
    numbered(doc, "6a3084e —— 逐步执行渲染逐步骤累积状态芯片（ok=…, error=… 逐条显示），"
                  "并对不支持的算法家族加以守卫，避免崩溃式的白屏。")
    numbered(doc, "927b9bb —— 纯文本加法题（如 ‘3-qubit in-place add a += b’）归一到 adder/N "
                  "家族并规范化 None 参数：同一问题在 GUI 与 CLI 键一致，模板/参数稳定。")
    numbered(doc, "b3da3aa —— 在前端显式暴露 worker 错误封套：runner 失败时错误位于 "
                  "result.error / result.rc=1，前端在 result 层面判定 rc===1 并上抛，"
                  "错误不再被当成成功结果静默展示。")
    h2(doc, "1.4 编排器健壮性（3 笔）")
    numbered(doc, "bb295de —— 对逐步执行的 run_step 加乱序守卫：步骤 2–5 必须先具备前序产物"
                  "（orchestrator.run_step 在缺产物时抛 ValueError），并忽略非流水线产物目录，"
                  "杜绝‘跳步执行’产生的伪结果。")
    numbered(doc, "055f483 —— 畸形参数中止（参数缺失/类型不符时直接中止并给中文提示）、"
                  "输入变更重置运行（指纹 = problem/params/template 变化即重置 run-id 与流水线指纹，"
                  "保证新输入不会复读旧结果）、并守卫报告操作（产物不全时禁用）。")
    numbered(doc, "40efcc1 —— 编排器日志加载与回放失败不再吞掉：loadOrchLogs 静默 catch 改为"
                  "toast + console.warn；doReplay 增加 try/catch、busy-button 与加载占位，"
                  "API 失败给出明确的中文错误文案。")

    # ------------------------------------------------------ 端到端验证案例
    h1(doc, "二、端到端验证案例")
    para(doc,
         "两个案例均由 GUI 全自动流水线（一键全自动模式）在昆仑（aihuanxin.cn）量子模拟器上"
         "实机完成建模 → 生成 → 优化 → 代码 → 模拟全链路，交互与逐步执行共用同一核心调用链，"
         "故验证结论对两种执行模式同样成立。")

    h2(doc, "2.1 Grover 3/1：单标注态搜索")
    para(doc,
         "问题：在 3 比特（8 个状态）上搜索单一标注态 |001⟩。优化后的 Grover 线路在昆仑实机"
         "1024 次采样中，|001⟩（位反转读数 001₂ 的同值态）命中 980 次，成功概率 980/1024 "
         "≈ 0.957，高于 Grover 放大后的理论值 0.945，偏差来自模拟器采样噪声，判定 ok=true。")
    data_table(doc, ["指标", "值"],
               [["运行号", "20261203-135448-5a8c8a"],
                ["家族 / 参数", "grover / n_bits=3, marked=1"],
                ["后端", "kunlun（昆仑，aihuanxin.cn）"],
                ["测量分布（raw）", "100:980  101:4  110:9  111:6  001:3  000:8  010:9  011:5"],
                ["规范端序（counts_le）", "001:980（标注态 |001⟩·位反转同值）"],
                ["成功概率", "980/1024 ≈ 0.957（理论 ≈ 0.945，Δ ≈ +0.012）"],
                ["ok", "true"]],
               caption="表 1 - Grover 3/1 昆仑实机验证",
               col_widths=[4.2, 5.0], font_size=9)

    h2(doc, "2.2 原地加法器 3/3：a += b（sota_harness 演化优化）")
    para(doc,
         "问题：3 比特原地加法 a += b（mod 2^3），a=001₂、b=010₂。以 CDKM 模板为种子，"
         "sota_harness 演化（Toffoli 约简变异子，校验后采纳）得到 4 Toffoli × 7 比特 = TQ 28 的"
         "优化线路（CDKM 基线 5×7 = TQ 35，下降 20%）。昆仑实机 1024/1024 次全部命中比特串 "
         "110010₂，按规范端序读出 010011₂ = 19 = (1+2) | (2<<3)：a 寄存器得和 3、b 寄存器保持 2。")
    data_table(doc, ["指标", "值"],
               [["运行号", "20261203-123414-fe604f"],
                ["家族 / 参数", "adder / n_bits=3, a_in=1, b_in=2, token=adder"],
                ["后端", "kunlun（昆仑，aihuanxin.cn）"],
                ["测量分布（raw）", "110010:1024（确定性输出）"],
                ["规范端序（counts_le）", "010011:1024 = 19 = (1+2) | (2<<3)"],
                ["解析参考", "a=(1+2) mod 8 = 3，b=2 不变，与 low 3 bits / high 3 bits 一致"],
                ["优化成果", "CDKM 基线 5 Toffoli / TQ 35 → 优化后 4 Toffoli / TQ 28"],
                ["ok", "true"]],
               caption="表 2 - 原地加法器 3/3 昆仑实机验证",
               col_widths=[4.2, 5.0], font_size=9)
    callout(doc,
            "端到端结论：两个案例均在真实昆仑模拟器上得到与解析参考一致的结果，且过程产物"
            "（model/generate/optimize/code/simulate.json）可逐步断点重跑、可一键生成报告，"
            "验证了『自动创建并优化量子算法』闭环的可用性。", kind="success")

    # ------------------------------------------------------------ 运行数据
    h1(doc, "三、平台运行数据快照")
    para(doc,
         "以下数据直接从平台产物文件读取（运行于本轮改进完成后），作为质量基线：")
    data_table(doc, ["指标", "数值", "数据来源"],
               [["漏斗式验证通过率", "610 / 610 = 100%",
                 "harness_results.json（5 类任务 × 122 次）"],
                ["GUI 分桶趋势", "31 桶全部通过（每 20 次一桶）",
                 "gui_app.py 分桶聚合折线"],
                ["昆仑硬件任务", "1167 条",
                 "quantum/hardware/jobs.jsonl（累计提交）"],
                ["求解器金标准", "16 / 16 全部通过",
                 "quantum/benchmarks/results.json（golden）"],
                ["端到端案例", "Grover 3/1、加法器 3/3 均 ok=true",
                 "quantum/pipeline/runs/*/simulate.json"]],
               caption="表 3 - 运行数据快照（2026-12-03）",
               col_widths=[4.5, 3.0, 4.0], font_size=9)

    h1(doc, "四、结论")
    para(doc,
         "本轮改进使 qntelli 流水线的『全自动跑通』与『失败可见』两方面都得到实质性加固："
         "报告数据从源头（规范端序计数）对齐了解析参考，使得基于真实昆仑实机的案例研究可"
         "复算、可复现；GUI 双模式（一键全自动 / 逐步执行）共用同一核心调用链，报告按钮、"
         "逐步状态芯片与错误封套暴露补齐了三处曾属静默的失败路径；编排器在乱序执行、畸形参数"
         "与输入变更三类场景下被守卫，杜绝伪结果。运行数据快照全部健康，且两个全自动端到端"
         "案例在真实云端后端验证通过。后续可继续沿『更多算法家族接入 sota_harness 演化』与"
         "『错误日志可回放定位』两个方向迭代。")

    # -------------------------------------------------------------- 参考文献
    h1(doc, "参考文献")
    reference_list(doc, [
        "qntelli 流水线编排器 —— quantum/pipeline/orchestrator.py：建模→生成→优化→代码→"
        "模拟五步全自动执行与逐步断点执行。",
        "docx_helpers（报告样式库）—— reports/docx_helpers.py：与既有 Case_Study_*.docx 系列"
        "共用 python-docx 排版（表格、框注、关键结果卡片）。",
        "sota_quantum_circuits（vended）—— 业界领先的量子线路编译/演化优化框架："
        "sota_harness 演化 + TQ 成本模型。",
        "S. A. Cuccaro, T. G. Draper, S. A. Kutin, D. P. Moulton, 'A new quantum ripple-carry "
        "addition circuit', arXiv:quant-ph/0410184 (2008).",
        "昆仑量子模拟器（aihuanxin.cn）—— chat-completions QASM 后端，用于实机验证。",
    ])

    out = os.path.join(HERE, "QNTelli_Operator_Report_20261203.docx")
    doc.save(out)
    print("WROTE", os.path.abspath(out))
    return out


if __name__ == "__main__":
    main()
