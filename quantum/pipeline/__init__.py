"""Pipeline package: end-to-end workflow executor for the qntelli harness.

Modules:
  kunlun      -- run OpenQASM circuits on the aihuanxin Kunlun quantum
                 simulator (bit-parallel cloud backend).
  orchestrator-- shared step list (real problem -> math modeling -> generate
                 -> optimize -> code -> simulate) with full-auto and per-step
                 execution, added by Task #3.
"""
