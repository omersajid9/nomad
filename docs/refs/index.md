# Kernel-compiler reference store

Annotated bibliography for NOMAD: the papers whose design decisions PKIR v0.1 adopts, each with the
spec anchors it supports and a local PDF where one exists, so the CUDA box and the Neuron box can
read them offline.

*Links and PDFs fetched 2026-11-01, with the agentic-compiler reading list added 2026-12-15. The ACM
DL returns 403 to non-browser clients: `triton`, `taso`, `tensorir` and `gpuverify` were
metadata-verified through their Crossref DOI records and are link-only, while `ave` and
`ai-native-kernel-language` were fetched as PDFs through a browser session. Every title, author list
and year below was fetched, not recalled.*

## Papers

### cake

```text
citation:  CAKE: Compiler-Agent Co-Design for Frontier Kernel Evolution — Zihao Ye, Yingyi Huang, et al. — arXiv:2608.12629 (2026)
link:      https://arxiv.org/abs/2608.12629
pdf:       pdfs/cake.pdf
why:       CAKE co-designs a typed, hardware-explicit schedule IR with the agent loop that rewrites kernels, and feeds verification results back to the agent as localized diagnostics. PKIR v0.1 takes that posture: roles, staged pipelines and capability-gated ops in the body (§3), and per-construct semantic contracts the harness hands back as located errors (§4).
spec:      docs/pkir-spec.md §3, §4
```

### kernelbench

```text
citation:  KernelBench: Can LLMs Write Efficient GPU Kernels? — Anne Ouyang, Simon Guo, et al. — arXiv:2502.10517 (2025)
link:      https://arxiv.org/abs/2502.10517 + https://scalingintelligence.stanford.edu/blogs/kernelbench/
pdf:       pdfs/kernelbench.pdf
why:       KernelBench makes compilation, correctness and speedup three separate criteria, each gating the next, over a fixed set of shapes with a 1e-2 tolerance. §5 keeps exactly that separation — structural slice/slot checks, then equivalence, then timing — and §1 scopes PKIR to the part of the stack those gates consume.
spec:      docs/pkir-spec.md §1, §5
```

### kernelbench-verified

```text
citation:  KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch? — Yunxiang Zhang, Ping Yu, et al. — arXiv:2607.16241 (2026)
link:      https://arxiv.org/abs/2607.16241
pdf:       pdfs/kernelbench-verified.pdf
why:       Re-auditing benchmark-passing kernels under stricter checks (hidden distributions, careful baselines) shows that a passing kernel can still be wrong. That is why §5 states the equivalence obligation per construct — zero padding contributes nothing, the store is bounds-checked, accumulation is fp32, the output is rounded once — instead of trusting a naive allclose, and why §8 fixes the tolerance as part of the oracle rather than as a knob.
spec:      docs/pkir-spec.md §5, §8
```

### tritorx

```text
citation:  Agentic Operator Generation for ML ASICs — Alec M. Hammond, Aram Markosyan, et al. (Meta/FAIR) — arXiv:2512.10977 (2025)
link:      https://arxiv.org/abs/2512.10977
pdf:       pdfs/tritorx.pdf
why:       TritorX drives generation with a linter, JIT compilation and a test harness in a finite state machine, targeting an accelerator behind an abstraction rather than one vendor's ISA. §2's limits-first document rules (unknown keys are schema errors, every failure reports its YAML line) and §5's localized defect reporting are the PKIR-side form of that same feedback loop.
spec:      docs/pkir-spec.md §2, §5
```

### tritonbench

```text
citation:  TritonBench: Benchmarking Large Language Model Capabilities for Generating Triton Operators — Jianling Li et al. — arXiv:2502.14752 (2025)
link:      https://arxiv.org/abs/2502.14752
pdf:       pdfs/tritonbench.pdf
why:       A differential-test harness organized as a shape table per operator, ragged and edge shapes included. §5 and §8 use the same convention: the worked example's acceptance oracle is the SHAPES table in tests/gpu/test_qkv_tile.py, whose ragged rows are M = 1, M and N not multiples of the tile, and K a multiple of 8 but not of 32.
spec:      docs/pkir-spec.md §5, §8
```

### proofwright

```text
citation:  ProofWright: Towards Agentic Formal Verification of CUDA — Bodhisatwa Chatterjee, Drew Zagieboylo, et al. — arXiv:2511.12294 (2025)
link:      https://arxiv.org/abs/2511.12294
pdf:       pdfs/proofwright.pdf
why:       ProofWright closes the loop between kernel synthesis and formal verification of the memory accesses and synchronization of the generated CUDA. §5's slice safety and slot discipline are the structural form of those obligations, discharged on the region itself instead of on an offline annotation pass over lowered code.
spec:      docs/pkir-spec.md §5
```

### tilelang

```text
citation:  TileLang: A Composable Tiled Programming Model for AI Systems — Lei Wang et al. — arXiv:2504.17577 (2025)
link:      https://arxiv.org/abs/2504.17577
pdf:       pdfs/tilelang.pdf
why:       TileLang separates dataflow (tiles, buffers, pipelined stages) from its realization (thread binding, layouts, tensorization, software pipelining). PKIR splits along the same seam: §3's buffers and body carry no device numbers, and placement holds every one of them, which is what makes §3's fallback rule meaningful — the same body lowers unchanged for a device whose placement block is empty.
spec:      docs/pkir-spec.md §3
```

### dnnfusion

```text
citation:  DNNFusion: Accelerating Deep Neural Networks Execution with Advanced Operator Fusion — Wei Niu et al. — arXiv:2108.13342 (2021)
link:      https://arxiv.org/abs/2108.13342
pdf:       pdfs/dnnfusion.pdf
why:       DNNFusion systematizes operator fusion with a taxonomy of fusion types, the graph-level layer the agent acts on. It sits above PKIR: §1 puts fusion plans in the action space above the IR, and §9's multi-region construct is the IR-side counterpart a fused plan compiles into, with the equivalence obligation stated across region boundaries.
spec:      docs/pkir-spec.md §1, §9
```

### mlir

```text
citation:  MLIR: A Compiler Infrastructure for the End of Moore's Law — Chris Lattner et al. — arXiv:2002.11054 (2020)
link:      https://arxiv.org/abs/2002.11054
pdf:       pdfs/mlir.pdf
why:       MLIR's layering argument — small dialectable IRs with explicit extension points instead of one universal IR — is why PKIR stays device-free and lets device instructions enter only as capability-gated ops. §2's extension discipline (one document form, unknown keys are schema errors, a canonical expression printer) is what keeps that layering from eroding as §9 widens.
spec:      docs/pkir-spec.md §2
```

### flashattention

```text
citation:  FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness — Tri Dao, Daniel Y. Fu, et al. — arXiv:2205.14135 (2022)
link:      https://arxiv.org/abs/2205.14135
pdf:       pdfs/flashattention.pdf
why:       FlashAttention shows that attention is a memory-hierarchy tiling problem, keeping a running softmax state in registers and masking the padded columns out of the row max and sum. §9's register-resident running state (max/sum with rescale) and its masking construct are exactly what PKIR must add before SDPA is organizable as a region; v0.1 stops short on purpose.
spec:      docs/pkir-spec.md §9
```

### flashattention2

```text
citation:  FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning — Tri Dao — arXiv:2307.08691 (2023)
link:      https://arxiv.org/abs/2307.08691
pdf:       pdfs/flashattention2.pdf
why:       FlashAttention-2's gain comes from how the work is partitioned across warps and blocks, with the numerics of v1 unchanged. That is placement, not body: two placements of one region must be numerically identical, which is why §3 confines every device number to placement and §5 makes "the placement's thread map partitions each tile move" an explicit obligation discharged by the differential test.
spec:      docs/pkir-spec.md §3, §5
```

### agentkernelarena

```text
citation:  AgentKernelArena: Generalization-Aware Benchmarking of GPU Kernel Optimization Agents — Sharareh Younesian, Wenwen Ouyang, et al. — arXiv:2605.16819 (2026)
link:      https://arxiv.org/abs/2605.16819
pdf:       pdfs/agentkernelarena.pdf
why:       AgentKernelArena runs complete agent workflows in isolated workspaces behind gated compilation, correctness and performance checks, then re-runs the kernels on input configurations the agent never observed. §5 makes equivalence a per-construct obligation for the same reason: correctness that holds only on the observed shapes is a hardcoded assumption, not an admitted kernel.
spec:      docs/pkir-spec.md §5
```

### ai-native-kernel-language

```text
citation:  A Novel AI-Native GPU Kernel Programming Language for Autonomous Kernel Tuning — Heng Shi, Xiaofeng Guan, et al. — ATC 2026; DOI:10.1145/3828523.3857041
link:      https://doi.org/10.1145/3828523.3857041
pdf:       pdfs/ai-native-kernel-language.pdf
why:       The paper's diagnosis is that a tuner confined to parameters inside a human-written skeleton never reaches warp specialization, pipeline topology or persistence mode, and that existing substrates give no compile-time answer when a configuration is infeasible. §3 exposes those decisions as body versus placement, and §2 turns infeasibility into a schema error that reports its line — the compile-time feedback the paper asks a language to provide.
spec:      docs/pkir-spec.md §2, §3
```

### ako-tech-report

```text
citation:  AKO: Agentic Kernel Optimization — Shuxiao Xie, Shuyang Xie, et al. — TLAIC/Fudan technical report (2026)
link:      https://tongminglaic.github.io/AKO/
pdf:       pdfs/ako-tech-report.pdf
why:       AKO separates the generic coding agent from the task harness — scoring, reference material, a benchmark adapter and an archive shared across rounds — and reports that the harness, not the model, is where the gains are. NOMAD's gates are that harness for PKIR: §5 fixes what a candidate is scored on and §8 fixes what a lowering must preserve, so the agent loop stays replaceable.
spec:      docs/pkir-spec.md §5, §8
```

### autokernel

```text
citation:  AutoKernel: Autonomous GPU Kernel Optimization via Iterative Agent-Driven Search — Jaber Jaber, Osama Jaber — arXiv:2603.21331 (2026)
link:      https://arxiv.org/abs/2603.21331
pdf:       pdfs/autokernel.pdf
why:       AutoKernel profiles a model, ranks bottlenecks by Amdahl impact, and gates every candidate through a five-stage correctness harness before any speedup is recorded. §5 and §8 keep the same order — structural checks and equivalence admit a kernel, timing only ranks admitted ones — so a fast wrong kernel cannot enter the search's score.
spec:      docs/pkir-spec.md §5, §8
```

### ave

```text
citation:  Ave: Guiding Agentic GPU Optimization Using Data-Flow Invariants — Haohui Mai, Xiaoyan Guo, et al. — SOSP 2026; DOI:10.1145/3830418.3843902
link:      https://dl.acm.org/doi/10.1145/3830418.3843902
pdf:       pdfs/ave.pdf
why:       Ave states data-flow invariants as compile-time guardrails and returns a concrete counterexample when a transformation breaks one, because end-to-end timing cannot localize which global constraint an optimization violated. §4's per-capability contracts and §5's slice/slot obligations are PKIR's version of that guardrail: the violation is named at the construct instead of inferred from a profile.
spec:      docs/pkir-spec.md §4, §5
```

### avo

```text
citation:  AVO: Agentic Variation Operators for Autonomous Evolutionary Search — Terry Chen, Zhifan Ye, et al. — arXiv:2603.24517 (2026)
link:      https://arxiv.org/abs/2603.24517
pdf:       pdfs/avo.pdf
why:       AVO replaces fixed mutation and crossover with a self-directed agent that proposes, repairs, critiques and verifies edits, and over a 7-day run finds attention kernels up to 3.5% beyond cuDNN and 10.5% beyond FlashAttention-4. That is the search-side case for §1's placement of structural rewrites in the action space above the IR: the wins come from edits a fixed operator set cannot express.
spec:      docs/pkir-spec.md §1
```

### contour

```text
citation:  Contour: Extensible Mapping Surfaces for Agentic Accelerator Kernel Generation — Ruijie Gao, Jirong Yang, et al. — arXiv:2608.00894 (2026)
link:      https://arxiv.org/abs/2608.00894
pdf:       pdfs/contour.pdf
why:       Contour replaces native-code generation with assignment over a typed mapping surface generated from the ISA, and a compiler-owned resolver completes each partial assignment and verifies it against the compiler default. PKIR splits the same responsibilities: the body is the verified program, every device number lives in `placement` (§3), and the legal domains come from the `DeviceSpec` rather than from the prompt (§10).
spec:      docs/pkir-spec.md §3, §10
```

### cudaforge

```text
citation:  CudaForge: An Agent Framework with Hardware Feedback for CUDA Kernel Optimization — Zijian Zhang, Rong Wang, et al. — arXiv:2511.01884 (2025)
link:      https://arxiv.org/abs/2511.01884
pdf:       pdfs/cudaforge.pdf
why:       CudaForge pairs a Coder with a Judge that reads Nsight Compute counters, so each revision is driven by measured hardware evidence instead of end-to-end timing. §5 is the structural form of that division: the agent receives a named defect — slice, slot, placement or equivalence — against the construct that caused it, instead of a single failed benchmark.
spec:      docs/pkir-spec.md §5
```

### geak

```text
citation:  GEAK: Introducing Triton Kernel AI Agent & Evaluation Benchmarks — Jianghui Wang, Vinay Joshi, et al. — arXiv:2507.23194 (2025)
link:      https://arxiv.org/abs/2507.23194
pdf:       pdfs/geak.pdf
why:       GEAK reports correctness and speedup as separate outcomes over a Triton kernel corpus, with compile failures counted as failures rather than as misses. §8's acceptance oracle keeps the same three criteria apart for the worked example, which is what lets a lowering defect and a performance regression be diagnosed differently.
spec:      docs/pkir-spec.md §8
```

### jaxbench

```text
citation:  JAXBench: Benchmarking Autonomous TPU Kernel Optimization — Arya Tschand, Charles Hong, et al. — arXiv:2607.20466 (2026)
link:      https://arxiv.org/abs/2607.20466
pdf:       pdfs/jaxbench.pdf
why:       JAXBench finds that curated target documentation raises per-sample correctness from 5.8% to 37.3% on Pallas, i.e. target-specific context dominates model scale on a sparsely documented DSL. §2's single-document form and §10's explicit `DeviceSpec` interface are how the device knowledge the agent needs travels in the artifact rather than in the prompt.
spec:      docs/pkir-spec.md §2, §10
```

### kernelbench-x

```text
citation:  KernelBench-X: A Comprehensive Benchmark for Evaluating LLM-Generated GPU Kernels — Han Wang, Jintao Zhang, et al. — arXiv:2605.04956 (2026)
link:      https://arxiv.org/abs/2605.04956
pdf:       pdfs/kernelbench-x.pdf
why:       KernelBench-X measures that 46.6% of correct kernels are slower than the eager baseline, and that more refinement raises compile rate while lowering average speedup. The separation of correctness from performance in §5 and §8 exists so neither can stand in for the other: an admitted kernel is correct, and only then is it timed.
spec:      docs/pkir-spec.md §5, §8
```

### kernelevolve

```text
citation:  KernelEvolve: Scaling Agentic Kernel Coding for Heterogeneous AI Accelerators at Meta — KernelEvolve Team, Meta — arXiv:2512.23236 (2026)
link:      https://arxiv.org/abs/2512.23236
pdf:       pdfs/kernelevolve.pdf
why:       KernelEvolve carries a persistent knowledge base of per-accelerator constraints and searches across Triton, CuTe DSL and diagnostic languages on NVIDIA, AMD and MTIA hardware. PKIR's answer to the same requirement is typed: every hardware fact the IR may use is one of §10's keys, and a capability the target lacks changes a realization, not the region (§8).
spec:      docs/pkir-spec.md §8, §10
```

### kernelfoundry

```text
citation:  KernelFoundry: Hardware-Aware Evolutionary GPU Kernel Optimization — Nina Wiedemann, Quentin Leboutet, et al. — arXiv:2603.12440 (2026)
link:      https://arxiv.org/abs/2603.12440
pdf:       pdfs/kernelfoundry.pdf
why:       KernelFoundry attacks mode collapse in iterative prompting with MAP-Elites quality-diversity search, co-evolving prompts and template-based parameter tuning, and emits SYCL as well as CUDA. The cross-platform result is the same bet as §1's portability contract: one kernel program retargeted by placement and capacities, not one program per vendor stack.
spec:      docs/pkir-spec.md §1
```

### maxkernel

```text
citation:  MaxKernel: Agentic Kernel Generation for TPUs — Shangkun Wang, Nina Cai, et al. — arXiv:2609.04523 (2026)
link:      https://arxiv.org/abs/2609.04523
pdf:       pdfs/maxkernel.pdf
why:       MaxKernel runs human-in-the-loop, autonomous and graph-search paradigms over a shared sub-agent pool for TPU kernels, with compiler feedback in every loop. It is the TPU-side evidence for §10's premise that what changes between devices is the spec, the realization and the limits — not the agent's job description.
spec:      docs/pkir-spec.md §10
```

### mlirbench

```text
citation:  MLIRBench: A Benchmark and Dataset for Compiler and Hardware-Aware Reasoning — Pranava Sai Maganti, Meghasyam Peddireddy, et al. — arXiv:2611.14881 (2026)
link:      https://arxiv.org/abs/2611.14881
pdf:       pdfs/mlirbench.pdf
why:       MLIRBench builds 1,768 execution-validated program pairs labelled EQUIV, DIVERGE or ERROR, and finds that strong semantic classification does not imply accurate prediction of execution behaviour. §5's equivalence gate is discharged by differential execution for that reason: a model's judgement that two programs agree is not evidence that they do.
spec:      docs/pkir-spec.md §5
```

### multikernelbench

```text
citation:  MultiKernelBench: A Multi-Platform Benchmark for Kernel Generation — Zhongzhen Wen, Zhongxin Liu, et al. — arXiv:2507.17773 (2025)
link:      https://arxiv.org/abs/2507.17773
pdf:       pdfs/multikernelbench.pdf
why:       MultiKernelBench spans 285 tasks across NVIDIA GPUs, Huawei NPUs and Google TPUs behind a modular backend abstraction, and reports poor generalization to the platforms with least training exposure. That abstraction boundary is PKIR's `DeviceSpec`: the region and its verification do not change when the backend does (§10).
spec:      docs/pkir-spec.md §10
```

### nki-agent

```text
citation:  NKI-Agent: Domain-Specific Fine-Tuning and Agentic Tool Use for Neuron Kernel Generation — Junjie Tang, Jun Huan, et al. — arXiv:2607.04395 (2026)
link:      https://arxiv.org/abs/2607.04395
pdf:       pdfs/nki-agent.pdf
why:       NKI-Agent is the Trainium-side case: no public data, benchmarks or tool-augmented agents for the target, so it combines domain fine-tuning with a compile-verify-fix loop. PKIR's trn2 column is `pending — NKI lowering task` for exactly this reason — §4 separates a capability's contract from its realization, so the device work is a lowering task, not a redesign of the region.
spec:      docs/pkir-spec.md §4
```

### ptx-lean

```text
citation:  Formalizing PTX in Lean to Prove GPU Kernel Correctness — Luk Koska, Tom Koska, Ben Koska — arXiv:2611.04447 (2026)
link:      https://arxiv.org/abs/2611.04447
pdf:       pdfs/ptx-lean.pdf
why:       The paper models PTX executions in Lean and proves WGMMA GEMM, FlashAttention and a three-kernel MoE pipeline, covering acquire-release, async operations and data-dependent control flow. §5 discharges obligations on the region and §8 requires every lowering to preserve them; a machine-checked PTX proof is the end-to-end check that the realization, not just the region, honours that contract.
spec:      docs/pkir-spec.md §5, §8
```

### ptxbench

```text
citation:  PTXBench: Evaluating and Adapting LLMs for GPU Kernel Optimization with Architecture-specific PTX — Genghan Zhang, Yixin Dong, et al. — arXiv:2608.17379 (2026)
link:      https://arxiv.org/abs/2608.17379
pdf:       pdfs/ptxbench.pdf
why:       PTXBench checks three things per candidate — correctness, whether the selected target instructions actually execute at runtime, and speedup — and finds the second does not imply the third. §4's contract column is what makes that distinction checkable before timing, and §8's realization rule is what keeps a substituted instruction from silently weakening an obligation.
spec:      docs/pkir-spec.md §4, §8
```

### tilebench

```text
citation:  TileBench: A Controlled Benchmark for Performance Evaluation and Bottleneck Diagnosis of Tile-Based Programming Models — Bowen Cui, Zhongchun Zhou, et al. — arXiv:2609.29067 (2026)
link:      https://arxiv.org/abs/2609.29067
pdf:       pdfs/tilebench.pdf
why:       TileBench compares Triton and cuTile on matched operator semantics and implementation structure, and finds the gap workload-dependent. That is the controlled form of the question §3 answers structurally: what a tile program states (buffers, stages, roles) is separable from how a model realizes it (thread maps, instruction selection), so a comparison can hold one fixed.
spec:      docs/pkir-spec.md §3
```

### tilecas

```text
citation:  TileCas: Cascading Kernel Development Across Programming Abstractions — Xinyu Xiao, Zihe Song, et al. — arXiv:2610.14740 (2026)
link:      https://arxiv.org/abs/2610.14740
pdf:       pdfs/tilecas.pdf
why:       TileCas lets an agent move a candidate across abstraction levels and maps correctness and performance feedback to actionable controls at each level. PKIR is deliberately one of those levels, and §5's localized defects are what a cross-level diagnosis needs in order to decide whether to stay in the tile IR or drop to placement.
spec:      docs/pkir-spec.md §5
```

### tirx

```text
citation:  TIRx: A Unified Tile Primitive ML Compiler Across Heterogeneous Backends — Bohan Hou, Hongyi Jin, et al. — ASPLOS 2027; arXiv:2601.19092 (2026)
link:      https://arxiv.org/abs/2601.19092
pdf:       pdfs/tirx.pdf
why:       TIRx makes execution scope and tensor layout explicit interfaces, so one tile primitive dispatches across GPU and accelerator backends. §3 keeps the same seam smaller — roles, staged tile buffers and placement — and §9 lists the layout transform as the construct v0.1 still owes before that comparison is complete.
spec:      docs/pkir-spec.md §3, §9
```

### together-compiler

```text
citation:  Together Compiler: Continual Compilation for AI Inference — Reyna Abhyankar, Dylan Lim, et al. — arXiv:2611.14681 (2026)
link:      https://arxiv.org/abs/2611.14681
pdf:       pdfs/together-compiler.pdf
why:       TKCC seeds its continual agent loop with a cost model that selects parallelism configurations, then optimizes the deployed engine rather than an offline kernel benchmark. §6 is that seed in PKIR form: bytes, FLOPs and an occupancy hint computed from the region and the `DeviceSpec` alone, so search starts from a defensible configuration instead of a random one.
spec:      docs/pkir-spec.md §6
```

### ucutlass

```text
citation:  Improving Efficiency of GPU Kernel Optimization Agents using a Domain-Specific Language and Speed-of-Light Guidance — Siva Kumar Sastry Hari, Vignesh Balaji, et al. — arXiv:2603.29010 (2026)
link:      https://arxiv.org/abs/2603.29010
pdf:       pdfs/ucutlass.pdf
why:       µCUTLASS shows a compact DSL plus a first-principles speed-of-light bound turns a 0.40× regression into a 1.27× speedup, and lets the bound prune trials that are near SOL. §6 is the analytic bound for a PKIR region — shared footprint, register footprint and FLOPs with no lowering in the loop — and §3 keeps the DSL small enough to learn in context.
spec:      docs/pkir-spec.md §3, §6
```

### triton

```text
citation:  Triton: an intermediate language and compiler for tiled neural network computations — Tillet, Kung, Cox — MAPL@PLDI 2019; DOI:10.1145/3315508.3329973
link:      https://doi.org/10.1145/3315508.3329973
pdf:       — (link-only)
why:       Triton introduced the tile-space program — operations over blocks of a tensor with the thread mapping left to the compiler. §3's tile-shaped buffers, tile-size symbols and role-annotated steps are PKIR's version of that prior art, with the mma warp tile kept in placement so the body stays device-agnostic.
spec:      docs/pkir-spec.md §3
```

### taso

```text
citation:  TASO: optimizing deep learning computation with automatic generation of graph substitutions — Jia et al. — SOSP 2019; DOI:10.1145/3341301.3359630
link:      https://doi.org/10.1145/3341301.3359630
pdf:       — (link-only)
why:       TASO generates candidate graph substitutions and verifies them before applying them, rather than trusting a hand-written rewrite set. §9's gated rewrites reuse that structure one level down: an agent-proposed region is admitted only after it passes §5's obligations and the differential test.
spec:      docs/pkir-spec.md §9
```

### tensorir

```text
citation:  TensorIR: An Abstraction for Automatic Tensorized Program Optimization — Siyuan Feng, Bohan Hou, et al. — ASPLOS 2023; DOI:10.1145/3575693.3576933 (arXiv:2207.04296)
link:      https://arxiv.org/abs/2207.04296 + https://doi.org/10.1145/3575693.3576933
pdf:       — (link-only)
why:       TensorIR makes tensorized schedules first-class IR — blocks, buffers, layouts and the loop structure over them — so that schedule transformations are mechanical rather than ad hoc. §3's tile/buffers/affine-slice trio is PKIR's deliberately smaller counterpart, and §9's thread-map construct is the piece v0.1 leaves to placement obligations instead of encoding.
spec:      docs/pkir-spec.md §3, §9
```

### gpuverify

```text
citation:  GPUVerify: a verifier for GPU kernels — Betts, Chong, Donaldson, et al. — OOPSLA 2012; DOI:10.1145/2384616.2384625
link:      https://doi.org/10.1145/2384616.2384625
pdf:       — (link-only)
why:       GPUVerify established barrier-aware, thread-modular reasoning for GPU kernels: data races and barrier divergence decided against a declared synchronization structure. §5's slot discipline — every read waits full, every write waits free, every participant of a role reaches each wait and signal — is that obligation in slot form, checked structurally on the region rather than on lowered CUDA.
spec:      docs/pkir-spec.md §5
```

## Blog posts and reports

### gimlet-formal-verification

```text
citation:  Formally Verifying AI-Generated GPU Kernels — Jubi Taneja, Tom St John, Natalie Serrino — Gimlet Labs blog (2026-07-08)
link:      https://gimletlabs.ai/blog/formally-verifying-ai-generated-kernels
pdf:       pdfs/gimlet-formal-verification.pdf
why:       Gimlet's argument is that numeric tests are a weak oracle for agent-written kernels and that formal verification has to complement them. That is §5's equivalence debate: the differential test over the SHAPES table is the admission gate today, and a formal check is what would let the gate tighten without writing a new reference implementation.
spec:      docs/pkir-spec.md §5
```

### hazy-retire-the-abstractions

```text
citation:  Retire the Abstractions — Stuart Sul, Chris Ré — Hazy Research blog (2026-08-05)
link:      https://hazyresearch.stanford.edu/blog/2026-08-05-retire-the-abstractions
pdf:       pdfs/hazy-retire-the-abstractions.pdf
why:       The post argues agents can now work at the CUDA and PTX level directly, so a DSL layer is overhead rather than leverage for megakernels. It is the standing counterargument to PKIR: the abstraction earns its place only where it carries verifiable semantics (§4 contracts, §5 obligations) that a raw PTX target cannot localize.
spec:      docs/pkir-spec.md §4, §5
```

### kda-blog

```text
citation:  KDA²: Kernel Design Agents optimize Kimi Delta Attention — Dongyun Zou, Yixin Dong, et al. — NVIDIA KDA blog (2026-09-27)
link:      https://nvlabs.github.io/kda/blog/2026-09-27-kda-for-kda/
pdf:       pdfs/kda-blog.pdf
why:       A field report from running an agentic system over a production linear-attention operator, with the verification and tuning loop around the agent doing most of the work. It is the operator-side evidence for §9's expansion path: attention is where agents spend their iterations, so online softmax, reductions and non-rectangular masks decide whether the region is organizable at all.
spec:      docs/pkir-spec.md §9
```

### kernelfalcon-blog

```text
citation:  KernelFalcon: Autonomous GPU Kernel Generation via Deep Agents — Laura Wang and the PyTorch Team at Meta — PyTorch blog (2025-11-05)
link:      https://pytorch.org/blog/kernelfalcon-autonomous-gpu-kernel-generation-via-deep-agents/
pdf:       pdfs/kernelfalcon-blog.pdf
why:       KernelFalcon reports 100% correctness across all 250 KernelBench tasks from a deep-agent architecture with hierarchical delegation and a deterministic control plane — the closest agent-harness prior art to `nomad agent`'s file-update loop. Like the other harness results here it reports correctness and speed, not construct-level defects, which is what §5 adds.
spec:      docs/pkir-spec.md §5
```

## Agentic-kernel projects and talks

- TileFoundry — https://github.com/tile-ai/TileFoundry (tile-level kernel synthesis framework; no paper)
- KDA repository — https://github.com/NVlabs/kda (Kernel Design Agents; code behind `kda-blog`)
- GPUMODE 109: TIRx and Axe Layout System — https://www.youtube.com/watch?v=nXRsasT1jIk
- GPUMODE 124: Helion with Agents & Megakernels — https://www.youtube.com/watch?v=5WoxAhvhJuU

## Toolchain references

- PTX ISA — https://docs.nvidia.com/cuda/parallel-thread-execution/
- CUDA C++ Programming Guide — https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html (its Warp Matrix Functions section is what the tensor-core row of the spec's §4 is checked against)
- CUDA Ampere tuning guide — https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html
- Nsight Compute — https://docs.nvidia.com/nsight-compute/
- Triton docs — https://triton-lang.org/main/index.html
- TileLang repository — https://github.com/tile-ai/tilelang
- AWS NKI samples — https://github.com/aws-neuron/nki-samples
