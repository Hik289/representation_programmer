<div align="center">

<h1>Beyond Source Code</h1>

<h3>Can Language Models Program Raw Representations?</h3>

<p>
  <strong>RepresentationBench</strong> tests whether language models follow the rules of raw representations<br>
  and whether the artifacts they build actually work.
</p>

<p>
  <a href="#getting-started"><img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&amp;logoColor=white"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-3DA639"></a>
  <a href="#the-benchmark"><img alt="10 representation families" src="https://img.shields.io/badge/Representations-10_families-5FA2EE"></a>
  <a href="#results"><img alt="7 frontier models" src="https://img.shields.io/badge/Models-7_frontier_LLMs-2BB39A"></a>
  <a href="#the-benchmark"><img alt="Scored by independent validators" src="https://img.shields.io/badge/Scoring-independent_validators-8E6CC8"></a>
</p>

<p>
  <a href="#-overview"><b>Overview</b></a> &nbsp;·&nbsp;
  <a href="#-key-findings"><b>Key findings</b></a> &nbsp;·&nbsp;
  <a href="#-results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#-the-benchmark"><b>Benchmark</b></a> &nbsp;·&nbsp;
  <a href="#-getting-started"><b>Getting started</b></a> &nbsp;·&nbsp;
  <a href="#-reproducing-the-paper"><b>Reproducing the paper</b></a> &nbsp;·&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</p>

</div>

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Overview of RepresentationBench: a benchmark instance under a sampled format, matched interventions, and independent validation">
</p>
<p align="center"><sub><b>Overview of RepresentationBench.</b> (a) A semantic task encoded under a sampled format, with its written specification. (b) Matched interventions, each changing one factor. (c) The model reads, writes, or repairs the artifact; independent validators check structure and behavior.</sub></p>

## 📖 Overview

Computers do not run source code. They execute machine instructions, load network weights, decode binary files, and exchange encoded messages, and a toolchain of compilers, assemblers, encoders, and training loops stands between the code people write and the bytes machines consume. Recent work suggests that language models can bypass this toolchain and program raw representations directly. Two questions decide what such results mean: **does a success reflect the rules of the representation or a format recalled from pretraining, and does the resulting artifact actually work?**

**RepresentationBench** is built to answer both. Models read, write, and repair ten families of raw representations, from network weights and virtual-machine bytecode to executables, images, and text encodings. Three design choices make every result interpretable:

- **Sampled formats.** Every item uses a freshly sampled format and comes with a written specification, so a correct answer cannot come from a memorized byte pattern.
- **Matched interventions.** Each control changes exactly one factor: the bytes but not the function, the rules but not the bytes, whether the rules are given at all, or whether a familiar opcode contradicts them.
- **Independent validators.** Parsers, interpreters, sandboxes, and reference codecs check structure and behavior separately on sealed hidden tests. No model grades another model.

Together, these controls show which of three abilities limits a model: knowing *what* to compute, applying the *rules* of the representation, or producing the *exact bytes*.

## 🔥 News

- **[2026-12-05] 📄 Paper update.** The paper is now *Beyond Source Code: Can Language Models Program Raw Representations?* It combines the public-format study in this repository with the RepresentationBench core board from the [companion repository](https://github.com/Hik289/representation-bench) and evaluates seven frontier models.
- **[2026-12-05] 🧪 GPT-luna completes the six-model replication.** New runs with the original items, prompts, and validators fill its binary-reading (80.0%) and ELF-repair (40.0%) cells.
- **[2026-12-01] 🚀 Code release.** Task generators, independent validators, experiment drivers, and offline re-scoring for the public-format suite.

## ✨ Key findings

We evaluate seven frontier models from two providers: GPT-5.6-sol, -terra, and -luna (GPT-sol, GPT-terra, and GPT-luna below) and Claude Opus 4.8, Opus 4.6, Sonnet 4.6, and Haiku 4.5. Opus 4.8, Sonnet 4.6, and GPT-sol are the primary models.

### 1. Models follow the rules they are given

- **Random formats are as easy as familiar ones.** With a written specification, the three primary models read, write, and repair freshly randomized formats as well as familiar ones; in VM reading, the familiarity gap stays inside a 10-point equivalence margin on all six tasks.
- **Answers follow the rules, not the bytes.** Identical bytes read under two specifications receive two different answers, each correct under its own rules, and six models execute novel VM programs under randomized opcode maps with at least 90% exact outputs.
- **Without the rules, success collapses** on familiar and random formats alike.

<p align="center">
  <img src="assets/rule_following.png" width="100%" alt="Rule following: specification ablation, familiarity gap, same-byte rule flips, and novel VM programs under randomized opcode maps">
</p>
<p align="center"><sub><b>Rule following.</b> (a) Specification ablation for the three primary models. (b) Familiarity gap in VM reading, with 90% intervals and the 10-point equivalence margin. (c) Same-byte rule flips. (d) Exact outputs on novel VM programs under randomized opcode maps.</sub></p>

The pattern extends to four further VM tasks, where random formats with the specification stay within 3.3 points of familiar ones (left). Reading does not rely on labels either (right): GPT-sol predicts the behavior of raw weights, binary records, and encodings with 93–100% accuracy, against 4.4% for a random guess, and removing names or rewriting the artifact changes accuracy by at most 1.1 points.

<p align="center">
  <img src="assets/additional_vm_tasks.png" width="49%" alt="Success on four additional VM tasks under familiar and random formats">
  <img src="assets/reading.png" width="49%" alt="GPT-sol reading accuracy against trivial baselines and with cues removed">
</p>
<p align="center"><sub><b>Left:</b> four additional VM tasks (three-model mean, 40 items per task and model). <b>Right:</b> reading raw representations with GPT-sol: (a) behavior accuracy and two trivial baselines, (b) accuracy with names removed and after a behavior-preserving rewrite.</sub></p>

### 2. Exact construction is the bottleneck

- **Valid is not correct.** Every ELF file that GPT-sol writes in one shot is a valid executable, yet a third of them compute the wrong function.
- **The same failure across models.** Opus 4.8 emits a valid ELF container in most attempts but never a correct program unless extended thinking is on, and Haiku 4.5 already fails at the container. Four of six models never produce a decodable PNG, and more than half of GPT-sol's pixel-exact images carry an invalid checksum.
- **Semantics, not syntax.** When the model writes C and Clang compiles it, the same ELF tasks are solved almost perfectly: the model knows what to compute, but not how to encode it as native instructions.

<p align="center">
  <img src="assets/exact_construction.png" width="100%" alt="Exact construction: outcome decompositions for GPT-sol and for ELF and PNG writing across models, and pass rates by writing route">
</p>
<p align="center"><sub><b>Exact construction.</b> (a) Outcomes of GPT-sol's one-shot outputs. (b, c) Outcomes of ELF writing (50 items) and PNG writing (30 items) by model, three repeats each. (d) Hidden-test pass rate of GPT-sol by writing route, with 95% Wilson intervals.</sub></p>

### 3. Familiar surfaces leave narrow traces

- **The effect is narrow.** In a preregistered test over eleven byte families, both arms receive the same specification and only the byte differs: a familiar opcode or a random one. For the primary models, a single comparison survives Holm correction: Opus 4.8 on x86 `ADD` (`0x01`).
- **Operands, not operations.** Almost all of these errors apply the specified operation with the operands reversed; the familiar sum appears only 5 times in 1,200 test rows.
- **Formatting cues act as locators.** When corrupted weights are printed with a visibly different precision, models edit nearly all of them, against a third to a half once the trace is erased.

<p align="center">
  <img src="assets/familiar_cues.png" width="100%" alt="Familiar surfaces and formatting cues: misleading-minus-random accuracy across byte families, error types, x86 ADD accuracy by model, and corrupted weights edited">
</p>
<p align="center"><sub><b>Familiar surfaces and formatting cues.</b> (a) Misleading minus random reading accuracy for eleven byte families (filled: significant after Holm correction). (b) Error types of Opus 4.8 on x86 <code>ADD</code>. (c) x86 <code>ADD</code> reading accuracy of seven models. (d) Share of corrupted weights edited under three display conditions.</sub></p>

### 4. Verification changes the conclusions

- **Visible checks overstate correctness.** Almost every one-shot writing or repair output is a valid file and most pass the visible checks, yet about one in four fails the sealed hidden tests, and a permissive decoder accepts some PNG files with wrong checksums.
- **Feedback repairs most failures, cheaply.** One round of validator feedback adds about 17 points, fifty rounds bring pooled success close to 95%, and trajectories stop after fewer than four rounds on average.
- **Hard failures are rescued too.** GPT-sol repairs every ELF bug within ten rounds and, with field-level diagnostics, restores the exact pixels of every PNG image.

<p align="center">
  <img src="assets/verification_feedback.png" width="100%" alt="Verification and feedback: visible checks against hidden tests, cumulative success by feedback budget, and rescue of hard failures">
</p>
<p align="center"><sub><b>Verification and feedback.</b> (a) File validity, visible-check pass rate, and hidden-test pass rate of writing and repair outputs. (b) Cumulative success by feedback budget (320 tasks; band: 95% interval). (c) Cumulative success of rescue runs on GPT-sol's failure modes.</sub></p>

> **Takeaway.** Following a specification and building an exact artifact are distinct abilities. Language models can supply the semantics and follow the rules of a representation, while lightweight validators supply the exactness that public formats demand.

<a name="results"></a>

## 📊 Results

Success rate (%) on RepresentationBench. **Bold**: best per column; <ins>underlined</ins>: second best.

**Core board.** Mean over Read, Write, and Repair with the rules supplied (40 items per cell).

| Model | VM bytecode | Binary records | Encodings | Weights | **Avg.** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| GPT-sol | **100.0** | **97.5** | **91.7** | 85.8 | **93.8** |
| GPT-terra | <ins>95.0</ins> | 85.8 | <ins>68.3</ins> | **99.2** | <ins>87.1</ins> |
| GPT-luna | 92.5 | <ins>87.5</ins> | 50.8 | <ins>90.0</ins> | 80.2 |
| Sonnet 4.6 | 88.2 | 74.6 | 50.8 | 84.2 | 74.4 |
| Opus 4.8 | 78.3 | 62.5 | 54.2 | 75.0 | 67.5 |
| Opus 4.6 | 82.5 | 63.3 | 45.8 | 73.3 | 66.2 |
| Haiku 4.5 | 34.2 | 27.5 | 24.2 | 11.7 | 24.4 |

**Public-format replication.** One to three repeats per cell; truncated outputs count as failures.

| Model | Novel VM | Binary read | ELF repair | ELF write | PNG write |
| :--- | :---: | :---: | :---: | :---: | :---: |
| GPT-sol | **99.6** | <ins>78.3</ins> | **83.3** | **70.0** | **37.8** |
| GPT-terra | 90.4 | 75.0 | <ins>56.7</ins> | <ins>21.3</ins> | <ins>6.7</ins> |
| GPT-luna | 94.6 | **80.0** | 40.0 | 0.0 | 0.0 |
| Sonnet 4.6 | <ins>98.8</ins> | 70.0 | 0.0 | 0.0 | 0.0 |
| Opus 4.8 | 90.4 | 71.7 | 10.0 | 0.0 | 0.0 |
| Haiku 4.5 | 89.6 | 33.3 | 0.0 | 0.0 | 0.0 |
| *Mean* | *93.9* | *68.1* | *31.7* | *15.2* | *7.4* |

Every model executes novel VM programs under a supplied opcode map almost perfectly, yet only GPT-sol and GPT-terra write any correct ELF executable or PNG image, whose rules must be recalled from a public standard. Encodings, where every output byte must match, are the hardest core representation for five of the seven models.

<a name="the-benchmark"></a>

## 🧩 The benchmark

One library of 24 deterministic microtasks (arithmetic, comparisons, piecewise functions, aggregation, parity, and state transitions) is encoded as raw representations of ten kinds, so the same computation can appear as a small MLP, a VM program, a binary record, or a native executable. Each sampled format fixes an encoding and its written specification, such as opcode values, operand order, field order, and byte order. Three operations define what the model must produce:

- **Read.** Predict the behavior of an artifact on held-out inputs, or recover its fields under a supplied schema.
- **Write.** Emit a complete artifact, such as a tensor, a byte string, or an executable, that satisfies a behavioral contract.
- **Repair.** Given a corrupted artifact, its contract, and a failing example, return a byte patch or a parameter edit.

For hash and cipher artifacts, **Judge** replaces Repair and asks whether an integrity check holds or a decryption is feasible.

| Family | Rules | Operations | Independent check |
| :--- | :--- | :--- | :--- |
| Neural weights (MLPs) | supplied | Read · Write · Repair | NumPy forward pass |
| Binary records, TLV | supplied, sampled | Read · Write · Repair | separate parser |
| VM bytecode | supplied, sampled | Read · Write · Repair | second interpreter |
| Base64, UTF-8 | public or permuted | Read · Write · Repair | standard codecs |
| Protobuf | public | Read · Write · Repair | varint parser |
| ELF (x86-64), Wasm | public | Write · Repair | GNU `readelf`, WABT, sandbox |
| PNG, WAV | public | Read · Write | Pillow, `wave`, CRC-32 |
| Hash, cipher | public | Read · Write · Judge | reference code |

**Matched controls.** Each control pairs instances that differ in exactly one factor, and each one changes a conclusion that a single score would support.

| Control | Question | Finding |
| :--- | :--- | :--- |
| Remap | Are answers tied to memorized bytes? | Answers unchanged |
| Rule flip | Do models read the surface? | Both rules followed |
| Specification ablation | Do models recall the format? | Collapse without rules |
| Cue removal | Do models read labels? | Accuracy unchanged |
| Familiar cue | Do familiar opcodes interfere? | Operands reversed |
| Precision trace | Is there a shortcut? | Trace used as a locator |
| Hidden tests | Do outputs overfit the visible checks? | 1 in 4 outputs rejected |
| Strict CRC | Is the decoder too lenient? | Invalid checksums caught |

**Validation.** Gold answers come from the semantic source before encoding, and a second implementation recomputes them. Behavior is always judged on sealed hidden tests. An ELF file must parse under GNU `readelf` and then pass every hidden test in a filesystem- and network-isolated sandbox; a Wasm module must pass WABT validation and run correctly under Wasmtime; a PNG file is scored once for exact pixels and once for valid CRCs in every chunk. In the feedback condition, the validator returns a structural verdict, the number of public tests passed, and up to three failing cases, never the gold answer.

## 📁 Repository

This repository contains the **public-format suite** and its follow-ups: generators and validators for weights, binary records, encodings, PNG, WAV, TLV, Protobuf, Wasm, and ELF; the reading, writing, repair, feedback, and transfer experiments; the rescue runs; and the six-model replication. The **core board** and the targeted control studies (specification ablation, familiar and random formats, rule flips, the eleven-family opcode conflict, precision traces, and feedback budgets) are in the companion repository [**Hik289/representation-bench**](https://github.com/Hik289/representation-bench).

| Path | Contents |
| :--- | :--- |
| [`common/`](common) | Task library (24 integer functions), SHA-256 utilities, model client with a hard per-call timeout, tool discovery |
| [`generators/`](generators) | Deterministic task generators for every representation and the repair-bug injector |
| [`validators/`](validators) | Format validators and scorers, each with a self-check |
| [`experiments/`](experiments) | One driver per study, the rescue runs, and the multi-model replication |
| [`analysis/`](analysis) | Offline audits of saved outcomes and scoring conventions |
| [`anchors/`](anchors) | Generator determinism check |
| [`tools/`](tools) | Offline re-scoring of structure recovery from saved outputs |
| [`figures/`](figures) | Plotting scripts for the per-experiment figures |
| [`configs/`](configs) | Model configuration template |
| [`docs/`](docs) | [Full guide](docs/reproduction.md) to running and reproducing every experiment |

<a name="getting-started"></a>

## 🚀 Getting started

**1. Install.** Python 3.11 is required, and the ELF experiments need Linux x86-64.

```bash
git clone https://github.com/Hik289/representation_programmer.git
cd representation_programmer
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The Wasm and ELF validators also call WABT, Wasmtime, Clang, GNU `readelf`, and Bubblewrap. The [installation guide](docs/reproduction.md#installation) lists the versions used in the paper.

**2. Add the frozen data.** Unpack `representation-programming-data.tar.gz`, the data archive released with the paper, next to the checkout, then copy its data and results into the repository:

```bash
tar -xzf ../representation-programming-data.tar.gz -C ..
cp -R ../representation-programming-data/data ../representation-programming-data/results .
```

**3. Reproduce offline.** These commands re-score saved model outputs and make no API calls:

```bash
# validator self-checks
for v in validators/validate_*.py; do python "$v"; done
# structure recovery, re-scored from the saved outputs
python tools/rescore_e2.py --compare results/verified/e2_structure.json
# six-model replication tables, rebuilt from the raw logs
python experiments/multimodel/analyze_mm.py
```

**4. Evaluate a model (optional).** Copy the configuration template, set provider credentials in your local environment, and start with a smoke run:

```bash
cp configs/models.example.yaml configs/models.yaml
export OPENAI_API_KEY=...        # or ANTHROPIC_API_KEY for Claude models
python experiments/multimodel/run_mm.py --vendor openai --lanes 1 --plan smoke
```

> [!CAUTION]
> Model-written ELF files are untrusted. The validators run them only inside a Bubblewrap sandbox with an empty environment, no network, and CPU, memory, and file-size limits. See [ELF execution sandbox](docs/reproduction.md#elf-execution-sandbox) before running new experiments.

## 🧪 Reproducing the paper

The released archives contain the frozen inputs, saved model calls, and aggregate results, so every analysis runs offline. The results come from two repositories:

- **[representation-bench](https://github.com/Hik289/representation-bench)** recomputes the core board; the specification ablation, familiarity gap, and rule flips; the four further VM tasks; the familiar-cue and precision-trace studies; and the visible-check and feedback-budget analyses with `bash reproduce_tables.sh <data-dir>`.
- **This repository** produces the public-format replication, the novel VM programs, reading raw representations, exact construction, and the rescue runs with the drivers below. Paths are relative to `experiments/`, and each driver writes its aggregate to `results/verified/`.

| Study | Driver | Result |
| :--- | :--- | :--- |
| Reading | `e1_read/run_e1.py` | `e1_read.json` |
| Structure recovery | `e2_structure/run_e2.py` | `e2_structure.json` |
| Reading without cues | `e3_hidden_clues/run_e3.py` | `e3_hidden_clues.json` |
| Executable writing | `e4_executable_write/run_e4.py --enable_elf` | `e4_executable_write.json` |
| Encoded-file writing | `e5_encoding_write/run_e5.py` | `e5_encoding_write.json` |
| Repair | `e6_repair/run_e6.py` | `e6_repair.json` |
| Rescue runs | `*/rescue_*.py` | `rescue_*.json` |
| Replication | `multimodel/run_mm.py --plan full` | `multimodel_*.json` |

`multimodel/analyze_mm.py` rebuilds the replication tables from the raw logs without model calls. The [reproduction guide](docs/reproduction.md#running-the-experiments) lists every driver with its options, including the feedback, transfer, extended-thinking, and aliasing runs.

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@misc{song2026beyond,
  title        = {Beyond Source Code: Can Language Models Program Raw Representations?},
  author       = {Song, Xinyuan},
  year         = {2026},
  howpublished = {\url{https://github.com/Hik289/representation_programmer}}
}
```

## 📜 License

The code is released under the [MIT License](LICENSE).
