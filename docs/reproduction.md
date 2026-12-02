# Running the code

Can a language model read, write and repair programs that are stored in non-text representations,
such as neural-network weights, raw binary records, WebAssembly bytecode, x86-64 ELF executables,
and encoded files (PNG, WAV, Protobuf, Base64)? This repository contains the task generators,
validators, experiment drivers (E1–E8, the follow-up "rescue" runs and a six-model replication), analysis scripts and figure
scripts for the paper. Every model output is checked by a real tool: decoders, `wasm-validate` /
`wasmtime`, `readelf` plus sandboxed execution, or a NumPy forward pass. There is no LLM-as-judge.

The frozen task data, the per-call raw logs and the aggregated results are released separately in
the data package `representation-programming-data` (see its `DATA_README.md`).

## Repository layout

```
common/        shared helpers: task library (24 integer functions), SHA-256 utilities,
               subject-model call wrapper with a hard per-call timeout, tool lookup, API config
generators/    task-instance generators (one per experiment family) and the E6 bug injector
validators/    format validators and scorers, each with a self-check (python validators/<file>.py)
experiments/   one folder per experiment; run_eN.py is the main driver, rescue_* / rev* / var1_*
               are the follow-up runs
anchors/       anchor_2: generator determinism check (see "Reproducibility")
analysis/      offline analyses of raw logs (no model calls)
figures/       one script per paper figure (reads results/verified/*.json and results/raw/)
tools/         rescore_e2.py: re-score E2 from saved outputs (no model calls)
configs/       models.example.yaml (copy to configs/models.yaml)
```

## Installation

Linux x86-64 is required for the ELF experiments (the ELF artifacts are static x86-64 Linux
executables). Everything else is portable. The experiments were run on Ubuntu 20.04, Python 3.11.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

External command-line tools (versions used for the paper):

| Tool | Version | Used for |
|---|---|---|
| WABT (`wat2wasm`, `wasm-validate`, `wasm-objdump`) | 1.0.41 | building / validating WebAssembly |
| Wasmtime | 50.0.0 | executing WebAssembly (`wasmtime --invoke`) |
| clang | 23.1.6 | building reference ELF executables (generators, validators) |
| GNU binutils `readelf` | 2.34 | ELF header validation |
| bubblewrap (`bwrap`) | 0.4.0 | sandbox for executing model-written ELF files |
| GNU coreutils `timeout` | 8.30 | wall-clock limit around sandboxed runs |
| protoc (Protocol Buffers) | 36.2 | optional; was installed in the environment, not called by these scripts |

One way to get matching tool versions without root is conda-forge:
`conda install -c conda-forge wabt wasmtime clang`. `bwrap`, `readelf` and `timeout` come from the
system package manager (`apt install bubblewrap binutils coreutils`).

Tools are found on `PATH`. To use tools from a specific folder instead, set
`export REPPROG_TOOL_BIN=/path/to/bin`.

### Model access

The scripts support OpenAI Chat Completions-compatible and Claude Messages-compatible providers. Set connection details through local environment variables.

```bash
export OPENAI_API_KEY=...          # required for running experiments
export OPENAI_BASE_URL=...         # optional, for an OpenAI-compatible endpoint
export ANTHROPIC_API_KEY=...       # only for Claude subjects (multi-model run)
export ANTHROPIC_BASE_URL=...      # optional
cp configs/models.example.yaml configs/models.yaml   # sets the model id and retry policy
```

The paper evaluates `gpt-5.6-sol` with the server's default sampling parameters (temperature, top_p
and seed are not set by the client), one seed (20261123), a 600 s hard timeout per call in the rescue
runs, and at most 2 concurrent requests. Re-running gives different individual outputs: the paper
measures an estimated standard deviation of 3.19 successes per 50 under item independence (see `var1_elf_oneshot_repeat.json`).

## Data: use the frozen release

Extract the data archive alongside the repository. From the repository root, copy its `data/` and
`results/` folders into a clean checkout. The experiment and analysis scripts can update working copies of logs and summaries.

```bash
cp -R ../representation-programming-data/data ../representation-programming-data/results .
```

**The frozen files in `data/` with their SHA-256 manifests (`data/manifests/*.jsonl`) define the
benchmark used in the paper.** Regenerating them is not needed to reproduce any number.

### Regenerating task data (optional)

The generators **append** to their manifest, so write into a fresh folder, never into the frozen `data/`:

```bash
G=data_regen; mkdir -p $G/manifests
python generators/generate_weights.py   --out $G/weights    --manifest $G/manifests/manifest.jsonl --n_per_task 22
python generators/generate_binary.py    --out $G/raw_binary --manifest $G/manifests/manifest.jsonl --n_per_task 9
python generators/generate_encodings.py --out $G/encodings  --manifest $G/manifests/manifest.jsonl --n_per_task 5
python generators/generate_e2_structure.py --out $G/e2_structure --manifest $G/manifests/manifest_e2.jsonl
python generators/generate_e3_wasm.py      --out $G/e3_wasm      --manifest $G/manifests/manifest_e3.jsonl
python generators/generate_e4_tasks.py     --out $G/e4_tasks     --manifest $G/manifests/manifest_e4.jsonl
python generators/generate_e5_targets.py   --out $G/e5_targets   --manifest $G/manifests/manifest_e5.jsonl
python generators/inject_bugs_e6.py        --out $G/e6_bugs      --manifest $G/manifests/manifest_e6.jsonl   # needs clang, wabt, wasmtime, bwrap
python generators/generate_e8_transfer.py  --out $G/e8_transfer  --manifest $G/manifests/manifest_e8.jsonl
python generators/generate_e8v2_novel.py   --out $G/e8v2_novel   --manifest $G/manifests/manifest_e8v2.jsonl
```

Caveat: `generate_weights.py`, `generate_binary.py` and `generate_encodings.py` (variants > 0) seed
their random generators with Python's built-in `hash()`, which is salted per process
(`PYTHONHASHSEED`). Regenerating in a new process therefore produces different samples (596 of the
670 E1 samples change). `anchors/anchor2_reproducibility.py` only checks determinism within one
process. The same applies to two experiment drivers: `run_e3.py` (weights, randomized setting) and
`run_e8.py` (randomized and cross-representation arms), whose randomized prompts are drawn at run time.
The code is left unchanged on purpose so that it is exactly the code behind the released data. New
experiments should derive seeds from SHA-256 instead (as `rev1_binary_randomize.py` now does). Details
are in `results/verified/reproducibility_audit_20261128.md` in the data package.

## Running the experiments

All drivers read `data/manifests/*.jsonl`, log every call to `results/raw/<exp>/*.jsonl` and write the
aggregate to `results/verified/<exp>.json`. Most drivers resume from an existing raw log. Drivers that expose `--limit` accept a small item count for a smoke run. Inspect the relevant driver's `--help` before starting a new run.

| Exp. | What it measures | Command |
|---|---|---|
| E1 | reading: infer the function stored in weights / binary records / encodings | `python experiments/e1_read/run_e1.py` (baseline, no model calls: `python experiments/e1_read/baseline.py --out_json results/verified/e1_baselines.json`) |
| E2 | structure recovery: field offsets / lengths / values of PNG, WAV, TLV, Protobuf | `python experiments/e2_structure/run_e2.py` (baseline: `experiments/e2_structure/baseline.py`) |
| E3 | hidden-clue reading: full vs. reduced vs. randomized presentation | `python experiments/e3_hidden_clues/run_e3.py`; binary randomized row (record-order-only): `python experiments/e3_hidden_clues/rev1_binary_randomize.py` |
| E4 | executable write: WASM, ELF, weights that implement a function | `python experiments/e4_executable_write/run_e4.py --enable_elf` |
| E5 | encoded-file write: PNG, WAV, Base64 and other encodings | `python experiments/e5_encoding_write/run_e5.py` |
| E6 | repair of corrupted weights / WASM / ELF / Protobuf (patch-based for ELF/WASM) | `python experiments/e6_repair/run_e6.py` |
| E7 | multi-round feedback (single trajectory, budgets 0/1/10/25/50) | `python experiments/e7_feedback/run_e7.py` |
| E8 | cross-representation transfer and randomization controls | `python experiments/e8_transfer/run_e8.py`; novel-task 2×2 control: `python experiments/e8_transfer/rev2_novel_run.py` |

Follow-up ("rescue") runs:

| Run | Command | Result file |
|---|---|---|
| R1a: PNG write with stored (uncompressed) zlib allowed | `python experiments/e5_encoding_write/rescue_png_run.py` | `rescue_r1_png.json` |
| R1a failure diagnosis | `python experiments/e5_encoding_write/rescue_r1a_diag.py` | `rescue_r1_png_diag.json` |
| R1b: PNG write with field-level CRC feedback (names the wrong field, never gives the value) | `python experiments/e5_encoding_write/rescue_r1b_crc_feedback.py` | `rescue_r1b_png_crc_feedback.json` |
| R2: ELF repair with feedback | `python experiments/e6_repair/rescue_elf_feedback.py` | `rescue_r2_elf.json` |
| R3: ELF write, feedback budget up to 25 | `python experiments/e4_executable_write/rescue_r3_elf_budget25.py`; stop-at-first-public-pass analysis (no model calls): `python experiments/e4_executable_write/r3_stop_on_public.py` | `rescue_r3_elf_budget25.json` |
| R4: E2 PNG structure recovery with field-name feedback | `python experiments/e2_structure/rescue_r4_png_field_feedback.py` | `rescue_r4_e2_png_field_feedback.json` |
| var1: two repeated one-shot ELF passes (run-to-run variance) | `python experiments/e4_executable_write/var1_elf_oneshot_repeat.py --rep A` and `--rep B` (run in parallel), then `--aggregate` | `var1_elf_oneshot_repeat.json` |

Multi-model replication (H0.mm): six subject models (`gpt-5.6-sol`, `gpt-5.6-luna`, `gpt-5.6-terra`,
`claude-opus-4-8`, `claude-sonnet-4-6`, `claude-haiku-4-5`) on five task sets that re-use the original
prompts, validators and scorers unchanged (imported from the drivers above):

| Task set | Samples | Replicates |
|---|---|---|
| E4 ELF one-shot write (R3 sample set) | 50 | 3 |
| E5 PNG one-shot write (compressed, original setting) | 30 | 3 |
| E8 novel VM programs, standard vs. random opcode table | 60 x 2 | 2 |
| E6 ELF one-shot repair (R2 sample set) | 30 | 1 (GPT side: sol and terra only) |
| E1 binary direct read (stratified by task) | 60 | 1 (GPT side: sol and terra only) |
| E8 aliasing control: same 60 novel programs under two extra opcode tables (sequential 0xA1-0xA7, not aliased; unordered permutation of 0x01-0x07, aliased) | 60 x 2 | 1 |
| Extended-thinking control (Claude models only): E4, E5, E6 with extended thinking on (budget 16000 / 16000 / 8000 tokens) vs. off, both arms per item in the same run | 50 / 30 / 30 x 2 | 1 |

```bash
python experiments/multimodel/run_mm.py --vendor openai --lanes 1 --plan smoke
python experiments/multimodel/run_mm.py --vendor openai --lanes 1 --plan full
python experiments/multimodel/run_mm.py --vendor anthropic --lanes 1 --plan full
python experiments/multimodel/analyze_mm.py      # -> results/verified/multimodel_*.json (no model calls)
python experiments/multimodel/verify_anomalies.py  # label / extraction / patch checks (no model calls)
# Extended-thinking control for the Claude models (H0.mm.think; plan frozen in experiments/multimodel/think_plan.json)
python experiments/multimodel/run_mm.py --vendor anthropic --lanes 2 --plan think   # E4/E5/E6, thinking on vs off, same run
python experiments/multimodel/run_mm.py --vendor anthropic --lanes 2 --plan think_rep   # opus E4, replicates 2-3 (think_rep_plan.json)
python experiments/multimodel/review_checks.py   # hex-extraction check, intermediate-ELF search, duplicate-record views (no model calls)
# E8 aliasing control (2x2: sequential vs. unordered opcode table x operand/opcode aliasing)
python generators/generate_e8v3_alias.py          # -> data/e8v3_alias (frozen copy is in the data package)
python experiments/multimodel/run_mm.py --vendor openai --lanes 1 --plan e8alias
python experiments/multimodel/run_mm.py --vendor anthropic --lanes 1 --plan e8alias
```

Each call stores the full prompt, the raw output, per-attempt ISO timestamps, latency and token counts.
Failed model calls record the exception type and HTTP status when available.
Claude calls use `max_tokens=16000`; the GPT client sets no explicit output cap (as in the original runs). Truncated
outputs are reported both excluded from the denominator and counted as failures. `analyze_mm.py` reports,
per cell, the per-replicate pass counts, mean and min-max over replicates, a 95% bootstrap interval with
the sample as resampling unit and a second one with the task cluster as resampling unit, replicate
agreement (Cohen's kappa), and for E8 the operand/opcode aliasing statistics used in the paper.

Call outcomes are classified as `valid_success`, `valid_failure` or `invalid_environment`.
`invalid_environment` means only an empty API return, a timeout/connection error or a tool crash. It
is excluded from denominators and reported separately. An invalid artifact written by the model is a
`valid_failure`. Truncated outputs (`finish_reason == "length"`) are reported separately.

## Re-scoring from the frozen data (no model calls)

```bash
for v in validators/validate_*.py; do python $v; done           # validator self-checks
python tools/rescore_e2.py --compare results/verified/e2_structure.json
python analysis/e8_tlv_order_audit.py                           # E8 Protobuf->TLV failure audit
python experiments/multimodel/analyze_mm.py                     # multi-model tables from the raw logs
```

`rescore_e2.py` re-scores every saved E2 model output with the current scorer and checks the result
against `table_corrected_scorer` in the released `e2_structure.json`. That table is the one used in the
paper. The scorer fix is described in the `scorer_fix_20261128` field of that file. The other drivers
also re-use valid saved records when re-run on an existing raw log, so they can re-aggregate without
new calls.

## Re-drawing the figures

```bash
pip install matplotlib
for f in figures/fig*_code.py; do python $f; done     # writes figures/figN_*.pdf / .png
```

The result plots read the released summaries and raw logs. Run `python figures/draw_overview.py` to generate the schematic independently of the data.

## ELF execution sandbox

Model-written ELF files are untrusted. `validators/validate_e4_artifacts.py` runs each one as

```
env -i timeout 6 bwrap --unshare-all --die-with-parent --tmpfs /t --ro-bind <elf> /t/prog \
     --proc /proc --chdir /t /t/prog <args>
```

The launcher imposes limits of 2 s CPU, 256 MB address space and 1 MB file size. The sandbox starts with an
empty environment and separate network, PID and IPC namespaces (`--unshare-all`). The read-only ELF
mount is the only host file exposed. Requirements:

- `bwrap` must be able to create user namespaces (check with `bwrap --unshare-all --ro-bind / / true`).
  Some distributions disable unprivileged user namespaces
  (`sysctl kernel.unprivileged_userns_clone=1` on Debian/Ubuntu kernels that have it).
- Only static, freestanding ELF files are supported, since no libraries are mounted inside the sandbox.
  WebAssembly is executed by Wasmtime, which is itself a sandbox.

The sandbox covers native artifact execution. Run model-backed compiler and validator experiments in a dedicated environment when processing untrusted outputs.

## License

The code is available under the [MIT License](../LICENSE).
