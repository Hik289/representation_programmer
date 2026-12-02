<h1 align="center">RepresentationBench</h1>

<p align="center">
  <strong>Evaluating how language models read, write, and repair raw artifacts.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-3da639" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&amp;logoColor=white" alt="Python 3.11">
</p>

![RepresentationBench workflow showing task prompts, model operations, independent checks, and optional feedback](assets/main_figure.png)

A source-code model can leave instruction encoding, file layout, and checksums to a compiler or serializer. **RepresentationBench** asks what happens when the model works directly with tensors, records, file bytes, and executable instructions. It tests whether models can follow a supplied specification and whether they can construct an artifact that passes independent structural and behavioral checks.

## Workflow

1. **Select a task and its representation.** Use a frozen task contract, public examples, and separate hidden tests. Some prompts supply a local schema or opcode map.
2. **Read, write, or repair.** Predict what a raw artifact does, emit a complete representation, or patch an existing artifact from a failure example.
3. **Validate the output.** Parse fields, compare decoded content, or run hidden tests. Native ELF execution uses a Linux sandbox.
4. **Apply a control or feedback round.** Change encodings while preserving the task, or return bounded validator diagnostics and check the next attempt.

## Install

Create a Python 3.11 environment for the release dependencies.

```bash
git clone https://github.com/Hik289/representation_programmer.git
cd representation_programmer
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Wasm and ELF validators use external tools. See [Running the code](docs/reproduction.md) for the toolchain and Linux x86-64 setup.

## Use

Start with the frozen data archive supplied separately with the paper, `representation-programming-data.tar.gz`. Extract it beside the checkout. Copy the data and saved results into the repository before running analyses that may update aggregate files.

```bash
tar -xzf ../representation-programming-data.tar.gz -C ..
cp -R ../representation-programming-data/data ../representation-programming-data/results .
python tools/rescore_e2.py --compare results/verified/e2_structure.json
```

The re-scorer reproduces field-recovery results for PNG, WAV, TLV, and Protobuf using saved model outputs. It makes no API calls. [Running the code](docs/reproduction.md) covers the other offline analyses, live experiment drivers, feedback runs, and plot generation.

## Configure

For live model runs, copy [the model configuration](configs/models.example.yaml) to `configs/models.yaml` and select a model accessible to your account. Supply provider credentials and any endpoint override through local environment variables. Offline checks need neither credentials nor endpoint access.

## Code Layout

| Path | Purpose |
| --- | --- |
| `common/` | Task definitions, inference client, and tool discovery |
| `generators/` | Canonical task generation and controlled corruptions |
| `validators/` | Structure checks, behavioral tests, and scoring |
| `experiments/` | One-shot, feedback, and multi-model experiment drivers |
| `analysis/` | Audits of saved outcomes and scoring conventions |
| `tools/rescore_e2.py` | Offline field-recovery re-scoring |
| `figures/` | Editable overview and plots from frozen results |

## Check the Code

```bash
python -m compileall -q common generators validators experiments analysis tools figures
for check in validators/validate_*.py; do python "$check" || exit; done
python tools/rescore_e2.py --help
```

## Citation

See [CITATION.cff](CITATION.cff) for the repository citation. The accompanying manuscript is *Beyond Weight-Space Programming: Direct Manipulation of Raw Artifacts*.
