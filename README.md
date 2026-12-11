# ETMamba

PyTorch implementation of **ETMamba: Event-Driven Time-Aware Mamba for Clinical Irregular Multivariate Time-Series Classification**. The release directory is named `ETMamba1211`.

ETMamba combines variable-specific temporal modeling with event-level and timestamp-group-level pathways. A variable-specific mixture of three temporal anchors conditions the local selective state transition. The two global pathways are combined through a single projection before patient-level classification.

## Installation

Use Python 3.10 or newer and a Linux environment with an NVIDIA GPU. Install a PyTorch build compatible with your CUDA environment, then install the model dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install packaging ninja wheel
python -m pip install causal-conv1d mamba-ssm --no-build-isolation
```

The model requires the compiled `mamba-ssm` selective-scan operator. CPU-only PyTorch is not sufficient for training this implementation. `requirements-mamba-cu124.txt` records a CUDA 12.4 dependency configuration; it is not a guarantee of compatibility with every compiler or GPU.

## Classification datasets

We evaluate on four clinical irregular multivariate time-series benchmarks. As in the [Hi-Patch classification benchmark](https://github.com/qianlima-lab/Hi-Patch#classification), PhysioNet denotes a reduced P12 cohort rather than a separate clinical database.

| Benchmark | Description | Original source |
| --- | --- | --- |
| P12 | Clinical classification using the first 48 hours of ICU observations | [PhysioNet Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/) |
| PhysioNet | Reduced P12 cohort for in-hospital mortality prediction | [PhysioNet Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/) |
| P19 | Early sepsis classification | [PhysioNet Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) |
| MIMIC-III | In-hospital mortality prediction | [MIMIC-III v1.4](https://physionet.org/content/mimiciii/1.4/) |

Access conditions differ by dataset. Obtain data directly from its original provider and comply with the applicable terms, credentialing, and data-use agreements. This repository does not grant data access or redistribute raw data, processed patient records, split indices, or checkpoints. Dataset-specific preprocessing and cleaning implementations are not included.

For the experiment-specific input files, label definitions, fixed splits, and reproduction materials, please contact the paper's corresponding author by email. Requests and any materials supplied remain subject to the original providers' access conditions; contacting the authors does not replace required data authorization. Without these materials, this repository alone does not reproduce the reported benchmark results.

## Training

Run commands from the repository root. With authorized event caches and fixed patient splits available locally:

```bash
python train.py \
  --dataset p12 \
  --cache data/cache/p12_events.npz \
  --split data/splits/p12.npy \
  --output-dir runs/p12_seed0 \
  --seed 0 --hidden-dim 96 --d-state 16 \
  --lr 0.001 --patience 10 --device cuda:0
```

Use `--dataset p12`, `physionet`, `p19`, or `mimic3`, with the matching inputs. Repeat with seeds 0-4 for a five-run evaluation. Other training settings can be inspected with `python train.py --help`. The example is a starting command, not a replacement for experiment-specific settings.

`train.py` fixes the SingleGlobalProjection architecture and calls the existing training implementation without changing its numerical operations. `train_event.py` retains the lower-level research interface for compatibility; its default architecture is not the release preset. Historical internal class and module names are retained to avoid breaking checkpoint compatibility.

Training uses training-split statistics and class weights, selects the checkpoint by validation AUPRC, and evaluates the restored checkpoint on the test split. Each output directory contains `best.pt` and `metrics.json`, including epoch history, AUROC/AUPRC, runtime, and training configuration. Do not share patient-derived outputs without checking applicable permissions.

## Input interface

The following describes the model-facing file format, not the dataset preparation or cleaning procedure:

- Event cache (`.npz`): `records`, `labels`, `record_ids`, `static`, and `var_names`.
- Each record contains aligned arrays `value`, `var`, `time`, `dt_global`, and `dt_var`; variable IDs index `var_names`.
- Split file (`.npy`): three arrays of patient indices in train, validation, and test order.

Object arrays are loaded with NumPy pickle support. Load only files obtained from a trusted source. Do not substitute a different label definition or interval convention when evaluating an existing checkpoint.

## Tests

```bash
python -m unittest discover -s tests -v
```

Some model tests use a reference scan to test tensor behavior. Passing those tests does not substitute for CUDA-kernel validation or a full benchmark reproduction. Torch-dependent tests are skipped when PyTorch is unavailable.

## Release status

This package contains no datasets, data-preparation scripts, private experiment logs, or test-ranked hyperparameter selection tools. Refer to the manuscript and authorized experiment materials for benchmark label definitions. The implementation's first observation/group interval uses time since origin; checkpoints and input files must use the same convention.

A code license has not yet been selected. Before public distribution, add the authors' chosen license and confirm that all contributors permit that license. Third-party dependencies retain their own licenses; a code license does not license the clinical data.
