# ETMamba

PyTorch code for **ETMamba: Event-Driven Time-Aware Mamba for Clinical Irregular Multivariate Time-Series Classification**.

The model encodes irregular observations as events, models each variable with a three-anchor temporal clock, and combines event-level and timestamp-group-level scans through a single global projection. This release contains only ETMamba and its supporting components, with no alternative model or ablation switches.

## Installation

Use Python 3.10 or newer, Linux, and an NVIDIA GPU. First install a CUDA-enabled PyTorch build compatible with your GPU and CUDA toolkit. Then install the dependencies:

```bash
python -m pip install packaging ninja wheel
python -m pip install -r requirements.txt --no-build-isolation
```

`mamba-ssm` and `causal-conv1d` may require compilation. A compatible NVIDIA driver, CUDA toolkit, and C++ compiler are system prerequisites, not Python packages. The single `requirements.txt` lists dependency ranges; it is not an exact snapshot of the original experiment environment.

## Datasets

Following the organization of the [Hi-Patch classification benchmark](https://github.com/qianlima-lab/Hi-Patch#classification), the four benchmarks and their original sources are:

| Benchmark | Description | Source |
| --- | --- | --- |
| P12 | Clinical outcome classification from ICU observations | [PhysioNet Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/) |
| PhysioNet | Reduced P12 cohort for in-hospital mortality prediction | [PhysioNet Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/) |
| P19 | Early sepsis classification | [PhysioNet Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) |
| MIMIC-III | In-hospital mortality prediction | [MIMIC-III v1.4](https://physionet.org/content/mimiciii/1.4/) |

Obtain data from the original providers and comply with their applicable access requirements and data-use agreements. This code does not grant access to any clinical database. Raw data, processed patient records, fixed splits, checkpoints, and dataset-specific preprocessing and cleaning implementations are not distributed here.

For experiment-specific label definitions, authorized input files, fixed splits, and reproduction materials, please contact the paper's corresponding author by email. Any materials supplied remain subject to the original providers' permissions; contacting the authors does not replace required data authorization. This repository alone is not sufficient to reproduce the reported benchmark results without those inputs and settings.

## Training

From the repository root, place authorized inputs at `data/p12.npz` and `data/p12_split.npy`, then run:

```bash
python train.py --dataset p12
```

Replace `p12` with `p19`, `physionet`, or `mimic3` and supply the matching files. For a different seed or input location:

```bash
python train.py --dataset p12 --seed 1
python train.py --dataset p12 --cache data/custom.npz --split data/custom_split.npy
```

Default settings are hidden size 96, state size 16, three anchors, learning rate 0.001, batch size 32, dropout 0.1, maximum 50 epochs, and early-stopping patience 10. Use `python train.py --help` for overrides. These defaults are examples, not verified dataset-specific settings for reproducing the paper's table. Use seeds 0-4 for a five-run comparison.

Results are saved under `runs/<dataset>/seed<seed>/`: `config.json`, `best.pt`, and `metrics.json`. Nonempty output directories are rejected to avoid overwriting runs. Normalization, positive-class weighting, and anchor quantiles use the training split only. Checkpoint selection uses validation AUPRC; test evaluation follows restoration of the selected checkpoint. AUPRC is computed as average precision with scikit-learn. Timing and peak memory fields describe training, including validation; they are not fresh-process inference memory measurements.

## Input contract

The model-facing file format is documented here without dataset-specific preparation or cleaning steps:

- Cache (`.npz`): `records`, binary `labels`, `record_ids`, two-dimensional `static`, and `var_names`.
- Each record: aligned one-dimensional arrays `value`, `var`, `time`, `dt_global`, and `dt_var`. Variable IDs index `var_names`. Event times and intervals must use a consistent unit, hours for the clinical experiment inputs.
- Events must be chronologically ordered. Equal-time events retain separate positions and use a deterministic variable-index tie break in the experiment inputs. The event scan is not permutation-invariant within a timestamp.
- The first global interval and each variable's first interval must be zero; remaining intervals must match event times. Invalid inputs are rejected, not silently rewritten. Every patient needs at least one event. Static features may have zero columns.
- Split (`.npy`): disjoint, nonempty arrays of patient indices in train, validation, test order. Both classes must occur in each split.

Load only trusted input files: NumPy object caches and saved checkpoints use pickle-based deserialization.

## Implementation notes

All three pathways use the paper's additive effective step: `clip(softplus(base) + softplus(rate) * clock, 1e-4, 5.0)`. The variable clock mixes three shared anchors logarithmically spaced between pooled positive training-interval P5 and P95, with variable-specific softmax weights. Global clocks use `log1p(interval)`. The first retained group interval is zero. Group tokens combine single-query variable-aware attention, mean, maximum, and log group size; groups require at least two distinct variables. Readout combines time-aware event pooling, the final event-scan state, averaged terminal variable states, and static features.

**This is a paper-aligned revision, not a numerically identical repackaging of the earlier research code.** It corrects the global time-step parameterization and zero-first-interval convention, removes redundant pathway normalization and unused model branches, and consolidates classification metrics. Historical checkpoints are not compatible and historical benchmark numbers have not been revalidated with this revision. New runs are required before attributing those numbers to this code.

Local checks used a reference recurrence to validate forward/backward propagation, group mapping, and fixed-input time-step monotonicity. The compiled Mamba CUDA operator and full clinical benchmarks have not been validated in this release environment. No test scripts or data are included in the public package.

## License

A code license is pending author confirmation. Select and add the appropriate license before publishing this repository as open-source software. Code licensing does not grant rights to clinical data; third-party dependencies retain their own licenses.
