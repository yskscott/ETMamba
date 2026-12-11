# ETMamba

Code for the event-driven, time-aware Mamba model described in *ETMamba: Event-Driven Time-Aware Mamba for Clinical Irregular Multivariate Time-Series Classification*. This directory contains the SingleGlobalProjection implementation, preprocessing scripts, and research experiments. It does not include clinical data or trained checkpoints.

## Model and data

Each observed value becomes an event `(value, variable_id, time, global_gap, variable_gap)`. The model combines a variable-specific scan with a patient-level event scan and a scan over timestamps containing at least two distinct variables. The variable clock mixes three anchors derived from the pooled positive variable intervals in the training split; each variable learns its own mixture weights. Group summaries use attention, mean, max, and group size; a single projection fuses event and group states.

| Dataset | Task | Expected samples | Variables |
| --- | --- | ---: | ---: |
| P12 | In-hospital mortality in this code; the paper says length of stay | 11,988 | 36 |
| PhysioNet | In-hospital mortality | 4,000 | 36 |
| MIMIC-III | In-hospital mortality | 21,107 | 16 |
| P19 | Early sepsis classification | 38,803 | 34 |

These counts are from the paper. No patient-level data, processed arrays,
event caches, fixed splits, or checkpoints are distributed here.

### Obtaining the datasets

As in the [Hi-Patch data instructions](https://github.com/qianlima-lab/Hi-Patch#datasets),
obtain each dataset from its owner and comply with its access terms:

| Dataset | Data source and preparation |
| --- | --- |
| P12 | [PhysioNet Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/) and the [Raindrop processed-data source](https://doi.org/10.6084/m9.figshare.19514341.v1). We do **not** distribute a P12-specific preprocessing script. |
| PhysioNet | Set-a of [PhysioNet Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/), prepared into the expected `processed_data` layout. |
| P19 | [PhysioNet Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) and the [Raindrop processed-data source](https://doi.org/10.6084/m9.figshare.19514338.v1). |
| MIMIC-III | [Credentialed MIMIC-III v1.4](https://physionet.org/content/mimiciii/1.4/). Follow the [Hi-Patch classification instructions](https://github.com/qianlima-lab/Hi-Patch#processed-data) to obtain the train/validation/test arrays used by this adapter. Do not redistribute the underlying records. |

The sources above describe where to request or prepare data; they do not
guarantee that an independently processed dataset matches our fixed splits.
This release expects the following paths relative to the repository root:

```text
data/cache/p12_events.npz                data/P12/splits/phy12_split1.npy
data/Physionet/processed_data/           data/Physionet/splits/phy12_split5.npy
data/P19/processed_data/                 data/P19/splits/phy19_split1_new.npy
data/MIMIC3/hipatch/                     data/MIMIC3/splits/mimic3_hipatch_split.npy
```

P12 requires an externally prepared event cache with the schema used by
`src/event_dataset.py`; its construction code is intentionally omitted. The
cache contains `records`, `labels`, `record_ids`, `static`, and `var_names`;
each record has `value`, `var`, `time`, `dt_global`, and `dt_var` arrays.
For the other datasets, first place the upstream processed arrays in the
directories above, then run:

```bash
python scripts/preprocess_physionet_events.py
python scripts/preprocess_p19_events.py
python scripts/preprocess_mimic3_hipatch_events.py
```

The MIMIC-III script also creates its split file. The P12, P19, and
PhysioNet fixed split files must be supplied separately. Training reads
caches from `data/cache/` and uses the corresponding fixed split. Value
normalization, class weighting, and clock-anchor quantiles are computed
from the training split only. The best checkpoint is selected by validation
AUPRC, then restored for test evaluation.

## Setup and example run

Install PyTorch and a compatible `mamba-ssm` selective-scan build for your GPU. `requirements-mamba-cu124.txt` documents the CUDA 12.4 environment used for this release; `requirements.txt` lists the minimal Python dependencies. From this directory, an architecture-aligned example is:

```bash
python train_event.py \
  --dataset p12 --model-type interleaved --num-layers 1 \
  --representation-flow single_global_projection \
  --global-scan-mode dual_path_multi_event_only \
  --group-layer-ids 1 --dual-path-group-encoder full \
  --local-clock-mode variable_multiscale --local-clock-anchors 3 \
  --scan-backend ct_mamba --time-information full --readout-mode base \
  --hidden-dim 96 --d-state 16 --lr 0.001 --patience 10 \
  --seed 0 --output-dir runs/p12_seed0
```

Repeat with `--dataset` set to `p12`, `physionet`, `mimic3`, or `p19`, and seeds 0-4. The paper does not specify every dataset-specific training choice; this example alone is **not** a claim of exact Table 2 reproduction. Training outputs, caches, and checkpoints are ignored by Git.

## Reproducibility notes

- The released preprocessing orders equal-time events by variable index, not by variable-name spelling. The event-level scan is order-sensitive within a timestamp.
- The existing P12 event cache uses the last column of `arr_outcomes.npy`, which corresponds to `In-hospital_death` in the original `Outcomes` files. The paper calls P12 a length-of-stay task. This is a task-label discrepancy, not a cosmetic naming difference; resolve it against the experiment provenance before claiming paper-level reproduction.
- The implementation assigns the first event's global gap and each variable's first gap to its time since origin. The first retained group likewise uses its time since origin. The paper text describes a zero interval when there is no predecessor; that wording does **not** match this released implementation. Changing these gaps would change model inputs and invalidate comparisons with existing checkpoints.
- `scripts/run_sgp_seed42_grid.py` and `scripts/select_sgp_top4.py` are exploratory hyperparameter-study tools. The latter includes test-ranked configurations; do **not** use those selections as confirmatory test results. The paper's five-seed protocol and validation-based checkpoint selection are separate from that exploratory workflow.
- No license is included. Add an appropriate license and verify data redistribution permissions before publishing the repository.

Run the preprocessing tests with:

```bash
python -m unittest discover -s tests -p 'test_*preprocess.py' -v
```
