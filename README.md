# ECG Arrhythmia Classification with a BERT-like Transformer

A **teaching notebook** (`ecg_bert_arrhythmia.ipynb`) that demonstrates, end to end, how a small BERT-style Transformer encoder can classify cardiac arrhythmias from a 12-lead ECG — using **two-phase training**:

1. **Phase 1 — self-supervised masked pretraining.** Parts of the raw signal are hidden (*masked*) and the model learns to reconstruct them. To do that well it must internalise the structure of an ECG (beat morphology, intervals, regularity). **No labels are used.**
2. **Phase 2 — supervised fine-tuning.** A small classification head is attached to the
   pretrained encoder and taught — now with labels — which rhythm is which.

**Why bother with phase 1?** Labelled ECGs are scarce and expensive (a cardiologist must annotate them), while *raw* signal is abundant. Pretraining learns "the language of ECG" from unlabelled signal; fine-tuning then only has to learn "which disease is this" from few labelled examples — a much easier problem, less prone to overfitting on a data-hungry Transformer.

Everything is written in **plain PyTorch** (`nn.TransformerEncoder`), heavily commented, with
**every hyper-parameter living in a single `Config` dataclass** — no numeric constant is hidden anywhere else in the code.

---

## Table of contents

- [Mini-HowTo](#mini-howto) ← **start here**
- [Dataset](#dataset)
- [Getting the data](#getting-the-data)
- [Required directory structure](#required-directory-structure)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Notebook structure](#notebook-structure)
- [Pipeline at a glance](#pipeline-at-a-glance)
- [Experiments you can run](#experiments-you-can-run)
- [What needs a full re-run](#what-needs-a-full-re-run)
- [Outputs](#outputs)
- [Hardware & memory notes](#hardware--memory-notes)
- [Design principles](#design-principles)
- [Credits](#credits)

---

## Mini-HowTo

The fastest path from zero to a running notebook. Every step is explained in detail further down — this is just the copy-paste version.

```bash
# 1) Environment  (Python 3.11)

# 2) PyTorch — pick the build that matches YOUR hardware (must be installed first)
pip install torch --index-url https://download.pytorch.org/whl/cu128    # NVIDIA GPU (CUDA 12.8+)
# pip install torch --index-url https://download.pytorch.org/whl/cpu    # CPU only

# 3) Everything else
pip install -r requirements.txt

# 4) Data  (~5.2 GB, open access — no PhysioNet account, no AWS credentials)
mkdir -p data/ecg-arrhythmia && cd data/ecg-arrhythmia
aws s3 sync --no-sign-request s3://physionet-open/ecg-arrhythmia/1.0.0/ .
cd ../..

# 5) Launch
jupyter lab ecg_bert_arrhythmia.ipynb
```

**6) Inside the notebook** — go to the configuration cell (section **S1**), set one switch, then
**Run All**:

| Goal                                     | Set                | Expected runtime                    |
| ---------------------------------------- | ------------------ | ----------------------------------- |
| Smoke-test that the whole pipeline works | `DEV_MODE = True`  | a few **minutes**, CPU is fine      |
| The real experiment                      | `DEV_MODE = False` | **hours**, GPU strongly recommended |

> ✅ **Sanity check before you start.** `data/ecg-arrhythmia/` must contain
> `ConditionNames_SNOMED-CT.csv` **and** a `WFDBRecords/` folder holding 45 152 `.hea` + 45 152
> `.mat` files nested exactly **two** levels deep. See
> [Required directory structure](#required-directory-structure).

> ⚠️ **Kernel trap.** Make sure the Jupyter kernel you select is the interpreter of the virtual environment you just created — otherwise you will hit
> `ModuleNotFoundError: No module named 'wfdb'`.

Done? Then read on: [what the notebook actually does](#pipeline-at-a-glance) and
[which experiments it offers](#experiments-you-can-run).

---

## Dataset

**Chapman-Shaoxing + Ningbo**, published on PhysioNet as
[`ecg-arrhythmia` v1.0.0](https://physionet.org/content/ecg-arrhythmia/1.0.0/).

| Property      | Value                                     |
| ------------- | ----------------------------------------- |
| Records       | **45 152** (1 ECG per patient)            |
| Leads         | **12** (I, II, III, aVR, aVL, aVF, V1–V6) |
| Sampling rate | **500 Hz**                                |
| Duration      | **10 s** (5 000 samples)                  |
| Format        | **WFDB** (`.hea` header + `.mat` signal)  |
| Size on disk  | ≈ **5.2 GB**                              |
| License       | Creative Commons Attribution 4.0          |

**There is no central label table.** The diagnosis lives in each `.hea` header on the `#Dx:` line as SNOMED-CT codes, and `ConditionNames_SNOMED-CT.csv` translates a code into a human acronym:

```
#Age: 85
#Sex: Male
#Dx: 164889003,59118001,164934002        <-- SNOMED codes
```

```csv
Acronym Name,Full Name,Snomed_CT
1AVB,1 degree atrioventricular block,270492004
...
```

### Rhythms used by default

The notebook loads seven **atomic** rhythms and merges two confusable pairs into composite
**output classes**:

| Acronym | Full name                             | Grouped into |
| ------- | ------------------------------------- | ------------ |
| `SR`    | Sinus Rhythm                          | **`SRSA`**   |
| `SA`    | Sinus Irregularity (sinus arrhythmia) | **`SRSA`**   |
| `AFIB`  | Atrial **Fibrillation**               | **`AFIBAF`** |
| `AF`    | Atrial **Flutter** ⚠️                 | **`AFIBAF`** |
| `SB`    | Sinus Bradycardia                     | `SB`         |
| `ST`    | Sinus Tachycardia                     | `ST`         |
| `SVT`   | Supraventricular Tachycardia          | `SVT`        |

> ⚠️ **Naming trap.** In this dataset `AFIB` = fibrillation and **`AF` = atrial _flutter_**. In most of the literature `AF` means fibrillation and flutter is `AFL`. Keep this in mind when comparing with papers.

**Why the two merges?**

* `AFIB` + `AF` → `AFIBAF`: fibrillation vs. flutter is the hardest atrial confusion pair; several benchmarks (e.g. CPSC 2021) treat them as clinically equivalent.
* `SR` + `SA` → `SRSA`: sinus arrhythmia is a *normal physiological variant* — literally sinus rhythm with beat-to-beat RR variation. The boundary is a continuum with an institution-dependent threshold. The dataset's own reference paper merges *sinus rhythm* and *sinus irregularity* into a single SR group.

Set `CLASS_GROUPS = {}` to keep every atomic rhythm as its own class.

---

## Getting the data

The dataset is **open access** — no PhysioNet account, no AWS credentials:

```bash
mkdir -p data/ecg-arrhythmia
cd data/ecg-arrhythmia
aws s3 sync --no-sign-request s3://physionet-open/ecg-arrhythmia/1.0.0/ .
```

<details>
<summary>No AWS CLI? Use <code>wget</code> instead (slower)</summary>

```bash
wget -r -N -c -np https://physionet.org/files/ecg-arrhythmia/1.0.0/
```

The AWS route is strongly preferred — `aws s3 sync` is parallel by default, whereas the PhysioNet web server throttles a single `wget` connection to a few hundred kB/s.

</details>

---

## Required directory structure

The notebook expects `DATA_ROOT = "data/ecg-arrhythmia"` and discovers headers with the glob pattern `WFDBRecords/*/*/*.hea` (exactly **two** levels below `WFDBRecords`).

```
project/
├── ecg_bert_arrhythmia.ipynb
├── requirements.txt
├── README.md
├── checkpoints/                          # created automatically (best weights, phase 1 & 2)
└── data/
    └── ecg-arrhythmia/
        ├── ConditionNames_SNOMED-CT.csv  # REQUIRED: SNOMED code -> acronym map
        ├── RECORDS
        ├── LICENSE.txt
        ├── SHA256SUMS.txt
        └── WFDBRecords/
            ├── 01/
            │   ├── 010/
            │   │   ├── JS00001.hea
            │   │   ├── JS00001.mat
            │   │   └── ...
            │   ├── 011/
            │   └── ...
            ├── 02/
            └── ...  (45 152 .hea + 45 152 .mat in total)
```

If you place the data elsewhere, change a single line in the config:

```python
DATA_ROOT: str = "data/ecg-arrhythmia"
```

---

## Installation

Tested with **Python 3.11**.

**1) Install PyTorch first**, from the index matching your hardware (it is deliberately *not*
pinned in `requirements.txt`):

```bash
# NVIDIA GPU, e.g. RTX 5070 Ti (Blackwell / sm_120) -> needs a CUDA 12.8+ build
pip install torch --index-url https://download.pytorch.org/whl/cu128

# CPU only (enough for the DEV_MODE smoke-test)
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**2) Install the rest:**

```bash
pip install -r requirements.txt
```

This pulls `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib`, `tqdm`, `wfdb`,
`jupyterlab` and `ipykernel`. The notebook was validated end-to-end with `torch 2.12.1`.

> **Tip:** make sure the Jupyter kernel you select is the interpreter of the virtual environment where you installed the packages — a mismatch is the classic source of `ModuleNotFoundError: No module named 'wfdb'`.

---

## Quick start

### 1. Smoke-test the whole pipeline in a couple of minutes (CPU is fine)

In the config cell (S1), set:

```python
DEV_MODE: bool = True
```

`DEV_MODE` applies a bundle of fast-run overrides — **config values only, never code paths**, so the smoke-test exercises exactly the same logic as a full run:

| Override                            | DEV value                        |
| ----------------------------------- | -------------------------------- |
| `MAX_RECORDS`                       | 600 (class-stratified subsample) |
| `PRETRAIN_EPOCHS`                   | 3                                |
| `FINETUNE_EPOCHS`                   | 5                                |
| `PRETRAIN_BATCH` / `FINETUNE_BATCH` | 32                               |
| `WARMUP`                            | 1                                |
| `EARLY_STOP_PATIENCE`               | 4                                |

Then **Run All**. The metrics will be meaningless — the point is that every cell executes.

### 2. Full run

```python
DEV_MODE: bool = False
```

and **Run All** on a GPU. With the default settings (12 leads, 60 + 80 epochs) expect a training run measured in hours, not minutes.

---

## Notebook structure

| Section | Content                                                                                                  |
| ------- | -------------------------------------------------------------------------------------------------------- |
| **S0**  | Introduction                                                                                             |
| **S1**  | Central configuration — *every* hyper-parameter in one `Config` dataclass                                |
| **S1b** | Derived quantities (`EFFECTIVE_LEN`, `NUM_PATCHES`, `SEQ_LEN`, `N_LEADS`, class maps), device, seeding   |
| **S1c** | Environment verification (CUDA availability, GPU name)                                                   |
| **S2a** | Header phase — diagnosis-frequency scan (reads only the `#Dx` line of every header)                      |
| **S2b** | Header phase — build the labelled record list                                                            |
| **S2c** | Optional DEV subsample + **signal phase**: load, preprocess and **quality-control** — *before* the split |
| **S2d** | Global, class-stratified **train/val/test split** of the QC-survivors                                    |
| **S2e** | Final dataset summary (per class × split)                                                                |
| **S2f** | Visualise one example per class                                                                          |
| **S3**  | Dataset objects & patching (signal → Transformer "tokens")                                               |
| **S4**  | Model architecture (patch embedding, `[CLS]`, `[MASK]`, positional encoding, encoder, two heads)         |
| **S5**  | **Phase 1** — self-supervised masked pretraining                                                         |
| **S5b** | Pretraining loss curves + reconstruction examples                                                        |
| **S6**  | **Phase 2** — supervised classification fine-tuning                                                      |
| **S6b** | Training curves (loss and accuracy)                                                                      |
| **S7**  | Evaluation — accuracy, macro-F1, per-class report, **four confusion matrices**                           |
| **S8**  | Discussion & extensions                                                                                  |

---

## Pipeline at a glance

```
        45 152 .hea headers
                │
   (A) HEADER PHASE  ── read only "#Dx" ──▶  frequency table
                │                            keep records mapping to EXACTLY ONE output class
                ▼
   (B) SIGNAL PHASE + QC          resample → crop/pad → QC → band-pass → z-score
        (optional DEV subsample)  drop flat / clipped / NaN records
                │                 ↳ everything ONCE, straight into one in-RAM float32 array X
                ▼
   (C) SPLIT     class-stratified 70 / 15 / 15, on the QC-survivors
                │                 ↳ proportions hold exactly; nothing dropped afterwards
                ▼
   PHASE 1  masked reconstruction on the TRAIN partition only (no labels)
                │                 ↳ best encoder saved to checkpoints/
                ▼
   PHASE 2  classification fine-tuning (encoder loaded from checkpoint)
                │                 ↳ early stopping & model selection on VALIDATION macro-F1
                ▼
   EVALUATION   the TEST partition, untouched until this point
```

**Key methodological guarantees**

* One global, per-record split (= per-patient here: one ECG per patient, no patient-ID) — nothing leaks across subsets.
* Phase 1 trains on the **train partition only**; the test set never influences pretraining.
* Early stopping and model selection use the **validation** macro-F1 only. The test metric is tracked per epoch *for illustration* but never drives any decision.
* **QC runs before the split**, so the stratified class proportions hold exactly in every
  partition (nothing is pruned afterwards to disturb them).

---

## Experiments you can run

Everything below is a field of the `Config` dataclass in **S1**. Change a value, re-run, compare.

### 🫀 Leads

| Parameter         | What it does                                                                                                                                                                                                                                                                            |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `LEAD_INDEXES`    | Which of the 12 leads feed the model. `[0]` = Lead I only (the *smartwatch* scenario). `[0..11]` = full 12-lead. Selected leads are **stacked channel-wise** inside each patch, so the patch-embedding input becomes `PATCH_SIZE × len(LEAD_INDEXES)`.                                  |
| `LEADS_TO_DRAW`   | Which of the *used* leads appear in the example / reconstruction plots.                                                                                                                                                                                                                 |
| `QC_ON_ALL_LEADS` | `True` = run quality control on **all 12** leads regardless of `LEAD_INDEXES`, so the surviving record set is **identical** for every lead choice. **Use this for a clean lead-count comparison** (e.g. Lead I vs. all 12) — otherwise the two runs are evaluated on different records. |

> **Try:** single-lead vs. multi-lead. Rhythms defined by *timing* (sinus arrhythmia) barely benefit from extra leads; rhythms defined by *morphology / spatial axis* (SVT, atrial flutter) benefit a lot.

### 🏷️ Classes and grouping

| Parameter        | What it does                                                                                                                                                                  |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `SOURCE_RHYTHMS` | The atomic diagnoses to load, scan and plot.                                                                                                                                  |
| `CLASS_GROUPS`   | Merge atomic diagnoses into composite output classes, e.g. `{"AFIBAF": ["AFIB","AF"]}`. `{}` = no grouping.                                                                   |
| `CLASSES`        | The model's **output** classes (drives head size, metrics, confusion-matrix axes). Must be a valid **partition** of `SOURCE_RHYTHMS` given `CLASS_GROUPS` (validated in S1b). |

Ambiguity is judged at the **class** level: a record carrying two atomic rhythms of the *same* group (`AFIB` + `AF`) is a single class and is **kept**; only records spanning two or more distinct classes are dropped.

> **Try:** split `AFIBAF` back into `AFIB` and `AF` and watch the confusion matrix — the classic demonstration that fibrillation vs. flutter is not separable from a single lead.

### 🔧 Preprocessing & quality control

| Parameter                 | What it does                                                                                    |
| ------------------------- | ----------------------------------------------------------------------------------------------- |
| `APPLY_BANDPASS`          | `False` = skip the band-pass filter entirely (raw signal, z-score only).                        |
| `BANDPASS`                | `[low, high]` cut-off in Hz. `0.5 Hz` removes baseline wander, `40 Hz` removes EMG + mains hum. |
| `FILTER_ORDER`            | Butterworth order (applied zero-phase via `filtfilt`).                                          |
| `NORM`                    | Per-record, per-lead normalisation (`"zscore"`).                                                |
| `QC_MIN_STD`              | Drop records with a "flat"/dead lead (std below this, in mV).                                   |
| `QC_CLIP_FRAC`            | Drop records where a lead is saturated for more than this fraction of samples.                  |
| `TARGET_FS`, `SIGNAL_LEN` | Resampling target and cropped/padded length.                                                    |

### 🧩 Patching (architectural)

| Parameter      | What it does                                            |
| -------------- | ------------------------------------------------------- |
| `PATCH_SIZE`   | Samples per patch **per lead** (50 ≈ 0.1 s @ 500 Hz).   |
| `PATCH_STRIDE` | Hop between patches. `== PATCH_SIZE` → non-overlapping. |

### 🧠 Model architecture

| Parameter                               | What it does                                                                                                                                        |
| --------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `D_MODEL`, `N_LAYERS`, `N_HEADS`, `FFN` | Encoder size (256 / 6 / 8 / 1024 by default).                                                                                                       |
| `ACTIVATION`                            | `"gelu"` or `"relu"` (the only two values `nn.TransformerEncoderLayer` accepts as a string).                                                        |
| `CLASSIFIER_POOL`                       | `"cls"` → classify from the `[CLS]` token; `"mean"` → mean of the final patch embeddings. The presence of the `[CLS]` token is *derived* from this. |
| `POS_ENCODING`                          | `"sinusoidal"` (fixed, from a formula) or `"learnable"` (a trained `SEQ_LEN × D_MODEL` table).                                                      |

### 🎭 Phase 1 — masked pretraining

| Parameter                                          | What it does                                                                                                                                                                                   |
| -------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MASK_RATIO`                                       | *How much* to mask. A scalar, or `[min,max]` sampled per sequence.                                                                                                                             |
| `MASK_MODE`                                        | *How* the masked patches are distributed: `"random"` (scattered, easy to interpolate) or `"span"` (contiguous blocks that hide whole beats — forces the model to learn morphology and rhythm). |
| `MASK_SPAN_MEAN`, `MASK_SPAN_MAX`                  | Span statistics in `"span"` mode.                                                                                                                                                              |
| `RECON_LOSS`                                       | Reconstruction loss (`"mse"`).                                                                                                                                                                 |
| `PRETRAIN_EPOCHS`, `PRETRAIN_LR`, `PRETRAIN_BATCH` | Training schedule.                                                                                                                                                                             |
| `PRETRAIN_DROPOUT`                                 | Encoder dropout during phase 1.                                                                                                                                                                |
| `WARMUP`, `WEIGHT_DECAY`                           | LR warm-up epochs, AdamW weight decay.                                                                                                                                                         |

Masking is **dynamic** — a fresh random mask is drawn every epoch (RoBERTa-style). The `[CLS]` token is never masked.

> **Try:** `MASK_MODE = "random"` vs. `"span"`. Random single patches are easy to interpolate from the neighbours; contiguous spans force real structural understanding.

### 🎯 Phase 2 — classification fine-tuning

| Parameter                                          | What it does                                                                                                     |
| -------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `USE_PRETRAINED`                                   | `True` → load the phase-1 encoder; `False` → start from random weights.                                          |
| `FULL_MODEL_LEARNING`                              | `True` → train all weights; `False` → freeze the encoder, train only the head.                                   |
| `FINETUNE_DROPOUT`                                 | Encoder dropout during phase 2 (independent of phase 1 — dropout has no weights).                                |
| `LOSS`                                             | `"ce"` (cross-entropy) or `"focal"` (down-weights easy examples, focuses on the hard ones).                      |
| `FOCAL_GAMMA`                                      | Focusing strength of the focal loss: per-example weight `(1 − p_t)^γ`.                                           |
| `CLASS_WEIGHTS`                                    | `"balanced"` (inverse frequency) or `"none"`.                                                                    |
| `CLASS_WEIGHT_BETA`                                | Tempering exponent: `1.0` = full inverse-frequency (aggressive), `0.5` = square-root (gentler), `0.0` = uniform. |
| `EARLY_STOP_PATIENCE`                              | Epochs without an improvement in **validation macro-F1** before training stops.                                  |
| `FINETUNE_EPOCHS`, `FINETUNE_LR`, `FINETUNE_BATCH` | Training schedule.                                                                                               |

A **safeguard** aborts the meaningless combination `USE_PRETRAINED=False` **and**
`FULL_MODEL_LEARNING=False` (a frozen random encoder + head can learn nothing useful).

> **Try the ablation grid:** `USE_PRETRAINED × FULL_MODEL_LEARNING` — from-scratch vs. full fine-tuning vs. frozen-encoder + head. This is the headline experiment that justifies phase 1.
> 
> **Try the imbalance levers:** `CLASS_WEIGHTS` / `CLASS_WEIGHT_BETA` / `LOSS="focal"`. Note that weights and focal loss are **operating-point levers**, not separators — they redistribute errors between classes; they cannot create separability that the input does not contain.

### 🎲 Reproducibility — three independent seeds

| Parameter             | Controls                                                                                                                                                      |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `SEED_DATA`           | The **data split** (subsample + train/val/test). Keep it a plain `int` — randomising it would invalidate the pretrained encoder and any cross-run comparison. |
| `SEED_PRETRAIN`       | Phase-1 training randomness (weight init, shuffling, dropout, masking). `None` = fresh random seed each run.                                                  |
| `SEED_CLASSIFICATION` | Phase-2 training randomness. `None` = fresh random seed each run.                                                                                             |

The chosen seed is always **printed**, so a `None` ("random") run can be reproduced later by pinning that number.

### ⚙️ Infrastructure

| Parameter        | What it does                                                                                                                       |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `DEVICE`         | `"auto"` → CUDA if available, else CPU.                                                                                            |
| `USE_AMP`        | Mixed precision (engages only on CUDA).                                                                                            |
| `NUM_WORKERS`    | DataLoader subprocesses. `0` = main process — safest everywhere and enough here, because `X` is already fully preprocessed in RAM. |
| `CHECKPOINT_DIR` | Where the best phase-1 / phase-2 weights are saved.                                                                                |
| `MAX_RECORDS`    | Cap the working set (`None` = full ~45k).                                                                                          |
| `DEV_MODE`       | Apply the whole fast-run override bundle.                                                                                          |

---

## What needs a full re-run

Phase 2 is cheap; phase 1 is not. You can tune **phase-2 parameters without repeating the
pretraining**, provided the model has already been pretrained in the current kernel session (phase 2 reloads the encoder from its checkpoint):

1. Change the value in the config cell (S1).
2. Re-run **only** that cell.
3. Run from the first cell of **S6** to the end
   (*JupyterLab*: `Run → Run Selected Cell and All Below`).

| Change                                                                                                                                    | Re-run needed                                                                 |
| ----------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `FINETUNE_*`, `LOSS`, `FOCAL_GAMMA`, `CLASS_WEIGHTS`, `CLASS_WEIGHT_BETA`, `EARLY_STOP_PATIENCE`, `USE_PRETRAINED`, `FULL_MODEL_LEARNING` | ✅ config cell + **S6 → end**                                                  |
| `LEAD_INDEXES`, `PATCH_SIZE`, `PATCH_STRIDE`, `POS_ENCODING`, `CLASSIFIER_POOL`, `D_MODEL`, `N_LAYERS`, `N_HEADS`, `FFN`, `PRETRAIN_*`    | ❌ **full re-run from the top** (the pretrained encoder is invalidated)        |
| `SOURCE_RHYTHMS`, `CLASS_GROUPS`, `CLASSES`, any preprocessing / QC parameter                                                             | ❌ **full re-run from the top** (labels, class maps and the split are rebuilt) |

---

## Outputs

* **Console:** effective configuration, diagnosis-frequency table, per-class × per-split record
  counts, per-epoch losses/accuracies, final metrics.
* **Plots:** one example ECG per class; pretraining loss curves (train/val/test) + masked
  reconstruction overlays; phase-2 loss & accuracy curves; **four confusion matrices**
  (train and test × absolute counts and row-normalised).
* **Metrics:** accuracy and **macro-F1** (the honest headline number under class imbalance), plus a
  full per-class precision/recall/F1 report.
* **Checkpoints:** best phase-1 encoder and best phase-2 model in `checkpoints/`.

---

## Hardware & memory notes

**GPU.** Developed for an RTX 5070 Ti (Blackwell / sm_120). CPU works for `DEV_MODE`; a full run
on CPU is impractical.

**RAM.** The signal matrix `X` is held entirely in memory as `float32`, shape
`(N_records, SIGNAL_LEN, N_LEADS)`. This is a deliberate trade — preprocessing runs **once**
instead of `epochs × records` times, and `Dataset.__getitem__` becomes a pure RAM read (no disk I/O, no `.npy` cache, no per-epoch re-filtering).

The price is memory:

| Leads    | Approx. RAM for `X` (full dataset) |
| -------- | ---------------------------------- |
| 1 lead   | ≈ **0.9 GB**                       |
| 12 leads | ≈ **10.4 GB**                      |

The notebook prints the exact footprint (`In-RAM signal matrix X: shape=…, … MB`). With 12 leads, 16 GB of system RAM may be tight.

---

## Design principles

> **#1 — no hard-coded constants.** Every number lives in the `Config` dataclass in S1. Derived
> quantities (number of patches, number of classes, positional-table size, patch input width) are
> **computed**, never typed twice.
> 
> **#2 — heavy commenting.** The code is over-commented on purpose: the goal is student comprehension, not brevity.

Consequences you can rely on:

* `NUM_CLASSES`, the classification-head size, the label↔index maps, the confusion-matrix axes and
  all legends are **derived from `CLASSES`** — edit the list and everything downstream follows.
* `EFFECTIVE_LEN` is derived so that patches tile the signal **exactly**, and `NUM_PATCHES` can
  never drift.
* `use_cls` is derived from `CLASSIFIER_POOL`, so the invalid "cls pooling without a cls token"
  combination cannot occur.

---

## Credits

**Dataset**

> Zheng, J., Zhang, J., Danioko, S., Yao, H., Guo, H., Rakovski, C.
> *A 12-lead electrocardiogram database for arrhythmia research covering more than 10,000 patients.*
> Scientific Data 7, 48 (2020).
> 
> PhysioNet: **A large scale 12-lead electrocardiogram database for arrhythmia study** (v1.0.0),
> <https://physionet.org/content/ecg-arrhythmia/1.0.0/> — CC-BY 4.0.

**Method** — the two-phase recipe follows the BERT masked-language-model idea
(Devlin et al., 2019) adapted to patched time series, with the patch-embedding scheme familiar from Vision Transformers.

**Tooling** — Created with the assistance of Claude Code

---

*Author: Marek Malý · maly1972@seznam.cz*
