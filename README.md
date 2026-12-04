# MultiMental-IAS Benchmark

Benchmark code for **MultiMental-IAS**, a multimodal driver mental-state dataset with vehicle telemetry, EEG, PPG, and cabin-facing video recorded from 23 participants in 148 trials (11.6 hours) under six induced states: Normal, Distracted, Alerted, Stressed, Relaxed, and Drowsy.

The dataset and the benchmark are described in:

> Baran Can Gül, Nagendra Pal Singh, Anjana Arvind Naik. *MultiMental-IAS: A Multimodal Driver Mental State Analysis Dataset for Context-Aware Non-IID Evaluation.* arXiv:2611.02790, 2026. https://arxiv.org/abs/2611.02790

This repository contains the code that produced all benchmark results in the paper, the result files of that run, and the script that builds the paper's result tables and figure from them.

## Repository contents

| Path | Content |
|---|---|
| `train_benchmark.py` | Preprocessing, data splits, models, training, and evaluation for all configurations |
| `scripts/prepare_video.py` | Extracts the video frames used by the benchmark (ffmpeg) |
| `scripts/make_tables.py` | Builds the result tables, the fold-wise comparisons, and the figure of the paper from a benchmark run |
| `results/paper_run/` | Result files of the run reported in the paper (see [Results](#results)) |
| `requirements.txt` | Python dependencies |

## Dataset access

The dataset is archived in DaRUS, the research data repository of the University of Stuttgart: https://doi.org/10.18419/DARUS-XXXX

Documentation and metadata are public on the DaRUS landing page. The recordings (CSV logs and video) are available under a data-use agreement and can be requested through the DaRUS access request. The dataset is not part of this repository.

The benchmark expects the release folder as published on DaRUS:

```
<release>/
├── metadata.csv                      one row per trial: participant, condition, trial, durations,
│                                     effective sampling rates, logged context settings, video properties
└── <participant>/<condition>/<trial>/
    ├── data.csv                      vehicle telemetry and scenario context
    ├── eeg.csv                       Muse 2 EEG: TP9, AF7, AF8, TP10, AUX
    ├── ppg.csv                       Muse 2 PPG: PPG1, PPG2, PPG3
    └── face.mp4                      cabin-facing video
```

Every CSV file starts with `time_s` (seconds since the first sample of the trial, derived from the host timestamps) and `timestamp_local` (original host time), followed by the channels. The benchmark uses the following columns:

| File | Columns |
|---|---|
| `metadata.csv` | `participant`, `condition`, `trial` |
| `data.csv` | `time_s`, `speed`, `acc_x`, `acc_y`, `acc_z`, `yaw`, `pitch`, `roll`; scenario context `traffic_density`, `sun_altitude`, `ambient_light`, `snow`; map position `x`, `y`, `z` |
| `eeg.csv` | `time_s`, `TP9`, `AF7`, `AF8`, `TP10` |
| `ppg.csv` | `time_s`, `PPG1`, `PPG2`, `PPG3` |

## Installation

Python 3.9 or later and [ffmpeg](https://ffmpeg.org/) (for the video frames) are required.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The code was tested with Python 3.13, PyTorch 2.15.0, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.1, OpenCV 5.0.0, and Matplotlib 3.11.2. PyTorch selects a CUDA or Apple (MPS) GPU automatically if one is available; `--device cpu` forces the CPU.

## Reproducing the paper results

**1. Extract the video frames** (once):

```bash
python scripts/prepare_video.py --data <release> --out video_frames
```

For every `face.mp4`, this writes `<participant>_<condition>_<trial>.raw` with 8-bit grayscale frames of 64×64 pixels at 5 fps (ffmpeg filter `fps=5,scale=64:64:flags=area,format=gray`).

**2. Run the benchmark.** The default arguments are the configuration used in the paper:

```bash
python train_benchmark.py --data <release> --video-frames video_frames --out runs/paper
```

This is equivalent to the explicit command:

```bash
python train_benchmark.py --data <release> --video-frames video_frames --out runs/paper \
  --groups tel tel_ctx tel_all eeg ppg phys eeg_dm ppg_dm phys_dm video \
  --protocols within cross --cross gkf5 --cross-video --seeds 3 --cross-seeds 1 \
  --seq-epochs 60 --video-size 48 --video-tsub 2 --video-width 16 --video-epochs 25 --video-bs 16
```

Every run is saved as soon as it finishes, and runs that already exist in the output folder are skipped. The benchmark can therefore be interrupted and resumed with the same command, or split into several jobs with `--max-runs N` (stop after N new runs) or `--groups`. The paper run was executed on a CPU with PyTorch 2.15.0 and `--threads 1`, in several resumable invocations (`results/paper_run/log.txt`). With one CPU thread, a sequence-encoder run took 0.5–2.5 minutes and a video-encoder run 45–65 minutes; the training time of every run is stored in its result file (`minutes`). Results obtained on other hardware or library versions can differ slightly because of floating-point non-determinism.

**3. Build the tables and the figure:**

```bash
python scripts/make_tables.py --run runs/paper --out runs/paper/tables
```

**Smoke test.** `--quick` uses three trials per condition, one hyperparameter setting, and two epochs, and checks the installation and the data paths:

```bash
python train_benchmark.py --data <release> --video-frames video_frames --out runs/smoke --quick --seeds 1
```

## Benchmark protocol

The same protocol is used for every model.

**Preprocessing.** Each CSV stream is interpolated onto a uniform 20 Hz grid using `time_s`, low-pass filtered with a zero-phase fourth-order Butterworth filter at 4 Hz, and decimated to 10 Hz. All trials, including the *Drowsy* trials whose logs have an effective rate of about 11 Hz, therefore carry the same 0–4 Hz band. Yaw rate is computed from the unwrapped yaw angle. Video frames (5 fps, 64×64 grayscale) are resized to 48×48 pixels with area interpolation; a 10 s clip is subsampled to 25 frames (2.5 fps). Each video covers the logged duration of its trial, and CSV time is mapped linearly onto video time.

**Windows.** 10 s windows with a 5 s stride. Each window carries the label of its trial (the induced condition).

**Within-subject protocol.** In every trial, windows lying entirely in the first 70 % of the trial are used for training, those in the 70–85 % segment for validation, and those in the last 15 % for testing. Windows crossing a boundary are discarded, so no window appears in two splits (5,548 / 962 / 962 windows).

**Cross-subject protocol.** Participants are divided into five disjoint folds (`GroupKFold`); in each fold, three of the training participants are held out for validation, and all windows of the test participants are evaluated (8,047 windows over the five folds). `--cross loso` switches to leave-one-subject-out.

**Normalization.** Sequence inputs are z-scored per channel with statistics of the training windows. For the mean-removed inputs (`_dm`), each channel's mean is subtracted per window before z-scoring; this removes recording-specific offsets such as the PPG signal level, which depends on sensor contact. Video pixels are scaled as (x/255 − 0.5)/0.25.

**Model selection.** Hyperparameters of each encoder are selected on the within-subject validation split with seed 0 and then used in both protocols. Every run keeps the checkpoint with the best validation macro-F1, and the test split is evaluated once per run. Within-subject results are reported as mean ± SD over three seeds, cross-subject results as mean ± SD over the five folds (one seed per fold).

### Input groups (stage 1)

| Key | Channels | Label in the paper |
|---|---|---|
| `tel` | speed, acc_x, acc_y, acc_z, yaw_rate, pitch, roll | Telemetry: Dynamics |
| `tel_ctx` | `tel` + traffic_density, sun_altitude, ambient_light, snow | Telemetry: Dynamics + scenario |
| `tel_all` | `tel_ctx` + x, y, z | Telemetry: Dynamics + scenario + position |
| `eeg` | TP9, AF7, AF8, TP10 | EEG |
| `ppg` | PPG1, PPG2, PPG3 | PPG |
| `phys` | EEG + PPG channels | EEG + PPG |
| `eeg_dm`, `ppg_dm`, `phys_dm` | as above, per-window mean removed | EEG / PPG / EEG + PPG (m.-r.) |
| `video` | grayscale frames | Video, 48×48 grayscale |

### Fusion combinations (stage 2)

| Key | Encoders | Label in the paper |
|---|---|---|
| `tel+phys` | `tel`, `phys` | Telemetry + EEG/PPG |
| `tel+physdm` | `tel`, `phys_dm` | Telemetry + EEG/PPG (m.-r.) |
| `tel+video` | `tel`, `video` | Telemetry + video |
| `phys+video` | `phys`, `video` | EEG/PPG + video |
| `tel+phys+video` | `tel`, `phys`, `video` | Telemetry + EEG/PPG + video |
| `tel+physdm+video` | `tel`, `phys_dm`, `video` | Telemetry + EEG/PPG (m.-r.) + video |
| `telctx+phys+video` | `tel_ctx`, `phys`, `video` | Telemetry + scenario + EEG/PPG + video |

### Models and training

| Component | Setting |
|---|---|
| Sequence encoder | Temporal CNN: four blocks of Conv1d (64 channels, kernel 7, stride 2 after the first block), batch normalization, ReLU, dropout; mean and max pooling over time; linear layer to a 128-dimensional embedding |
| Video encoder | 3D CNN: four blocks of Conv3d (16, 32, 64, 64 filters, kernel 3×3×3), batch normalization, ReLU; max pooling after the first three blocks; global average pooling; linear layer to a 128-dimensional embedding; random horizontal flips during training |
| Classification head | 64 units, ReLU, dropout, six outputs |
| Optimization | AdamW (weight decay 1e-4), class-weighted cross-entropy, gradient clipping at 1.0, learning rate halved when the validation macro-F1 stops improving (`ReduceLROnPlateau`, patience 3) |
| Sequence encoders | batch size 64, at most 60 epochs, early stopping after 10 epochs without improvement; searched: learning rate {1e-3, 3e-4}, dropout {0.2, 0.5} |
| Video encoder | batch size 16, at most 25 epochs, early stopping after 5 epochs; searched: learning rate {1e-3, 3e-4}; dropout 0.3 |
| Fusion head | Encoders frozen; embeddings z-scored on the training windows and concatenated; MLP with 256 and 128 units; batch size 128, at most 100 epochs, early stopping after 15 epochs; selected on validation per run: learning rate {1e-3, 3e-4}, dropout {0.3, 0.5}, modality dropout {0, 0.2}. A missing modality (two trials without video) is represented by a zero embedding. |
| Late fusion | Average of the encoders' class probabilities (training-free reference) |

The hyperparameters selected for the paper run are stored in `results/paper_run/results/hp_<group>.json`.

## Output files

| File | Content |
|---|---|
| `results/uni_<group>_<protocol>_<fold>_s<seed>.json` | One unimodal run: selected hyperparameters, best epoch, validation macro-F1, test accuracy and macro-F1, per-class report, confusion matrix, and the test predictions (`test_trials`, `test_y`, `test_pred`) |
| `results/fus_<fusion>_<protocol>_<fold>_s<seed>.json` | One fusion run, with the same fields and the late-fusion result (`late_fusion_test`) |
| `results/hp_<group>.json` | Hyperparameter search of one encoder |
| `all_runs.csv` | One row per run |
| `summary.csv`, `summary.md` | Mean and SD per protocol and model; for the within-subject protocol, a 95 % confidence interval of the seed-0 accuracy from a bootstrap over test trials |
| `trials_used.csv` | Trials used, in the order referenced by `test_trials` |
| `log.txt` | Log of all invocations |
| `emb/`, `video_cache/` | Embeddings for stage 2 and resized video frames (intermediate files) |

Class indices follow the alphabetical order Alerted, Distracted, Drowsy, Normal, Relaxed, Stressed.

## Results

`results/paper_run/` contains the result files of the run reported in the paper, and `results/paper_run/tables/` the output of `scripts/make_tables.py` for this run: `table_results.csv` (Table 3), `table_classwise.csv` (Table 4), `comparisons.csv` (fold-wise comparisons quoted in Section 5.3), and `within_vs_cross.pdf` (Figure 4).

Six-class results, mean ± SD (within-subject: 3 seeds; cross-subject: 5 participant-disjoint folds). Chance level is about 1/6.

| Group | Input | Within acc. (%) | Within macro-F1 | Cross acc. (%) | Cross macro-F1 |
|---|---|---|---|---|---|
| Telemetry | Dynamics | 52.1 ± 2.6 | 0.524 ± 0.027 | 40.8 ± 5.3 | 0.408 ± 0.050 |
| Telemetry | Dynamics + scenario | 64.9 ± 1.4 | 0.648 ± 0.013 | 54.0 ± 7.8 | 0.532 ± 0.056 |
| Telemetry | Dynamics + scenario + position | 66.3 ± 0.9 | 0.661 ± 0.009 | 52.3 ± 6.9 | 0.519 ± 0.049 |
| Physiology | EEG | 69.3 ± 1.8 | 0.692 ± 0.017 | 25.9 ± 6.0 | 0.253 ± 0.060 |
| Physiology | PPG | 80.7 ± 0.2 | 0.804 ± 0.001 | 15.7 ± 1.4 | 0.140 ± 0.029 |
| Physiology | EEG + PPG | 89.7 ± 0.5 | 0.898 ± 0.005 | 19.6 ± 4.6 | 0.184 ± 0.037 |
| Physiology | EEG (m.-r.) | 60.3 ± 2.2 | 0.601 ± 0.022 | 28.7 ± 4.6 | 0.266 ± 0.044 |
| Physiology | PPG (m.-r.) | 47.0 ± 1.4 | 0.455 ± 0.009 | 31.2 ± 3.8 | 0.276 ± 0.044 |
| Physiology | EEG + PPG (m.-r.) | 59.5 ± 0.9 | 0.587 ± 0.012 | 29.2 ± 3.0 | 0.261 ± 0.036 |
| Video | 48×48 grayscale | 86.7 ± 5.9 | 0.866 ± 0.060 | 30.8 ± 4.5 | 0.241 ± 0.071 |
| Fusion | Telemetry + EEG/PPG | 91.6 ± 1.0 | 0.916 ± 0.009 | 34.1 ± 7.6 | 0.323 ± 0.079 |
| Fusion | **Telemetry + EEG/PPG (m.-r.)** | **76.0 ± 0.8** | **0.758 ± 0.008** | **49.3 ± 5.1** | **0.485 ± 0.048** |
| Fusion | Telemetry + video | 91.5 ± 2.3 | 0.915 ± 0.023 | 46.5 ± 4.9 | 0.444 ± 0.041 |
| Fusion | EEG/PPG + video | 97.9 ± 0.7 | 0.979 ± 0.008 | 34.7 ± 6.2 | 0.312 ± 0.060 |
| Fusion | Telemetry + EEG/PPG + video | 97.7 ± 0.4 | 0.977 ± 0.004 | 42.4 ± 11.1 | 0.392 ± 0.115 |
| Fusion | **Telemetry + EEG/PPG (m.-r.) + video** | **94.0 ± 1.9** | **0.939 ± 0.020** | **50.5 ± 5.0** | **0.489 ± 0.046** |
| Fusion | Telemetry + scenario + EEG/PPG + video | 97.7 ± 0.4 | 0.978 ± 0.004 | 48.5 ± 9.4 | 0.441 ± 0.092 |

Scenario = traffic density, sun altitude, ambient light, snow; m.-r. = per-window mean removed. Bold rows are the main results, which use neither scenario channels nor recording offsets.

## Citation

If you use the dataset or this code, please cite the paper and the dataset (the dataset citation is given on the DaRUS landing page):

```bibtex
@misc{gul2026multimental,
  title         = {MultiMental-IAS: A Multimodal Driver Mental State Analysis Dataset for Context-Aware Non-IID Evaluation},
  author        = {G{\"u}l, Baran Can and Singh, Nagendra Pal and Naik, Anjana Arvind},
  year          = {2026},
  eprint        = {2611.02790},
  archivePrefix = {arXiv},
  primaryClass  = {cs.HC},
  url           = {https://arxiv.org/abs/2611.02790}
}
```

## License

The code in this repository is released under the MIT License (see `LICENSE`). The dataset is not covered by this license; its use is governed by the terms of access and the data-use agreement on DaRUS.

## Contact

Baran Can Gül, Institute of Industrial Automation and Software Engineering (IAS), University of Stuttgart, Germany.
