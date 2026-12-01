# Fetal ECG U-Net

PyTorch training and evaluation code for **non-invasive fetal ECG waveform extraction**.
The network is a multichannel 1D U-Net with two heads:

1. A **waveform head** that reconstructs the clean fetal ECG on each abdominal channel (the main goal: morphology, not just heart rate).
2. An **R-peak heatmap head** that localises fetal QRS complexes. True detection F1 is not differentiable, so training uses a differentiable heatmap surrogate; real F1 is reported only at validation time.

This was written for a Sheba Medical Center final engineering project. Typical recordings are multichannel abdominal ECG plus a maternal chest lead, **without** a direct fetal reference. Supervised training therefore uses the public [FECGSYNDB](https://physionet.org/content/fecgsyndb/1.0.0/) simulator, and morphology is checked on public data that *does* have a scalp-electrode fetal ECG ([ADFECGDB](https://physionet.org/content/adfecgdb/1.0.0/)). Sheba sessions are for later consistency checks, not for paired supervised training.

## Pipeline

Supervised path, from stored components to the two network outputs. The demo smoke test runs this at **1 kHz** and about **3 dB** fetal SNR. Full FECGSYNDB training stays at the database rate of **250 Hz**. Sheba sessions have no paired fetal target, so they are a later consistency check, not this path.

```mermaid
flowchart TD
  subgraph src [Sources]
    mecg[Maternal ECG]
    fecg[Clean fetal ECG fecg1]
    noise[Noise]
    qrs[Fetal R-peak annotations]
  end
  mix["Mixture = mecg + fecg1 + noise"]
  sel["4 abdominal channels + chest lead"]
  prep["Resample, band-pass 1-100 Hz, notch 50 Hz"]
  win["Windows and one shared scale from the input"]
  unet[Multichannel 1D U-Net]
  wave[Waveform head: clean fetal ECG]
  heat[Heatmap head: fetal R-peaks]
  loss[Train: L1, MSE, gradient, STFT, heatmap, Dice]
  metrics["Validate: PCC, PRD, RMSE, QRS F1"]
  mecg --> mix
  fecg --> mix
  noise --> mix
  fecg --> prep
  qrs --> win
  mix --> sel --> prep --> win --> unet
  unet --> wave
  unet --> heat
  wave --> loss
  heat --> loss
  wave --> metrics
  heat --> metrics
```

The clean `fecg1` is filtered with the same resample, band-pass, and notch as the mixture, then windowed into the waveform target. R-peak annotations become the Gaussian heatmap target. Both heads are trained together; true QRS F1 is computed only at validation and test.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

A GPU is useful for the full database but not required. The trainer picks `cuda`, then `mps`, then `cpu` automatically (`--device auto`). Mixed precision (`--amp`) is used only on CUDA.

## FECGSYNDB file structure

The official PhysioNet dump (**fecgsyndb 1.0.0**, ~33 GB) does **not** store a pre-computed abdominal mixture. Each 5-minute simulation is a *set of separate 34-channel WFDB records*:

```
fecgsyndb/1.0.0/
  sub01/snr00dB/
    sub01_snr00dB_l1_c0_fecg1.{dat,hea,qrs}
    sub01_snr00dB_l1_c0_mecg.{dat,hea,qrs}
    sub01_snr00dB_l1_c0_noise1.{dat,hea}
    sub01_snr00dB_l1_c0_noise2.{dat,hea}    # present when the header says #nnoise:2
    ...
  sub01/snr03dB/ ...
  sub02/ ...
  sub10/
```

File-name tokens (`subXX_snrYYdB_lZ[_cW]_component`):

| Token | Meaning |
| --- | --- |
| `XX` | Simulated pregnancy / subject, `01`–`10` |
| `YY` | SNR in dB: `00`, `03`, `06`, `09`, `12` |
| `Z` | Repetition `1`–`5` |
| `cW` | Physiological case. **Omitted** for the noiseless baseline. Otherwise `c0` baseline+noise, `c1` fetal movement, `c2` HR acc/dec, `c3` uterine contraction, `c4` ectopics, `c5` twin pregnancy (`fecg1` **and** `fecg2`) |
| component | `mecg`, `fecg1` / `fecg2`, `noise1` / `noise2` / ... |

Each record is **34 channels, 250 Hz, 75,000 samples (5 min), 16-bit, gain 3000, units `nu`**:

- channels 1–32 (indices `0–31`): abdominal electrodes
- channels 33–34 (indices `32–33`): maternal chest reference leads

The abdominal **mixture is reconstructed by the loader**:

```
mixture = mecg + fecg1 [+ fecg2] [+ noise1 + noise2 + ...]
```

QRS annotations in the published PhysioNet files are `.qrs` attached to each component (`..._fecg1.qrs`, `..._mecg.qrs`). The FECGSYN MATLAB exporter can also write `.fqrs1` / `.mqrs` on the `mecg` record; the loader accepts both, and falls back to peak detection on clean `fecg1` if no annotation file is found.

### What the network sees

- **Input:** selected abdominal *mixture* channels, plus optionally a maternal reference (`--use-maternal-ref`, default on). `--maternal-ref-source mixture` (default) uses the chest-lead mixture, which is the realistic Sheba-like case. `clean_mecg` uses the oracle maternal ECG on those channels.
- **Target:** clean `fecg1` on the same abdominal channels.
- **Peaks:** fetal R-peak sample indices from `fecg1.qrs`.

By default only the first four abdominal channels (`0,1,2,3`) and chest lead `32` are used, so the input width is close to a typical clinical setup (and to ADFECGDB’s four abdominal leads). Change this with `--abdominal-channels` and `--maternal-ref-channels`.

Download the real database (do **not** pull the full 33 GB just to try the code — use the demo generator below first):

```bash
wget -r -N -c -np https://physionet.org/files/fecgsyndb/1.0.0/ -P data/
# or a single simulation (~10–15 MB of .dat files), for example:
# wget -r -N -c -np -A '*sub01_snr00dB_l1_c0*' \
#   https://physionet.org/files/fecgsyndb/1.0.0/sub01/snr00dB/ -P data/
```

## Preprocessing and training data

For every source (FECGSYN, ADFECGDB, later Sheba) the same pipeline is applied:

1. Resample to `--fs` (default **250 Hz**; FECGSYN is already 250 Hz). The Sheba-like demo smoke test generates and trains at **1000 Hz**, so this step is a no-op on that data.
2. Zero-phase Butterworth **band-pass 1–100 Hz**, with the high cutoff clipped below Nyquist.
3. Zero-phase **50 Hz notch** (disable with `--notch 0`; use 60 if that is your mains frequency).
4. Cut **1024-sample** windows at 250 Hz (~4.1 s). Training uses overlapping hops (`--hop-train 512`); validation/test are non-overlapping (`--hop-eval 1024`). At 1 kHz the same duration is **4096 / 2048 / 4096**.
5. **Normalise input and target with the same per-window scale**, computed from the input only (default: standard deviation). The scale is stored so amplitudes can be restored for RMSE / plots. Do not normalise the two signals independently — that would throw away how large the fetal component is relative to the mixture.
6. Drop empty / flat / rail-saturated windows.
7. **Split by subject** (`sub01`…`sub10`), never by window. Default `--split 7,1,2`.
8. Training augmentation (disable with `--no-augment`): global amplitude scaling, per-channel gain, baseline wander, Gaussian and EMG-like noise, small circular time shifts, abdominal channel dropout.

## Losses

Waveform (morphology) loss, weights configurable:

```
L_wave = w_l1 * L1 + w_mse * MSE + w_grad * |Δpred − Δtarget| + w_stft * |STFT(pred)|−|STFT(target)|
```

The gradient and STFT terms are there to stop the network smoothing away QRS edges and the small P/T waves.

R-peak loss (differentiable **surrogate**, not true F1):

```
L_peak = w_peak * (focal or BCE on the Gaussian heatmap) + w_dice * (soft Dice or soft-F1)
```

The heatmap target is a Gaussian of σ ≈ 12.5 ms centred on each fetal R-peak. **True QRS F1 cannot be a training loss**: it needs discrete `find_peaks` and a hard ±50 ms match. It is computed only during validation / test.

## Train

Smoke test on a tiny synthetic dataset before downloading anything. It matches a Sheba-like recording: **1 kHz**, fetal SNR **3 dB**, four abdominal leads plus one chest lead, and a ~4.1 s window (4096 samples). Three subjects, CPU, 2 epochs. `--snr 3` writes cases `c0` and `c1` at that SNR. The chest-lead index stays at the default `32`; on this 5-channel demo the loader uses the last channel.

```bash
python generate_demo_data.py \
  --output demo_data/fecgsyndb \
  --adfecgdb-dir demo_data/adfecgdb \
  --fs 1000 \
  --snr 3
python train.py \
  --data-root demo_data/fecgsyndb \
  --output-dir runs/smoke \
  --fs 1000 \
  --snr 03 \
  --window 4096 \
  --hop-train 2048 \
  --hop-eval 4096 \
  --split 1,1,1 \
  --epochs 2 \
  --batch-size 4 \
  --base-channels 16 \
  --depth 3 \
  --device cpu \
  --plots \
  --no-augment
```

Full-ish training once FECGSYNDB is on disk (adjust paths and GPU batch size):

```bash
python train.py \
  --data-root data/physionet.org/files/fecgsyndb/1.0.0 \
  --output-dir runs/fecgsyn_unet \
  --use-maternal-ref \
  --maternal-ref-source mixture \
  --abdominal-channels 0,1,2,3 \
  --maternal-ref-channels 32 \
  --split 7,1,2 \
  --epochs 50 \
  --batch-size 16 \
  --amp \
  --plots \
  --skip-twins
```

Useful flags: `--snr 00,03,06`, `--cases 0,1,2,3,4`, `--no-use-maternal-ref` (needed for a fair ADFECGDB run), `--best-metric f1|pcc|combined`, `--resume runs/.../last.pt`.

Outputs in `--output-dir`:

- `config.json`, `metrics.csv`
- `best.pt` / `last.pt` (model, optimiser, config, validation numbers)
- `test_metrics.json` if the test split is non-empty
- `plots/` if `--plots` is set

Validation each epoch reports waveform **PCC, PRD, RMSE** and true fetal QRS **SE / PPV / F1** (±50 ms, peaks from the heatmap with a ~250 ms refractory period).

## Evaluate on ADFECGDB

```bash
# Official database, 14.6 MB:
wget -r -N -c -np https://physionet.org/files/adfecgdb/1.0.0/ -P data/

python evaluate.py \
  --checkpoint runs/fecgsyn_unet/best.pt \
  --data-root data/physionet.org/files/adfecgdb/1.0.0 \
  --output-dir runs/adfecgdb_eval \
  --plots
```

Official files are `r01.edf`, `r01.edf.qrs`, … (1 kHz). Channel 0 is the direct scalp fetal ECG; channels 1–4 are abdominal. The evaluator also accepts MIT/WFDB demo records (`r01.dat/.hea/.qrs`) written by `generate_demo_data.py`.

**Caveats**

- ADFECGDB has **no chest lead**. If the checkpoint was trained with `--use-maternal-ref`, the missing reference is zero-filled and a warning is printed. For numbers you would quote, train a second model with `--no-use-maternal-ref`.
- The scalp electrode and the abdominal leads see the heart from different angles, so sample-wise PCC/PRD can be modest even when timing is good. The script polarity-aligns each extracted channel to the scalp lead before scoring, and reports the best abdominal channel. Interval errors (PR, QT, ST) on beat-averaged waveforms are the more meaningful morphology check; they are left as a follow-up.

## Sheba recordings

The four clinical sessions (abdominal + maternal chest, no direct fetal ECG) cannot provide a supervised waveform target. Use them after the model is trained:

- Pre-train on FECGSYNDB (ideally with the simulator calibrated to your sampling rate, electrode count and noise).
- Run a classical template-subtraction baseline that uses the chest lead to find maternal R-peaks.
- On Sheba data, check consistency rather than accuracy: stable beat-averaged fetal shape, physiologically plausible FHR (~110–160 bpm), low correlation of the residual with the chest lead, and qualitative agreement with the classical baseline.
- If you fine-tune, do it leave-one-session-out and never let windows from the same session appear in both train and test.

## Project layout

| File | Role |
| --- | --- |
| `train.py` | Training CLI, logging, checkpointing, validation F1 |
| `evaluate.py` | ADFECGDB evaluation |
| `generate_demo_data.py` | Tiny WFDB dataset for a smoke test |
| `data.py` | FECGSYN / ADFECGDB I/O, subject splits, windowing, augmentation |
| `preprocess.py` | Resample, band-pass, notch, shared-scale norm, heatmaps |
| `model.py` | Multichannel 1D U-Net, two heads |
| `losses.py` | Waveform + heatmap losses, with comments on why F1 is not a loss |
| `metrics.py` | PCC, PRD, RMSE, ±50 ms QRS F1 |
| `utils.py` | Device, seed, CLI helpers |

## Assumptions and limitations

- Default abdominal channel set is `0,1,2,3`, not all 32 FECGSYN abdominal leads. Use more channels if you want, but keep the same count at train and test time.
- Twin case `c5` includes `fecg2` in the *mixture* (realistic interference) while the target remains `fecg1`. `--skip-twins` drops those recordings.
- Demo data is a pulse-train toy, not FECGSYN. Numbers from the smoke test are only there to prove the pipeline runs.
- A model trained only on synthetic data can drop on real abdominal recordings (domain shift). Plan for noise augmentation, careful simulator calibration, and public real-data tests (ADFECGDB, and NIFEADB / NInFEA if you want a chest-lead match).
