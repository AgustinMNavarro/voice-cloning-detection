# Voice cloning vs. deepfake detection

Code and detector scores for two experiments from a Roskilde University (RUC) semester project on the ethics of detection errors in voice cloning.

- **Experiment 1 (XTTS).** Six participants, three speaking styles, voice clones made with XTTS v2 from 15, 30, 60 and 90 seconds of reference audio, scored by the AntiDeepfake detector in clean, phone and VoIP conditions.
- **Experiment 2 (Chatterbox).** The same procedure with a second cloner, Chatterbox, which was released after the detector's training data.

## What is included

| Folder | Contents |
|---|---|
| `xtts-project/` | Code for cutting the recordings, cloning with XTTS, pre-processing, transmission channels, detection, similarity and metrics. `results/` holds the detector scores, metrics and similarity values. |
| `chatterbox-experiment/` | Code for cloning with Chatterbox and for scoring and comparing its clones. It reuses the pre-processing, channel and metric code of `xtts-project/`. `results/` holds its scores, metrics and similarity values. |
| `antideepfake/` | `requirements.txt` for the detector's Python environment. |

**Not included:** the recordings, reference clips and clones. They are real people's voices, and the participants consented to their use within the project only. The score files identify participants only by the codes P01–P06.

All tables in the report can be recomputed from the score files in `results/` without the recordings (see "Recompute the metrics" below).

## Environments

The experiments were run on a MacBook Air (Apple M5). Three separate Python environments are needed, because the detector's library (fairseq) is not compatible with the cloning libraries. Keep the three folders side by side, as in this repository.

| Environment | Folder | Python | Install |
|---|---|---|---|
| XTTS | `xtts-project/.venv` | 3.11 | `uv sync` (uses `pyproject.toml` and `uv.lock`) |
| Chatterbox | `chatterbox-experiment/.venv` | 3.11 | `python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt` |
| AntiDeepfake | `antideepfake/.venv` | 3.9 | `python3.9 -m venv .venv && .venv/bin/pip install -r requirements.txt` |

`ffmpeg` is also needed for the phone and VoIP conditions.

Note: Chatterbox's watermarking library needs `setuptools<81` (it imports `pkg_resources`); `requirements.txt` already pins `setuptools==80.10.2`.

## Recompute the metrics (no recordings needed)

```bash
# Experiment 1
cd xtts-project
python3 src/xtts_project/compute_metrics.py clean    # also: phone, voip
python3 src/xtts_project/threshold_sweep.py

# Experiment 2
cd ../chatterbox-experiment
python3 scripts/compute_metrics_chatterbox.py --variant no_watermark
```

These scripts only need `numpy`.

## Run the full pipeline (needs recordings)

1. Put the recordings in `xtts-project/Voices/<folder>/` and list them in `xtts-project/participants.csv` (see `participants.example.csv`): one row per participant with a code (P01–P06) and the three file names. Recordings must be mono, 16-bit WAV.
2. Run the steps in `xtts-project/README.md` (cutting, cloning, similarity, detection, channels, metrics).
3. For experiment 2, run from `chatterbox-experiment/`:

```bash
python scripts/clone_voices_chatterbox.py --no-watermark --durations 15 30 60 90
../antideepfake/.venv/bin/python scripts/detect_chatterbox.py --variant no_watermark
python3 scripts/compute_metrics_chatterbox.py --variant no_watermark
../xtts-project/.venv/bin/python scripts/measure_similarity_chatterbox.py
```

Settings: XTTS v2 with `max_ref_length` and `gpt_cond_len` raised to 90 s and a fixed seed per sentence (1234 + sentence number); Chatterbox (chatterbox-tts 0.1.7) with library defaults, the same seeds, and its watermark removed; detector `nii-yamagishilab/wav2vec-large-anti-deepfake` used without fine-tuning, main threshold 0.5. The full list of parameters is in the report's reproducibility appendix.

## Results files

| File | Contents |
|---|---|
| `*/results/scores_*.csv` | One row per clip: participant, style, reference duration, sentence, duration, P(real) |
| `*/results/metrics_*.csv` | FAR, FRR and EER per condition, reference duration, style and participant |
| `*/results/threshold_sweep*.csv` | False acceptances and false rejections at nine thresholds |
| `*/results/similarity*.csv` | Cosine similarity between each clone and the participant's real voice |

In `chatterbox-experiment/results/`, `no_watermark` is the main variant; `watermark` and `watermark_twin` are the watermark check (the same clips with the Perth watermark).
