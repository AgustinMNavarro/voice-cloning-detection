# Voice cloning vs. deepfake detection (RUC Basic Project 3)

Does more reference audio make an XTTS voice clone harder to detect?
Six participants, three speaking styles, clones made from 15, 30, 60 and 90 s of
reference audio, scored by the AntiDeepfake detector.

## Environments

| Environment | Location | Used for |
| --- | --- | --- |
| XTTS (Python 3.11, coqui-tts) | `xtts-project/.venv` | cutting, cloning, similarity |
| AntiDeepfake (Python 3.9, torch 2.6.0 CPU, fairseq 0.12.2) | `~/Projects/antideepfake/.venv` | detection |

fairseq is not compatible with the XTTS environment, so the detector has its own.

## Pipeline (run from the project root)

| Step | Command | Output |
| --- | --- | --- |
| 1. Cut recordings | `python3 src/xtts_project/cut_audio.py --run` | `data/reference/` (72 clips: 15/30/60/90 s), `data/real_test/` (90 fragments from the last 30 s), `data/manifest_cuts.csv` |
| 2. Clone voices | `.venv/bin/python src/xtts_project/clone_voices.py --participant P01` (P01 to P06) | `data/cloned/` (360 clones), `data/manifest_clones.csv` |
| 3. Similarity to real voice | `.venv/bin/python src/xtts_project/measure_similarity.py` | `results/similarity.csv` |
| 4. Detect (clean) | `~/Projects/antideepfake/.venv/bin/python src/xtts_project/detect_deepfake.py clean` | `data/processed/`, `results/scores_clean.csv` |
| 5. Simulate channels | `python3 src/xtts_project/simulate_channel.py phone` (and `voip`) | `data/channel/phone/`, `data/channel/voip/` |
| 6. Detect (channels) | `~/Projects/antideepfake/.venv/bin/python src/xtts_project/detect_deepfake.py phone voip` | `results/scores_phone.csv`, `results/scores_voip.csv` |
| 7. Metrics | `python3 src/xtts_project/compute_metrics.py clean` (and `phone`, `voip`) | `results/metrics_<condition>.csv` |

Key settings: XTTS v2 with `max_ref_length` and `gpt_cond_len` raised to 90 s (defaults
10 s and 12 s), fixed seed per sentence; detector `nii-yamagishilab/wav2vec-large-anti-deepfake`
used without fine-tuning, decision threshold 0.5 (authors' default); every clip mono,
16 kHz, silence-trimmed with the same rule.

## Conditions

- **clean**: audio as recorded / as generated.
- **phone**: G.711 mu-law at 8 kHz (narrowband phone call), decoded back to 16 kHz.
- **voip**: Opus at 16 kbit/s, VoIP mode (messaging-app call), decoded back to 16 kHz.

Channels are applied identically to real and cloned clips.

## Results so far

**Clean (24 Nov 2026):** the detector separates real and cloned speech perfectly.
EER 0 % and FAR 0 % at every reference duration; FRR 1.1 % (1 of 90 real clips,
`P03_mother_t05.wav`). Reference duration has no measurable effect: a ceiling effect.
See `results/metrics_clean.csv`.

**Phone and VoIP channels (24 Nov 2026):** same picture. FAR 0 % and FRR 1.1 % in both
channels; EER 0 % at every duration except VoIP at 60 s (1.1 %, caused by the same real
clip scoring below one clone). The rejected real clip is `P03_mother_t05.wav` in all three
conditions. The phone channel removes everything above 4 kHz (where clean clones carry
about 5x more energy than the real recordings), yet detection is unaffected, so that
microphone difference does not explain it. See `results/metrics_phone.csv`,
`results/metrics_voip.csv`.

**Similarity to the real voice** (XTTS speaker encoder, cosine): clones 0.629 (15 s),
0.643 (30 s), 0.656 (60 s), 0.658 (90 s); real vs. real baseline 0.841.

## Data protection

Recordings are real people's voices. `Voices/`, `data/` and
`participants.csv` are excluded from git and are deleted when the project ends,
as agreed in the consent form.
