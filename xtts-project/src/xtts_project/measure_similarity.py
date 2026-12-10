"""Measure how similar each clone is to the participant's real voice.

For every participant and style:
- Extracts a speaker embedding (XTTS speaker encoder) from each real test fragment
  in data/real_test/ and from each clone in data/cloned/.
- Compares each clone with the average embedding of the 5 real fragments
  (cosine similarity: 1.0 = identical voice fingerprint).
- As a baseline, compares each real fragment with the other 4 real fragments
  of the same recording: the ceiling a clone could reach.

Reads only; writes results/similarity.csv.

Usage (from the project root, after cloning):
    .venv/bin/python src/xtts_project/measure_similarity.py
"""
import csv
from collections import defaultdict
from pathlib import Path
import torch
import torch.nn.functional as F
from TTS.api import TTS

ROOT = Path(__file__).resolve().parents[2]
REAL_DIR = ROOT / "data" / "real_test"
CLONE_DIR = ROOT / "data" / "cloned"
OUT = ROOT / "results" / "similarity.csv"
MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
DURATIONS = [15, 30, 60, 90]


def embed(model, path):
    _, spk = model.get_conditioning_latents(audio_path=[str(path)], max_ref_length=30,
                                            gpt_cond_len=6, gpt_cond_chunk_len=6)
    return spk.flatten().cpu()


def main():
    print("Loading XTTS speaker encoder ...")
    model = TTS(MODEL).to("cpu").synthesizer.tts_model
    OUT.parent.mkdir(parents=True, exist_ok=True)

    real = defaultdict(list)  # (participant, style) -> list of (name, embedding)
    for f in sorted(REAL_DIR.glob("P*_*_t*.wav")):
        p, style, _ = f.stem.split("_")
        real[(p, style)].append((f.name, embed(model, f)))

    rows, by_cond = [], defaultdict(list)
    for (p, style), items in sorted(real.items()):
        embs = torch.stack([e for _, e in items])
        centroid = embs.mean(0)
        # baseline: each real fragment vs the mean of the other real fragments
        for i, (name, e) in enumerate(items):
            others = torch.cat([embs[:i], embs[i + 1:]]).mean(0)
            s = float(F.cosine_similarity(e, others, dim=0))
            rows.append([p, style, "real", "", name, f"{s:.4f}"])
            by_cond["real"].append(s)
        for d in DURATIONS:
            for f in sorted(CLONE_DIR.glob(f"{p}_{style}_ref{d:03d}_s*.wav")):
                s = float(F.cosine_similarity(embed(model, f), centroid, dim=0))
                rows.append([p, style, "clone", d, f.name, f"{s:.4f}"])
                by_cond[d].append(s)
        print(f"{p} {style}: done")

    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["participant", "style", "kind", "ref_s", "file", "similarity_to_real"])
        w.writerows(rows)

    print("\nAverage similarity to the participant's real voice:")
    print(f"  real vs real (baseline): {sum(by_cond['real'])/len(by_cond['real']):.3f}  (n={len(by_cond['real'])})")
    for d in DURATIONS:
        v = by_cond[d]
        if v:
            print(f"  clones ref {d:>2d} s:        {sum(v)/len(v):.3f}  (n={len(v)})")
    print(f"\nDetails saved to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
