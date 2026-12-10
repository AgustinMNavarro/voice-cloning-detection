"""Cut the original recordings into reference clips and real test fragments.

Safety:
- Originals in Voices/ are only opened for reading; the script refuses to write inside Voices/.
- By default it only prints what it would do (dry run). Use --run to write files.
- Existing output files are never overwritten unless --overwrite is given.

Usage (from the project root):
    python src/xtts_project/cut_audio.py          # dry run
    python src/xtts_project/cut_audio.py --run    # write the clips
"""
import argparse, csv, wave
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VOICES = ROOT / "Voices"
REF_DIR = ROOT / "data" / "reference"
TEST_DIR = ROOT / "data" / "real_test"
MANIFEST = ROOT / "data" / "manifest_cuts.csv"

REF_DURATIONS = [15, 30, 60, 90]   # seconds, cut from the start
TEST_WINDOW = 30.0                 # seconds at the end reserved for real test clips
N_FRAGMENTS = 5                    # real test fragments per recording (~6 s each)
SNAP = 0.8                         # search +/- 0.8 s around each cut for a pause
FADE = 0.010                       # 10 ms fade to avoid clicks
STYLES = {"prof": "prof_file", "friend": "friend_file", "mother": "mother_file"}


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2, f"{path}: expected mono 16-bit"
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).copy()
    return x, sr


def write_wav(path, x, sr, overwrite):
    path = Path(path).resolve()
    if VOICES.resolve() in path.parents:
        raise RuntimeError(f"Refusing to write inside Voices/: {path}")
    if path.exists() and not overwrite:
        return "exists (skipped)"
    n = int(FADE * sr)
    y = x.astype(np.float32)
    ramp = np.linspace(0, 1, n, dtype=np.float32)
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(np.round(y).astype(np.int16).tobytes())
    return "written"


def frame_energy(x, sr, hop=0.02):
    h = int(hop * sr); n = len(x) // h
    f = x[: n * h].astype(np.float32).reshape(n, h)
    return np.sqrt((f ** 2).mean(1)), hop


def quietest(energy, hop, t0, t1):
    """Time (s) of the quietest frame between t0 and t1: a natural pause to cut at."""
    a, b = int(t0 / hop), max(int(t1 / hop), int(t0 / hop) + 1)
    return (a + int(np.argmin(energy[a:b]))) * hop


def plan_file(code, style, path):
    x, sr = read_wav(path)
    total = len(x) / sr
    cuts = []
    for d in REF_DURATIONS:
        cuts.append(("reference", REF_DIR / f"{code}_{style}_ref{d:03d}.wav", 0.0, float(d)))
    energy, hop = frame_energy(x, sr)
    start = max(float(REF_DURATIONS[-1]), total - TEST_WINDOW)
    start = quietest(energy, hop, start, min(start + 1.5, total))  # don't start mid-word
    step = (total - start) / N_FRAGMENTS
    bounds = [start]
    for k in range(1, N_FRAGMENTS):
        target = start + k * step
        bounds.append(quietest(energy, hop, target - SNAP, target + SNAP))  # cut at a pause
    bounds.append(total)
    for i in range(N_FRAGMENTS):
        cuts.append(("real_test", TEST_DIR / f"{code}_{style}_t{i + 1:02d}.wav", bounds[i], bounds[i + 1]))
    return x, sr, total, cuts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="actually write the files")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    rows = []
    with open(ROOT / "participants.csv", newline="") as f:
        for p in csv.DictReader(f):
            for style, col in STYLES.items():
                src = VOICES / p["folder"] / p[col]
                x, sr, total, cuts = plan_file(p["code"], style, src)
                for kind, out, t0, t1 in cuts:
                    status = "dry run"
                    if args.run:
                        out.parent.mkdir(parents=True, exist_ok=True)
                        status = write_wav(out, x[int(t0 * sr): int(t1 * sr)], sr, args.overwrite)
                    rows.append([src.relative_to(ROOT), out.relative_to(ROOT), kind,
                                 f"{t0:.2f}", f"{t1:.2f}", f"{t1 - t0:.2f}", status])

    for r in rows:
        print(f"{r[2]:9s} {str(r[1]):40s} {r[3]:>7s}-{r[4]:>7s}  ({r[5]} s)  {r[6]}")
    n_ref = sum(r[2] == "reference" for r in rows); n_test = len(rows) - n_ref
    print(f"\n{n_ref} reference clips, {n_test} real test fragments")
    if args.run:
        with open(MANIFEST, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["source", "output", "kind", "start_s", "end_s", "duration_s", "status"])
            w.writerows(rows)
        print(f"Manifest written to {MANIFEST.relative_to(ROOT)}")
    else:
        print("Dry run: nothing was written. Use --run to write the files.")


if __name__ == "__main__":
    main()
