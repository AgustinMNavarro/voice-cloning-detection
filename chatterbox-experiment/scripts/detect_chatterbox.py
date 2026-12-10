"""Score the Chatterbox clones with AntiDeepfake, in the clean, phone and VoIP conditions.

Reuses the XTTS project's code so the treatment is identical:
  - model class, loading and preprocessing (mono, 16 kHz, silence trimming, layer norm)
    are imported from xtts-project/src/xtts_project/detect_deepfake.py
  - the phone and VoIP codec settings are imported from simulate_channel.py
Only the clones are scored here. The 90 real fragments were already scored with the
same detector and the same preprocessing in xtts-project/results/scores_<cond>.csv;
compute_metrics_chatterbox.py combines those real scores with these clone scores.

Writes only inside chatterbox-experiment/: data/<variant>/processed/,
data/<variant>/channel/<cond>/ and results/scores_<variant>_<cond>.csv.
Files already scored are skipped, so it can be resumed.

Run with the AntiDeepfake environment (Python 3.9 + fairseq), from chatterbox-experiment/:
    ~/Projects/antideepfake/.venv/bin/python scripts/detect_chatterbox.py
    ~/Projects/antideepfake/.venv/bin/python scripts/detect_chatterbox.py --variant no_watermark
"""
import argparse
import csv
import importlib.util
import subprocess
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
XTTS_SRC = ROOT.parent / "xtts-project" / "src" / "xtts_project"


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, XTTS_SRC / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


det = load_module("detect_deepfake")      # same model + preprocessing as XTTS
chan = load_module("simulate_channel")    # same codec settings as XTTS


def load_detector():
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    print(f"Loading {det.MODEL_ID} ...")
    model = det.DeepfakeDetector.from_pretrained(det.MODEL_ID).to(det.device).eval()
    ckpt = load_file(hf_hub_download(det.MODEL_ID, "model.safetensors"))
    missing = sorted(set(model.state_dict()) - set(ckpt))
    print(f"Weights check: {len(ckpt)} in checkpoint, {len(missing)} missing")
    if missing:
        raise RuntimeError(f"Model weights not loaded correctly, e.g. {missing[:5]}")
    return model


def make_channel(cond, proc_dir, out_dir):
    """Encode + decode every processed clip, exactly like simulate_channel.py."""
    suffix, enc = chan.CHANNELS[cond]
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for f in sorted(proc_dir.glob("*.wav")):
            out = out_dir / f.name
            if out.exists():
                continue
            coded = Path(tmp) / (f.stem + suffix)
            chan.run(["ffmpeg", "-y", "-i", str(f), *enc, str(coded)])
            chan.run(["ffmpeg", "-y", "-i", str(coded), "-ar", "16000", "-ac", "1",
                      "-c:a", "pcm_s16le", str(out)])


def score(cond, files, model, out_csv, proc_dir):
    done = set()
    if out_csv.exists():
        with open(out_csv, newline="") as fh:
            done = {r["file"] for r in csv.DictReader(fh)}
    todo = [f for f in files if f.name not in done]
    print(f"[{cond}] {len(files)} clones, {len(done)} already scored, {len(todo)} to go")
    if not todo:
        return
    new = not out_csv.exists()
    with open(out_csv, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["file", "label", "participant", "style", "ref_s", "item",
                        "duration_s", "p_real", "logit_real_minus_fake"])
        t0 = time.time()
        for k, f in enumerate(todo, start=1):
            if cond == "clean":
                wav = det.trim_silence(det.load_mono_16k(f))
                det.save_wav(proc_dir / f.name, wav)
            else:
                wav = det.load_mono_16k(f)  # already processed + passed through the channel
            with torch.no_grad():
                x = torch.nn.functional.layer_norm(wav, wav.shape).unsqueeze(0)
                logits = model(x)[0]
                p_real = float(torch.softmax(logits, dim=0)[1])
            d = det.describe(f, "spoof")
            w.writerow([f.name, "spoof", d["participant"], d["style"], d["ref_s"], d["item"],
                        f"{len(wav) / det.SR:.2f}", f"{p_real:.6f}",
                        f"{float(logits[1] - logits[0]):.4f}"])
            fh.flush()
            if k % 10 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"[{cond}] {k}/{len(todo)} done, {el / k:.1f} s per file")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="watermark", choices=["watermark", "no_watermark", "watermark_twin"])
    ap.add_argument("conditions", nargs="*", default=["clean", "phone", "voip"])
    args = ap.parse_args()

    clone_dir = ROOT / "clones" / args.variant
    proc_dir = ROOT / "data" / args.variant / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    clones = sorted(clone_dir.glob("P*_ref*_s*.wav"))
    if not clones:
        raise SystemExit(f"No clones in {clone_dir}")

    model = load_detector()
    for cond in args.conditions:
        out_csv = ROOT / "results" / f"scores_{args.variant}_{cond}.csv"
        if cond == "clean":
            files = clones
        else:
            if "clean" not in args.conditions and not any(proc_dir.glob("*.wav")):
                raise SystemExit("Run the clean condition first (it makes the processed clips).")
            ch_dir = ROOT / "data" / args.variant / "channel" / cond
            make_channel(cond, proc_dir, ch_dir)
            files = sorted(ch_dir.glob("*.wav"))
        score(cond, files, model, out_csv, proc_dir)
        print(f"[{cond}] saved to {out_csv.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
