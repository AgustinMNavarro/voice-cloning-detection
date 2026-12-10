"""Clone voices with Chatterbox (Resemble AI) from the XTTS project's reference clips.

Same design as xtts-project/src/xtts_project/clone_voices.py so the two cloners can be
compared directly: same reference clips, same 5 test sentences per style, same seed per
sentence (SEED + sentence number), same file names. Only the cloner changes.

Chatterbox only uses part of the reference (checked in chatterbox/tts.py, v0.1.7):
  - first 6 s  -> speech prompt tokens (T3)
  - first 10 s -> decoder reference (S3Gen)
  - whole clip -> voice-encoder speaker embedding
So by default only the 15 s references are used (90 clones). --durations 15 30 60 90
reproduces the full XTTS grid (360 clones) if wanted.

Every Chatterbox output carries the Perth watermark by default. --no-watermark is the
watermark check: each clone is generated ONCE and saved twice, as the raw output
(clones/no_watermark/) and as the same audio with the Perth watermark added
(clones/watermark_twin/). The two files differ only by the watermark.

Safety:
- Reads xtts-project/data/reference/ only; writes only to clones/<variant>/.
- Never overwrites an existing clone (delete it by hand to redo it).

Usage (from chatterbox-experiment/, with .venv active):
    python scripts/clone_voices_chatterbox.py --participant P01 --style prof   # quick test
    python scripts/clone_voices_chatterbox.py                                 # all 90 clones
    python scripts/clone_voices_chatterbox.py --no-watermark                  # variant
"""
import argparse, csv, time, wave
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REF_DIR = ROOT.parent / "xtts-project" / "data" / "reference"

PARTICIPANTS = ["P01", "P02", "P03", "P04", "P05", "P06"]
SEED = 1234  # same as XTTS: torch.manual_seed(SEED + sentence number)

# Chatterbox generation settings (library defaults in v0.1.7, written out for the record)
GEN = dict(exaggeration=0.5, cfg_weight=0.5, temperature=0.8,
           repetition_penalty=1.2, min_p=0.05, top_p=1.0)

# Identical to xtts-project/src/xtts_project/clone_voices.py
SENTENCES = {
    "prof": [
        "These sessions are designed to streamline our internal communication channels and improve our data analysis workflows across all active project tracks.",
        "Participation is mandatory for all senior staff members, and optional but highly recommended for junior analysts.",
        "Finally, I would like to thank everyone for their dedication and hard work throughout this demanding quarter.",
        "Our collective efforts have yielded significant improvements in operational efficiency and project delivery times.",
        "Please let me know if you encounter any technical issues while accessing the shared drive, and I look forward to our discussion later this morning.",
    ],
    "friend": [
        "The plot twists in the second half of the season are absolutely mind-blowing, and I really want to discuss the finale with you without spoiling anything.",
        "We should definitely binge-watch the remaining episodes together if you're free this Sunday afternoon.",
        "Anyway, text me whenever you see this message so we can figure out the exact plans for tonight.",
        "If you're too tired after work, we can just order some takeaway and chill at my place instead.",
        "Talk to you soon and catch you later!",
    ],
    "mother": [
        "The weather is supposed to be really nice and sunny, and it would be wonderful to take a peaceful walk together and enjoy the fresh air.",
        "I can pack some snacks and tea for us to bring along.",
        "Anyway, give me a quick call or send me a text whenever you get a chance.",
        "Take good care of yourself, don't overexert yourself with the housework, and I'll see you in a little while.",
        "Sending you a big hug and lots of love!",
    ],
}


def load_model(device):
    # Mac fix (from Chatterbox's example_for_mac.py): load weights onto the chosen device
    orig_load = torch.load
    def patched_load(*a, **kw):
        kw.setdefault("map_location", torch.device(device))
        return orig_load(*a, **kw)
    torch.load = patched_load
    from chatterbox.tts import ChatterboxTTS
    return ChatterboxTTS.from_pretrained(device=device)


def write_wav(path, wav, sr, out_dir):
    path = Path(path).resolve()
    if out_dir.resolve() not in path.parents:
        raise RuntimeError(f"Refusing to write outside {out_dir}: {path}")
    pcm = np.clip(np.asarray(wav, dtype=np.float32), -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((pcm * 32767).astype(np.int16).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participant", choices=PARTICIPANTS, help="default: all six")
    ap.add_argument("--style", choices=list(SENTENCES), help="default: all three styles")
    ap.add_argument("--durations", type=int, nargs="+", default=[15], choices=[15, 30, 60, 90])
    ap.add_argument("--no-watermark", action="store_true", help="skip the Perth watermark")
    ap.add_argument("--device", default=None, help="mps or cpu (default: mps if available)")
    args = ap.parse_args()

    participants = [args.participant] if args.participant else PARTICIPANTS
    styles = [args.style] if args.style else list(SENTENCES)
    variant = "no_watermark" if args.no_watermark else "watermark"
    out_dir = ROOT / "clones" / variant
    manifest = ROOT / "clones" / f"manifest_{variant}.csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading Chatterbox on {device} ...")
    model = load_model(device)
    sr = model.sr  # 24 kHz
    captured = {}
    twin_dir = ROOT / "clones" / "watermark_twin"
    if args.no_watermark:
        twin_dir.mkdir(parents=True, exist_ok=True)
        orig_apply = model.watermarker.apply_watermark
        def keep_raw(wav, sample_rate):
            captured["raw"] = np.array(wav, copy=True)
            captured["wm"] = orig_apply(wav, sample_rate=sample_rate)
            return captured["raw"]
        model.watermarker.apply_watermark = keep_raw

    import chatterbox
    version = getattr(chatterbox, "__version__", "0.1.7")

    new_manifest = not manifest.exists()
    with open(manifest, "a", newline="") as mf:
        log = csv.writer(mf)
        if new_manifest:
            log.writerow(["output", "reference", "ref_s", "style", "sentence", "text", "seed",
                          "duration_s", "gen_time_s", "device", "watermark", "chatterbox",
                          *GEN.keys()])
        for p in participants:
            for style in styles:
                for d in args.durations:
                    ref = REF_DIR / f"{p}_{style}_ref{d:03d}.wav"
                    if not ref.exists():
                        raise SystemExit(f"Reference not found: {ref}")
                    model.prepare_conditionals(str(ref), exaggeration=GEN["exaggeration"])
                    for i, text in enumerate(SENTENCES[style], start=1):
                        out = out_dir / f"{p}_{style}_ref{d:03d}_s{i:02d}.wav"
                        if out.exists():
                            print(f"exists, skipped: {out.name}")
                            continue
                        torch.manual_seed(SEED + i)
                        t0 = time.time()
                        wav = model.generate(text, **GEN).squeeze(0).numpy()
                        write_wav(out, wav, sr, out_dir)
                        if args.no_watermark:
                            write_wav(twin_dir / out.name, captured["wm"], sr, twin_dir)
                        dur, gen = len(wav) / sr, time.time() - t0
                        log.writerow([out.relative_to(ROOT), ref.name, d, style, i, text,
                                      SEED + i, f"{dur:.2f}", f"{gen:.1f}", device,
                                      not args.no_watermark, version, *GEN.values()])
                        mf.flush()
                        print(f"{out.name}: {dur:.1f} s of audio in {gen:.1f} s")
    print(f"Done. Clones in {out_dir.relative_to(ROOT)}, log in {manifest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
