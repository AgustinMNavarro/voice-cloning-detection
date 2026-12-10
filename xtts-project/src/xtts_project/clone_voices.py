"""Clone voices with XTTS v2 from the reference clips in data/reference/.

For every reference clip (15, 30, 60, 90 s) it generates the 5 test sentences of the
same style. Only the reference changes between durations: same text, same seed.

Safety:
- Reads data/reference/ only; writes only to data/cloned/.
- Never overwrites an existing clone (delete it by hand if you want to redo it).

Usage (from the project root, on your Mac):
    .venv/bin/python src/xtts_project/clone_voices.py --participant P01 --style prof
    .venv/bin/python src/xtts_project/clone_voices.py --participant P01
"""
import argparse, csv, time, wave
from pathlib import Path
import numpy as np
import torch
from TTS.api import TTS

ROOT = Path(__file__).resolve().parents[2]
REF_DIR = ROOT / "data" / "reference"
OUT_DIR = ROOT / "data" / "cloned"
MANIFEST = ROOT / "data" / "manifest_clones.csv"

MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
DURATIONS = [15, 30, 60, 90]
# XTTS defaults only use the first 6 s (GPT latents) and 30 s (speaker embedding)
# of the reference. We raise both limits so every duration is really used.
MAX_REF_LENGTH = 90
GPT_COND_LEN = 90
GPT_COND_CHUNK_LEN = 4   # value in the XTTS model config: latents averaged over 4 s chunks
SEED = 1234              # same seed for the same sentence across durations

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


def write_wav(path, wav, sr):
    path = Path(path).resolve()
    if OUT_DIR.resolve() not in path.parents:
        raise RuntimeError(f"Refusing to write outside data/cloned/: {path}")
    pcm = np.clip(np.asarray(wav, dtype=np.float32), -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((pcm * 32767).astype(np.int16).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participant", required=True, help="e.g. P01")
    ap.add_argument("--style", choices=list(SENTENCES), help="default: all three styles")
    args = ap.parse_args()
    styles = [args.style] if args.style else list(SENTENCES)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading XTTS on {device} ...")
    model = TTS(MODEL).to(device).synthesizer.tts_model
    cfg = model.config
    sr = cfg.audio.output_sample_rate  # 24 kHz
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    new_manifest = not MANIFEST.exists()
    with open(MANIFEST, "a", newline="") as mf:
        log = csv.writer(mf)
        if new_manifest:
            log.writerow(["output", "reference", "ref_s", "style", "sentence", "text", "seed",
                          "duration_s", "gen_time_s", "max_ref_length", "gpt_cond_len"])
        for style in styles:
            embeddings = {}
            for d in DURATIONS:
                ref = REF_DIR / f"{args.participant}_{style}_ref{d:03d}.wav"
                gpt_latent, spk_emb = model.get_conditioning_latents(
                    audio_path=[str(ref)], max_ref_length=MAX_REF_LENGTH,
                    gpt_cond_len=GPT_COND_LEN, gpt_cond_chunk_len=GPT_COND_CHUNK_LEN)
                embeddings[d] = spk_emb.flatten().cpu()
                for i, text in enumerate(SENTENCES[style], start=1):
                    out = OUT_DIR / f"{args.participant}_{style}_ref{d:03d}_s{i:02d}.wav"
                    if out.exists():
                        print(f"exists, skipped: {out.name}")
                        continue
                    torch.manual_seed(SEED + i)
                    t0 = time.time()
                    wav = model.inference(
                        text, "en", gpt_latent, spk_emb,
                        temperature=cfg.temperature, length_penalty=cfg.length_penalty,
                        repetition_penalty=cfg.repetition_penalty, top_k=cfg.top_k, top_p=cfg.top_p,
                    )["wav"]
                    write_wav(out, wav, sr)
                    dur, gen = len(wav) / sr, time.time() - t0
                    log.writerow([out.relative_to(ROOT), ref.relative_to(ROOT), d, style, i, text,
                                  SEED + i, f"{dur:.2f}", f"{gen:.1f}", MAX_REF_LENGTH, GPT_COND_LEN])
                    mf.flush()
                    print(f"{out.name}: {dur:.1f} s of audio in {gen:.1f} s")
            # Check that longer references really change the voice embedding.
            # If all similarities are 1.000, the length limits are not being applied.
            sims = [float(torch.nn.functional.cosine_similarity(embeddings[15], embeddings[d], dim=0))
                    for d in DURATIONS[1:]]
            print(f"[{style}] speaker-embedding similarity to ref015 -> "
                  + ", ".join(f"{d}s: {s:.3f}" for d, s in zip(DURATIONS[1:], sims)))


if __name__ == "__main__":
    main()
