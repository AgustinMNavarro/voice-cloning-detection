"""Pass every processed clip (real and cloned) through a simulated transmission channel.

Real scam calls rarely deliver clean studio audio: the voice travels through a phone
network or a messaging app. ASVspoof 5 found codecs among the hardest conditions for
detectors. Both channels are applied identically to real and cloned clips.

  phone : landline / mobile call. Downsample to 8 kHz and encode with G.711 mu-law
          (narrowband, 300-3400 Hz band in practice), then decode back to 16 kHz.
  voip  : messaging-app call (e.g. WhatsApp-style). Encode with Opus at 16 kbit/s,
          VoIP mode, then decode back to 16 kHz.

Reads data/processed/ (16 kHz, trimmed). Writes data/channel/<condition>/.
Needs ffmpeg. Usage (from the project root):
    python3 src/xtts_project/simulate_channel.py phone
    python3 src/xtts_project/simulate_channel.py voip
"""
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "processed"

CHANNELS = {
    # (container suffix, encoder args)
    "phone": (".wav", ["-ar", "8000", "-ac", "1", "-c:a", "pcm_mulaw"]),
    "voip": (".ogg", ["-ar", "16000", "-ac", "1", "-c:a", "libopus", "-b:a", "16k",
                      "-application", "voip"]),
}


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def main():
    cond = sys.argv[1]
    suffix, enc = CHANNELS[cond]
    out_dir = ROOT / "data" / "channel" / cond
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(SRC.glob("*.wav"))
    with tempfile.TemporaryDirectory() as tmp:
        for k, f in enumerate(files, start=1):
            out = out_dir / f.name
            if out.exists():
                continue
            coded = Path(tmp) / (f.stem + suffix)
            run(["ffmpeg", "-y", "-i", str(f), *enc, str(coded)])                     # encode
            run(["ffmpeg", "-y", "-i", str(coded), "-ar", "16000", "-ac", "1",
                 "-c:a", "pcm_s16le", str(out)])                                      # decode
            if k % 50 == 0 or k == len(files):
                print(f"{cond}: {k}/{len(files)}")
    print(f"Done: {len(list(out_dir.glob('*.wav')))} files in {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
