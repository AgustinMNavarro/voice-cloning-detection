"""Score every real test fragment and every clone with the AntiDeepfake detector.

Model: nii-yamagishilab/wav2vec-large-anti-deepfake (Wav2Vec2-Large, trained with
data augmentation), used as released, without fine-tuning (Ge et al., 2025).
The model class below follows the inference code on the model's Hugging Face page.

Pipeline for every file (real and cloned get exactly the same treatment):
  1. load, mix to mono, resample to 16 kHz
  2. trim leading/trailing silence (same energy rule for all files)
  3. save the processed copy to data/processed/ (for inspection)
  4. layer-normalise the waveform (as in the authors' code) and run the detector
  5. softmax -> probability that the clip is bona fide (real)

Safety: reads data/real_test/ and data/cloned/; writes only data/processed/ and
results/scores.csv. Files already in scores.csv are skipped, so it can be resumed.

Conditions:
  clean        : data/real_test/ + data/cloned/ -> results/scores_clean.csv
  phone, voip  : data/channel/<condition>/ (made by simulate_channel.py from the
                 processed clean clips) -> results/scores_<condition>.csv
                 These are already 16 kHz and trimmed, so they are scored as they are.

Run with the AntiDeepfake environment (Python 3.9 + fairseq), from xtts-project:
    ~/Projects/antideepfake/.venv/bin/python src/xtts_project/detect_deepfake.py clean
    ~/Projects/antideepfake/.venv/bin/python src/xtts_project/detect_deepfake.py phone voip
"""
import sys
import csv
import time
import wave
from pathlib import Path

import numpy as np
import torch
import torchaudio
from fairseq.models.wav2vec import Wav2Vec2Config, Wav2Vec2Model
from huggingface_hub import PyTorchModelHubMixin

ROOT = Path(__file__).resolve().parents[2]
REAL_DIR = ROOT / "data" / "real_test"
CLONE_DIR = ROOT / "data" / "cloned"
PROC_DIR = ROOT / "data" / "processed"
MODEL_ID = "nii-yamagishilab/wav2vec-large-anti-deepfake"
SR = 16000
TRIM_DB = 40.0      # frames more than 40 dB below the loudest frame count as silence
PAD_S = 0.10        # keep 100 ms of margin on each side after trimming
device = torch.device("cpu")


# ---- model definition: identical structure to the authors' inference code ----
class SSLModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        cfg = Wav2Vec2Config(
            quantize_targets=True, extractor_mode="layer_norm", layer_norm_first=True,
            final_dim=768, latent_temp=(2.0, 0.1, 0.999995), encoder_layerdrop=0.0,
            dropout_input=0.0, dropout_features=0.0, dropout=0.0, attention_dropout=0.0,
            conv_bias=True, encoder_layers=24, encoder_embed_dim=1024,
            encoder_ffn_embed_dim=4096, encoder_attention_heads=16, feature_grad_mult=1.0,
        )
        self.model = Wav2Vec2Model(cfg)

    def extract_feat(self, input_data):
        if input_data.ndim == 3:
            input_data = input_data[:, :, 0]
        with torch.no_grad():
            return self.model(input_data.to(device), mask=False, features_only=True)["x"]


class DeepfakeDetector(torch.nn.Module, PyTorchModelHubMixin):
    def __init__(self):
        super().__init__()
        self.ssl_orig_output_dim = 1024
        self.num_classes = 2
        self.m_ssl = SSLModel()
        self.adap_pool1d = torch.nn.AdaptiveAvgPool1d(output_size=1)
        self.proj_fc = torch.nn.Linear(in_features=self.ssl_orig_output_dim,
                                       out_features=self.num_classes)

    def forward(self, wav):
        emb = self.m_ssl.extract_feat(wav)          # [B, T, D]
        emb = emb.transpose(1, 2)                   # [B, D, T]
        pooled = self.adap_pool1d(emb).squeeze(-1)  # [B, D]
        return self.proj_fc(pooled)                 # [B, 2]: index 0 = fake, 1 = real


# ---- preprocessing ----
def load_mono_16k(path):
    wav, sr = torchaudio.load(str(path))
    wav = wav.mean(dim=0)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, new_freq=SR)
    return wav


def trim_silence(wav):
    hop = int(0.02 * SR)
    n = len(wav) // hop
    if n == 0:
        return wav
    rms = wav[: n * hop].reshape(n, hop).pow(2).mean(1).sqrt()
    db = 20 * torch.log10(rms + 1e-9)
    active = torch.nonzero(db > db.max() - TRIM_DB).flatten()
    pad = int(PAD_S * SR)
    start = max(int(active[0]) * hop - pad, 0)
    end = min((int(active[-1]) + 1) * hop + pad, len(wav))
    return wav[start:end]


def save_wav(path, wav):
    pcm = (wav.clamp(-1, 1).numpy() * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def describe(path, label):
    parts = path.stem.split("_")  # P01_prof_t03 | P01_prof_ref015_s02
    if label == "bonafide":
        return {"participant": parts[0], "style": parts[1], "ref_s": "", "item": parts[2]}
    return {"participant": parts[0], "style": parts[1], "ref_s": int(parts[2][3:]), "item": parts[3]}


def list_files(cond):
    if cond == "clean":
        return [(f, "bonafide") for f in sorted(REAL_DIR.glob("*.wav"))] + \
               [(f, "spoof") for f in sorted(CLONE_DIR.glob("*.wav"))]
    d = ROOT / "data" / "channel" / cond
    files = sorted(d.glob("*.wav"))
    if not files:
        raise SystemExit(f"No files in {d}. Run simulate_channel.py {cond} first.")
    return [(f, "spoof" if "_ref" in f.stem else "bonafide") for f in files]


def main():
    conds = sys.argv[1:] or ["clean"]
    model = None
    for cond in conds:
        model = score_condition(cond, model)


def score_condition(cond, model):
    OUT = ROOT / "results" / f"scores_{cond}.csv"
    files = list_files(cond)
    print(f"[{cond}] {len(files)} files: {sum(l == 'bonafide' for _, l in files)} real, "
          f"{sum(l == 'spoof' for _, l in files)} cloned")

    done = set()
    if OUT.exists():
        with open(OUT, newline="") as fh:
            done = {r["file"] for r in csv.DictReader(fh)}
    todo = [(f, l) for f, l in files if f.name not in done]
    print(f"[{cond}] {len(done)} already scored, {len(todo)} to go")
    if not todo:
        return model
    if model is not None:
        return run_scoring(cond, todo, model, OUT)

    print(f"Loading {MODEL_ID} (first time: downloads ~1.3 GB) ...")
    torch.set_num_threads(max(1, torch.get_num_threads()))
    model = DeepfakeDetector.from_pretrained(MODEL_ID).to(device).eval()
    # from_pretrained loads with strict=False, so a name mismatch would silently leave
    # random weights. Check that every weight in the model was found in the checkpoint.
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    ckpt = load_file(hf_hub_download(MODEL_ID, "model.safetensors"))
    missing = sorted(set(model.state_dict()) - set(ckpt))
    unexpected = sorted(set(ckpt) - set(model.state_dict()))
    print(f"Weights check: {len(ckpt)} in checkpoint, {len(missing)} missing, "
          f"{len(unexpected)} unexpected")
    if missing:
        raise RuntimeError(f"Model weights not loaded correctly, e.g. {missing[:5]}")

    return run_scoring(cond, todo, model, OUT)


def run_scoring(cond, todo, model, OUT):
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new = not OUT.exists()
    with open(OUT, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["file", "label", "participant", "style", "ref_s", "item",
                        "duration_s", "p_real", "logit_real_minus_fake"])
        t_start = time.time()
        for k, (f, label) in enumerate(todo, start=1):
            if cond == "clean":
                wav = trim_silence(load_mono_16k(f))
                save_wav(PROC_DIR / f.name, wav)
            else:
                wav = load_mono_16k(f)  # already processed + passed through the channel
            with torch.no_grad():
                x = torch.nn.functional.layer_norm(wav, wav.shape).unsqueeze(0)
                logits = model(x)[0]
                p_real = float(torch.softmax(logits, dim=0)[1])
            d = describe(f, label)
            w.writerow([f.name, label, d["participant"], d["style"], d["ref_s"], d["item"],
                        f"{len(wav) / SR:.2f}", f"{p_real:.6f}",
                        f"{float(logits[1] - logits[0]):.4f}"])
            fh.flush()
            if k % 10 == 0 or k == len(todo):
                el = time.time() - t_start
                print(f"[{cond}] {k}/{len(todo)} done, {el / k:.1f} s per file, "
                      f"~{el / k * (len(todo) - k) / 60:.0f} min left")
    print(f"[{cond}] scores saved to {OUT.relative_to(ROOT)}")
    return model


if __name__ == "__main__":
    main()
