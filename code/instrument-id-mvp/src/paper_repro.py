"""
Reproductions of Han et al. 2017 and Pons et al. 2017 on IRMAS, following each
paper's protocol as closely as the papers allow.

Han, Kim, Lee (2017), IEEE/ACM TASLP 25(1) — arXiv:1605.09507
  input   22.05 kHz mono, waveform / max, STFT 1024 / 512, 128 mel, natural log
  train   full IRMAS training set (6705), 15 % random clips for validation,
          each 3-s clip cut into three non-overlapping 1-s excerpts (43 frames)
  model   Table I: 4 × [Conv 3×3, Conv 3×3] 32/64/128/256 (zero padding 2, the
          shapes 47×132 → 15×44 in Table I), LReLU 0.33, MaxPool 3×3 / stride 3
          + Dropout 0.25 after blocks 1–3, global max pool, FC 1024 + Dropout 0.5,
          11 sigmoid outputs; Glorot-uniform weights, zero biases
  fit     Adam 1e-3, batch 128, stop when val loss has not decreased for more than
          two epochs (Keras-style: the last weights are kept)
  test    1-s window, 0.5-s hop, S2 = sum of window sigmoids / max, θ = 0.5
  loss    the paper names "categorical cross-entropy" with sigmoid outputs;
          binary cross-entropy is used here (the consistent reading).

Pons, Slizovskaia, Gong, Gómez, Serra (2017), EUSIPCO — arXiv:1703.06697
  input   12 kHz mono, STFT 512 / 256, 96 mel, log magnitude, zero mean / unit
          variance (training-set statistics), 96 × 128 patches
  train   full IRMAS training set; validation split not stated → Han's 15 %
  model   "multi-layer": 448 filters — 128×(5×1), 128×(80×1), 64×(5×3),
          64×(80×3), 32×(5×5), 32×(80×5) — BN, ELU, MP(12,16) → 8 × 8;
          2 × [Conv 3×3 128, BN, ELU, MP(2,2)]; FC 256, 11-way softmax;
          dropout 25 % (conv) / 50 % (dense); He initialisation
  fit     SGD with cross-entropy; the best model on validation is kept.
          Learning rate, momentum, batch size, epochs and weight decay are not
          stated: SGD lr 0.01, Nesterov momentum 0.9, weight decay 1e-4,
          batch 32, up to 100 epochs, patience 10 (assumptions)
  test    window / hop not stated → 128-frame window, 50 % hop; window softmax
          outputs averaged per recording, θ = 0.2

Usage:
    python src/paper_repro.py --model han  --seed 0
    python src/paper_repro.py --model pons --seed 0
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T
from sklearn.metrics import f1_score, precision_score, recall_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from dataset import CLASSES, _scan_testing_dir, _scan_training_dir  # noqa: E402
from evaluate_test_sliding import full_mel  # noqa: E402  (Han features: 22.05 kHz, 128 mel)
from features import compute_mel_spectrogram  # noqa: E402

ROOT = Path(__file__).parent.parent
TRAIN_ROOT = ROOT / "data" / "IRMAS" / "training_full" / "IRMAS-TrainingData"   # all 6705 clips
TEST_ROOT = ROOT / "data" / "IRMAS" / "testing"
CKPT_DIR = ROOT / "checkpoints"
SCORE_DIR = CKPT_DIR / "test_scores"
LOG_DIR = ROOT / "logs"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def random_split(n, val_ratio=0.15, seed=0):
    """Han et al.: 15 % of the training clips drawn at random (clip level)."""
    idx = np.random.default_rng(seed).permutation(n)
    k = int(round(n * val_ratio))
    return np.sort(idx[k:]), np.sort(idx[:k])


# ── Han et al. 2017 ────────────────────────────────────────────────────────────

class HanPaperCNN(nn.Module):
    def __init__(self, n_classes=len(CLASSES)):
        super().__init__()
        act = lambda: nn.LeakyReLU(0.33)

        def block(cin, cout, pool=True):
            layers = [nn.Conv2d(cin, cout, 3, padding=2), act(),
                      nn.Conv2d(cout, cout, 3, padding=2), act()]
            if pool:
                layers += [nn.MaxPool2d(3, stride=3), nn.Dropout(0.25)]
            return nn.Sequential(*layers)

        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 256, pool=False))
        self.head = nn.Sequential(nn.AdaptiveMaxPool2d(1), nn.Flatten(),
                                  nn.Linear(256, 1024), act(), nn.Dropout(0.5),
                                  nn.Linear(1024, n_classes))
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):                       # x: [B, 1, 128 mel, 43 frames]
        return self.head(self.features(x))


HAN_WIN = 43


def han_train_data(paths, labels, idx, device):
    """Three non-overlapping 1-s excerpts of every 3-s clip, as one GPU tensor."""
    mels = np.stack([compute_mel_spectrogram(paths[i]) for i in tqdm(idx, desc="mel 22k", leave=False)])
    x = np.concatenate([mels[:, :, k * HAN_WIN:(k + 1) * HAN_WIN] for k in range(3)])   # [3N, 128, 43]
    y = np.concatenate([np.stack([labels[i] for i in idx])] * 3)
    return torch.from_numpy(x).float().unsqueeze(1).to(device), torch.from_numpy(y).float().to(device)


def han_test_scores(model, test_paths, device):
    model.eval()
    out = np.zeros((len(test_paths), len(CLASSES)), dtype=np.float32)
    hop = HAN_WIN // 2
    with torch.no_grad():
        for i, wav in enumerate(tqdm(test_paths, desc="test (Han, 1 s / 0.5 s)", leave=False)):
            mel = full_mel(wav)
            starts = range(0, mel.shape[1] - HAN_WIN + 1, hop)
            x = torch.from_numpy(np.stack([mel[:, s:s + HAN_WIN] for s in starts])[:, None]).float().to(device)
            s = torch.sigmoid(model(x)).sum(0).cpu().numpy()
            out[i] = s / s.max()                                   # S2
    return out


def fit_han(x_tr, y_tr, x_va, y_va, device, max_epochs=200):
    model = HanPaperCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.BCEWithLogitsLoss()
    best_vl, bad, hist = float("inf"), 0, []
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr), device=device)
        tl = 0.0
        for b in range(0, len(perm), 128):
            j = perm[b:b + 128]
            loss = crit(model(x_tr[j]), y_tr[j])
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item() * len(j)
        vl, vacc = evaluate_val(model, x_va, y_va, crit, multilabel=True)
        hist.append(dict(epoch=ep, train_loss=tl / len(x_tr), val_loss=vl, val_acc=vacc))
        print(f"  ep {ep:3d}  train {tl / len(x_tr):.4f}  val {vl:.4f}  acc {vacc:.3f}", flush=True)
        if vl < best_vl:
            best_vl, bad = vl, 0
        else:
            bad += 1
            if bad > 2:                         # "did not decrease for more than two epochs"
                break
    return model, hist                          # last weights (no restore), as with Keras early stopping


# ── Pons et al. 2017 ───────────────────────────────────────────────────────────

PONS_SR, PONS_NFFT, PONS_HOP, PONS_MELS, PONS_WIN = 12000, 512, 256, 96, 128
_pons_mel = T.MelSpectrogram(sample_rate=PONS_SR, n_fft=PONS_NFFT, hop_length=PONS_HOP,
                             n_mels=PONS_MELS, power=1.0)          # magnitude
_resamplers = {}


def pons_mel(wav, cache=True):
    """Log-magnitude 96-band mel at 12 kHz (full length), cached as <wav>.pons.npy."""
    f = Path(wav).with_suffix(".pons.npy")
    if cache and f.exists():
        return np.load(f)
    data, sr = sf.read(wav, always_2d=True)
    w = torch.from_numpy(data.mean(axis=1)).float().unsqueeze(0)
    if sr != PONS_SR:
        if sr not in _resamplers:
            _resamplers[sr] = T.Resample(sr, PONS_SR)
        w = _resamplers[sr](w)
    m = torch.log(_pons_mel(w) + 1e-7).squeeze(0).numpy().astype(np.float32)
    if cache:
        np.save(f, m)
    return m


class PonsPaperCNN(nn.Module):
    SHAPES = [(128, 5, 1), (128, 80, 1), (64, 5, 3), (64, 80, 3), (32, 5, 5), (32, 80, 5)]   # (n, height, width)

    def __init__(self, n_classes=len(CLASSES)):
        super().__init__()
        self.front = nn.ModuleList(nn.Conv2d(1, n, (h, w), padding="same") for n, h, w in self.SHAPES)
        c = sum(n for n, _, _ in self.SHAPES)                     # 448
        self.block1 = nn.Sequential(nn.BatchNorm2d(c), nn.ELU(), nn.MaxPool2d((12, 16)), nn.Dropout(0.25))
        self.block2 = nn.Sequential(nn.Conv2d(c, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ELU(),
                                    nn.MaxPool2d(2), nn.Dropout(0.25))
        self.block3 = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ELU(),
                                    nn.MaxPool2d(2), nn.Dropout(0.25))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 2 * 2, 256), nn.ELU(), nn.Dropout(0.5),
                                  nn.Linear(256, n_classes))
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):                       # x: [B, 1, 96, 128]
        x = self.block1(torch.cat([conv(x) for conv in self.front], dim=1))
        return self.head(self.block3(self.block2(x)))


def pons_train_data(paths, labels, idx, device):
    mels = [pons_mel(paths[i]) for i in tqdm(idx, desc="mel 12k", leave=False)]
    T_min = min(m.shape[1] for m in mels)
    x = np.stack([m[:, :T_min] for m in mels])                     # [N, 96, ~141]
    y = np.array([int(np.argmax(labels[i])) for i in idx])
    return torch.from_numpy(x).float().unsqueeze(1).to(device), torch.from_numpy(y).long().to(device)


def pons_crop(x, random_crop):
    T_ = x.shape[-1]
    s = np.random.randint(0, T_ - PONS_WIN + 1) if random_crop else (T_ - PONS_WIN) // 2
    return x[..., s:s + PONS_WIN]


def fit_pons(x_tr, y_tr, x_va, y_va, device, max_epochs=100, patience=10):
    model = PonsPaperCNN().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, nesterov=True, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    best_vl, best_state, bad, hist = float("inf"), None, 0, []
    x_va_c = pons_crop(x_va, False)
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr), device=device)
        tl = 0.0
        for b in range(0, len(perm), 32):
            j = perm[b:b + 32]
            loss = crit(model(pons_crop(x_tr[j], True)), y_tr[j])
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item() * len(j)
        vl, vacc = evaluate_val(model, x_va_c, y_va, crit, multilabel=False)
        hist.append(dict(epoch=ep, train_loss=tl / len(x_tr), val_loss=vl, val_acc=vacc))
        print(f"  ep {ep:3d}  train {tl / len(x_tr):.4f}  val {vl:.4f}  acc {vacc:.3f}", flush=True)
        if vl < best_vl:
            best_vl, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)          # "the best model in the validation set is kept"
    return model, hist


def pons_test_scores(model, test_paths, mean, std, device, how="mean"):
    model.eval()
    out = np.zeros((len(test_paths), len(CLASSES)), dtype=np.float32)
    hop = PONS_WIN // 2
    with torch.no_grad():
        for i, wav in enumerate(tqdm(test_paths, desc="test (Pons, 128 frames / 50 %)", leave=False)):
            mel = (pons_mel(wav) - mean) / std
            if mel.shape[1] < PONS_WIN:
                mel = np.pad(mel, ((0, 0), (0, PONS_WIN - mel.shape[1])), constant_values=(np.log(1e-7) - mean) / std)
            starts = range(0, mel.shape[1] - PONS_WIN + 1, hop)
            x = torch.from_numpy(np.stack([mel[:, s:s + PONS_WIN] for s in starts])[:, None]).float().to(device)
            out[i] = F.softmax(model(x), dim=1).mean(0).cpu().numpy()   # averaged per recording
    return out


# ── Pons et al. 2017 exactly as in the authors' code ──────────────────────────
# github.com/Veleslavia/EUSIPCO2017: experiments/models/multilayer.py, training.py,
# evaluation.py, experiments/settings.py (Keras 1). The multi-layer model file has
# no feature function, so the single-layer front end (same 12 kHz / 512 / 256 / 96
# as the paper) is used. Remaining differences: librosa 0.11 instead of 2017's
# (pad_mode set back to 'reflect'; resampling soxr_hq instead of kaiser_best) and
# the unknown shape of the stored dataset mean (an element-wise mean patch here).

PC_SR, PC_NFFT, PC_HOP, PC_MELS, PC_SEG = 12000, 512, 256, 96, 128


def pons_code_feat(wav, cache=True):
    """librosa.load(sr=12000, mono) → melspectrogram → power_to_db(S**2, ref=1.0)."""
    f = Path(wav).with_suffix(".ponscode.npy")
    if cache and f.exists():
        return np.load(f)
    import librosa
    y, _ = librosa.load(str(wav), sr=PC_SR, mono=True)
    S = librosa.feature.melspectrogram(y=y, sr=PC_SR, hop_length=PC_HOP, n_fft=PC_NFFT,
                                       n_mels=PC_MELS, pad_mode="reflect")
    x = librosa.power_to_db(S ** 2, ref=1.0).astype(np.float32)      # `logam(melgram(...) ** 2, ref=1.0)`
    if cache:
        np.save(f, x)
    return x


def pons_code_segments(x):
    """Non-overlapping 128-frame segments (`range(0, T - SEGMENT_DUR + 1, SEGMENT_DUR)`)."""
    return [x[:, s:s + PC_SEG] for s in range(0, x.shape[1] - PC_SEG + 1, PC_SEG)]


class PonsCodeCNN(nn.Module):
    """multilayer.py: per-branch Conv → BN → ELU → MaxPool(24, 32), concat (448 × 4 × 4),
    Dropout .25, Conv3×3 128 → BN → ELU → MP2, Dropout .25, Conv3×3 128 → BN → ELU → MP2,
    Flatten, Dropout .5, Dense 256 → ELU, Dropout .5, Dense 11 softmax; he_normal, L2 1e-5."""

    def __init__(self, n_classes=len(CLASSES)):
        super().__init__()
        bn = lambda c: nn.BatchNorm2d(c, eps=1e-3, momentum=0.01)        # Keras defaults
        self.branches = nn.ModuleList(
            nn.Sequential(nn.Conv2d(1, f, (m, n), padding="same"), bn(f), nn.ELU(), nn.MaxPool2d((24, 32)))
            for m in (5, 80) for n, f in zip((1, 3, 5), (128, 64, 32)))
        self.body = nn.Sequential(
            nn.Dropout(0.25),
            nn.Conv2d(448, 128, 3, padding=1), bn(128), nn.ELU(), nn.MaxPool2d(2),
            nn.Dropout(0.25),
            nn.Conv2d(128, 128, 3, padding=1), bn(128), nn.ELU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.5),
            nn.Linear(128, 256), nn.ELU(), nn.Dropout(0.5),
            nn.Linear(256, n_classes))
        self.weighted = [m for m in self.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
        for m in self.weighted:
            nn.init.kaiming_normal_(m.weight)
            nn.init.zeros_(m.bias)

    def l2(self):
        return sum((m.weight ** 2).sum() for m in self.weighted)

    def forward(self, x):                       # x: [B, 1, 96, 128]
        return self.body(torch.cat([b(x) for b in self.branches], dim=1))


def pons_code_train_data(paths, labels, idx, device):
    """Only the first 128-frame segment of every training file (N_SEGMENTS_PER_TRAINING_FILE = 1)."""
    x = np.stack([pons_code_segments(pons_code_feat(paths[i]))[0] for i in tqdm(idx, desc="mel 12k (dB)", leave=False)])
    y = np.array([int(np.argmax(labels[i])) for i in idx])
    return torch.from_numpy(x).float().unsqueeze(1).to(device), torch.from_numpy(y).long().to(device)


def fit_pons_code(x_tr, y_tr, x_va, y_va, device, max_epochs=400, patience=20, l2=1e-5):
    model = PonsCodeCNN().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, nesterov=True)
    crit = nn.CrossEntropyLoss()
    best_vl, best_state, wait, hist = float("inf"), None, 0, []
    for ep in range(max_epochs):                # 0-based, as Keras' LearningRateScheduler
        lr = 1e-3 / (2 ** (ep // 5))            # SGD_LR_REDUCE = 5
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        perm = torch.randperm(len(x_tr), device=device)
        tl, nb = 0.0, len(perm) // 16           # batch 16, last incomplete batch dropped
        for b in range(nb):
            j = perm[b * 16:(b + 1) * 16]
            loss = crit(model(x_tr[j]), y_tr[j]) + l2 * model.l2()
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item()
        vce, vacc = evaluate_val(model, x_va, y_va, crit, multilabel=False)
        vl = vce + l2 * model.l2().item()       # Keras val_loss includes the regularisation terms
        hist.append(dict(epoch=ep + 1, lr=lr, train_loss=tl / nb, val_loss=vl, val_acc=vacc))
        print(f"  ep {ep + 1:3d}  lr {lr:.1e}  train {tl / nb:.4f}  val {vl:.4f}  acc {vacc:.3f}", flush=True)
        if vl < best_vl:                        # ModelCheckpoint(monitor='val_loss', save_best_only=True)
            best_vl, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            if wait >= patience:                # EarlyStopping(monitor='val_loss', patience=20), Keras 1 logic
                break
            wait += 1
    model.load_state_dict(best_state)
    return model, hist


def pons_code_test_scores(model, test_paths, mean, device):
    """Softmax per non-overlapping 128-frame segment; returns (S1 = mean, S2 = sum / max)."""
    model.eval()
    s1 = np.zeros((len(test_paths), len(CLASSES)), dtype=np.float32)
    s2 = np.zeros_like(s1)
    with torch.no_grad():
        for i, wav in enumerate(tqdm(test_paths, desc="test (Pons code, 128 frames, no overlap)", leave=False)):
            segs = np.stack(pons_code_segments(pons_code_feat(wav))) - mean
            p = F.softmax(model(torch.from_numpy(segs[:, None]).float().to(device)), dim=1).cpu().numpy()
            s1[i] = p.mean(0)
            s2[i] = p.sum(0) / p.sum(0).max()
    return s1, s2


# ── shared ─────────────────────────────────────────────────────────────────────

def evaluate_val(model, x, y, crit, multilabel):
    model.eval()
    tot, correct = 0.0, 0
    with torch.no_grad():
        for b in range(0, len(x), 256):
            out = model(x[b:b + 256])
            tot += crit(out, y[b:b + 256]).item() * len(out)
            pred = out.argmax(1)
            correct += (pred == (y[b:b + 256].argmax(1) if multilabel else y[b:b + 256])).sum().item()
    return tot / len(x), correct / len(x)


def report(name, scores, Y, thresholds):
    res = {}
    for t in thresholds:
        p = (scores >= t).astype(int)
        r = {avg: dict(P=precision_score(Y, p, average=avg, zero_division=0),
                       R=recall_score(Y, p, average=avg, zero_division=0),
                       F1=f1_score(Y, p, average=avg, zero_division=0)) for avg in ("micro", "macro")}
        r["per_class_f1"] = dict(zip(CLASSES, f1_score(Y, p, average=None, zero_division=0).round(3).tolist()))
        res[f"{t:.2f}"] = r
        print(f"  {name}  θ={t:.2f}  micro P {r['micro']['P']:.3f} R {r['micro']['R']:.3f} F1 {r['micro']['F1']:.3f}"
              f" | macro P {r['macro']['P']:.3f} R {r['macro']['R']:.3f} F1 {r['macro']['F1']:.3f}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["han", "pons", "pons_code"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    t0 = time.time()

    paths, labels = _scan_training_dir(TRAIN_ROOT)
    tr, va = random_split(len(paths), 0.15, seed=args.seed)
    print(f"{args.model}: train {len(tr)}  val {len(va)}  (all {len(paths)} IRMAS training clips, 15 % random val)")
    test_paths, test_labels = _scan_testing_dir(TEST_ROOT)
    Y = np.vstack(test_labels).astype(int)

    if args.model == "han":
        x_tr, y_tr = han_train_data(paths, labels, tr, device)
        x_va, y_va = han_train_data(paths, labels, va, device)
        model, hist = fit_han(x_tr, y_tr, x_va, y_va, device)
        n_params = sum(p.numel() for p in model.parameters())
        scores = han_test_scores(model, test_paths, device)
        main_thr, extra = 0.5, (0.3, 0.4, 0.5, 0.55)
        stem = f"HanPaper_6705_seed{args.seed}"
    elif args.model == "pons_code":
        x_tr, y_tr = pons_code_train_data(paths, labels, tr, device)
        mean = x_tr.mean(0, keepdim=True)                            # dataset mean patch [1, 1, 96, 128]
        x_tr = x_tr - mean
        x_va, y_va = pons_code_train_data(paths, labels, va, device)
        x_va = x_va - mean
        model, hist = fit_pons_code(x_tr, y_tr, x_va, y_va, device)
        n_params = sum(p.numel() for p in model.parameters())
        s1, s2 = pons_code_test_scores(model, test_paths, mean[0, 0].cpu().numpy(), device)
        stem = f"PonsCode_6705_seed{args.seed}"
        print(f"\n{stem}: {n_params:,} trainable params, {len(hist)} epochs, {(time.time() - t0) / 60:.1f} min")
        print(f"Test ({len(Y)} recordings). Paper: segment outputs averaged, θ = 0.2 (S1); "
              f"code grid S1 0.10–0.24:")
        res = {"S1": report(stem + " S1", s1, Y, (0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24))}
        print("Code default strategy S2 (sum / max), grid 0.25–0.60:")
        res["S2"] = report(stem + " S2", s2, Y, (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60))
        SCORE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(SCORE_DIR / f"{stem}.npy", s1)
        np.save(SCORE_DIR / f"{stem}_S2.npy", s2)
        torch.save({"model": args.model, "seed": args.seed, "mean": mean.cpu(),
                    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, CKPT_DIR / f"{stem}.pt")
        (LOG_DIR / f"paper_repro_{stem}.json").write_text(
            json.dumps(dict(stem=stem, params=n_params, epochs=len(hist), history=hist, test=res), indent=1))
        return
    else:
        x_tr, y_tr = pons_train_data(paths, labels, tr, device)
        mean, std = x_tr.mean().item(), x_tr.std().item()           # training-set statistics
        x_tr = (x_tr - mean) / std
        x_va, y_va = pons_train_data(paths, labels, va, device)
        x_va = (x_va - mean) / std
        model, hist = fit_pons(x_tr, y_tr, x_va, y_va, device)
        n_params = sum(p.numel() for p in model.parameters())
        scores = pons_test_scores(model, test_paths, mean, std, device)
        main_thr, extra = 0.2, (0.1, 0.15, 0.2, 0.25, 0.3)
        stem = f"PonsPaper_6705_seed{args.seed}"

    print(f"\n{stem}: {n_params:,} params, {len(hist)} epochs, {(time.time() - t0) / 60:.1f} min")
    print(f"Test ({len(Y)} recordings), paper protocol θ = {main_thr}:")
    res = report(stem, scores, Y, extra)
    if args.model == "pons":   # our protocol for comparison: S2 (normalise by max), θ = 0.5
        s2 = scores / scores.max(1, keepdims=True)
        print("Our protocol (S2, θ = 0.5) for comparison:")
        res["S2"] = report(stem + " S2", s2, Y, (0.5,))

    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(SCORE_DIR / f"{stem}.npy", scores)
    torch.save({"model": args.model, "seed": args.seed, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}},
               CKPT_DIR / f"{stem}.pt")
    (LOG_DIR / f"paper_repro_{stem}.json").write_text(
        json.dumps(dict(stem=stem, params=n_params, epochs=len(hist), history=hist, test=res), indent=1))


if __name__ == "__main__":
    main()
