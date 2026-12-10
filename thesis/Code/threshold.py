THRESHOLDS   = np.round(np.arange(0.10, 0.91, 0.05), 2)
SOURCE_PROBS = {1: 1 / 3, 2: 1 / 3, 3: 1 / 3}   # solo, duo and trio in equal shares
GAIN_DB      = 6.0


def build_poly_val(val_paths, val_labels, seed: int = 123):
    """Synthetic multi-instrument validation set.

    Each validation clip is mixed with 0-2 clips from other recordings
    (sum in linear power, relative level uniform in +-6 dB); the label is
    the union of the labels. The test set is never used.
    """
    mels = np.stack([compute_mel_spectrogram(p) for p in val_paths])   # [N, 128, 130]
    labs = np.stack(val_labels).astype(int)
    recs = np.array([recording_id(p) for p in val_paths])

    rng = np.random.default_rng(seed)
    ks  = rng.choice(list(SOURCE_PROBS), size=len(val_paths), p=list(SOURCE_PROBS.values()))
    X, Y = mels.copy(), labs.copy()
    for i, k in enumerate(ks):
        used = {recs[i]}
        for _ in range(k - 1):
            j = rng.integers(len(val_paths))
            while recs[j] in used:                       # sources from different recordings
                j = rng.integers(len(val_paths))
            used.add(recs[j])
            gain = rng.uniform(-GAIN_DB, GAIN_DB) * np.log(10) / 10
            X[i] = np.logaddexp(X[i], mels[j] + gain)
            Y[i] = np.maximum(Y[i], labs[j])
    return X, Y


@torch.no_grad()
def s2_scores(model, X: np.ndarray, device) -> np.ndarray:
    """Same S2 rule as on the test set: sum of window sigmoids / maximum."""
    starts = range(0, X.shape[2] - WIN_FRAMES + 1, WIN_FRAMES // 2)
    out = np.zeros((len(X), NUM_CLASSES), dtype=np.float32)
    for b in range(0, len(X), 256):
        xb = torch.from_numpy(X[b:b + 256]).float().unsqueeze(1).to(device)
        s = sum(torch.sigmoid(model(xb[..., t:t + WIN_FRAMES])) for t in starts).cpu().numpy()
        out[b:b + 256] = s / s.max(axis=1, keepdims=True)
    return out


def select_threshold(models, val_paths, val_labels, device) -> float:
    """Threshold that maximises the mean macro F1 over the runs."""
    X, Y = build_poly_val(val_paths, val_labels)
    f1 = np.array([[f1_score(Y, (s >= t).astype(int), average="macro", zero_division=0)
                    for t in THRESHOLDS]
                   for s in (s2_scores(m.eval(), X, device) for m in models)])  # [runs, thr]
    return float(THRESHOLDS[f1.mean(axis=0).argmax()])
