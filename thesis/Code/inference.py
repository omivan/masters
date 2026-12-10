WIN_FRAMES = 130   # 3 s window, the same length as in training
HOP_FRAMES = 65    # 50 % overlap
THRESHOLD  = 0.35  # chosen on the synthetic multi-instrument validation set


def full_mel(wav_path: Path) -> np.ndarray:
    """Log-mel spectrogram of the whole recording: [128, T]."""
    data, sr = sf.read(wav_path, always_2d=True)
    waveform = torch.from_numpy(data.mean(axis=1)).float().unsqueeze(0)
    if sr != SAMPLE_RATE:
        waveform = T.Resample(sr, SAMPLE_RATE)(waveform)
    peak = waveform.abs().max()
    if peak > 0:
        waveform = waveform / peak
    return torch.log(_mel_transform(waveform) + 1e-9).squeeze(0).numpy()


@torch.no_grad()
def window_probs(model, mel: np.ndarray, device) -> np.ndarray:
    """Sigmoid outputs for every 3 s window: [n_windows, n_classes]."""
    n = mel.shape[1]
    if n < WIN_FRAMES:
        mel = np.pad(mel, ((0, 0), (0, WIN_FRAMES - n)),
                     mode="constant", constant_values=np.log(1e-9))
    starts = range(0, mel.shape[1] - WIN_FRAMES + 1, HOP_FRAMES)
    x = np.stack([mel[:, s:s + WIN_FRAMES] for s in starts])
    x = torch.from_numpy(x).float().unsqueeze(1).to(device)    # [W, 1, 128, 130]
    return torch.sigmoid(model(x)).cpu().numpy()


def recognise(models, wav_path: Path, device):
    """Instruments present in the recording.

    Window outputs of every model are summed (S2 aggregation), divided by the
    maximum so that the strongest instrument gets 1, and compared with the
    threshold. Returns the binary decision and the normalised scores.
    """
    mel = full_mel(wav_path)
    scores = sum(window_probs(m.eval(), mel, device).sum(axis=0) for m in models)
    mx = scores.max()
    if mx > 0:
        scores = scores / mx
    return (scores >= THRESHOLD).astype(int), scores


def load_models(device, n_seeds: int = 5):
    models = []
    for seed in range(n_seeds):
        ckpt = torch.load(CKPT_DIR / f"model_seed{seed}.pt", map_location="cpu")
        model = InstrumentCNN().to(device)
        model.load_state_dict(ckpt["state_dict"])
        models.append(model)
    return models
