class PonsConv(nn.Module):
    """
    Musically motivated first layer (Pons et al. 2017, "Timbre analysis of
    music audio signals with convolutional neural networks").

    Three filter shapes run in parallel and are concatenated:
      3x3      - local patterns (as in the rest of the network)
      31x1     - vertical: ~1-2 octaves at one instant -> spectral envelope / timbre
      1x31     - horizontal: one band over ~0.7 s -> attack, decay, vibrato
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        n_sq = out_ch // 2
        n_v  = out_ch // 4
        n_h  = out_ch - n_sq - n_v
        self.square     = nn.Conv2d(in_ch, n_sq, kernel_size=3,       padding=1)
        self.vertical   = nn.Conv2d(in_ch, n_v,  kernel_size=(31, 1), padding=(15, 0))
        self.horizontal = nn.Conv2d(in_ch, n_h,  kernel_size=(1, 31), padding=(0, 15))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.square(x), self.vertical(x), self.horizontal(x)], dim=1)


def _interp_matrix(src_pos: torch.Tensor, n_src: int) -> torch.Tensor:
    """[len(src_pos), n_src] linear-interpolation weights reading fractional
    positions src_pos (in source-bin units, clamped to range) from a source axis."""
    pos = src_pos.clamp(0, n_src - 1)
    lo  = pos.floor().long().clamp(max=n_src - 2)
    w   = (pos - lo).to(torch.float64)
    m   = torch.zeros(len(pos), n_src, dtype=torch.float64)
    idx = torch.arange(len(pos))
    m[idx, lo]     += 1.0 - w
    m[idx, lo + 1] += w
    return m.float()


class LogFreqPonsConv(PonsConv):
    """
    PonsConv whose vertical (timbre) branch runs on a log-frequency axis.

    On the mel axis an octave spans ~3 bins at 55-110 Hz but ~28 bins at
    3.5-7 kHz, so a fixed 31x1 filter covers ~5 octaves in the bass and ~1 in
    the treble: the same instrument's overtone pattern looks different
    depending on the note played. Here the input is resampled to
    BINS_PER_OCT bins per octave, the vertical filter (OCTAVES tall) is applied
    there - the same musical interval at every pitch, so a learned timbre
    pattern is transposition-invariant - and the result is resampled back
    onto the mel grid to join the square and horizontal branches.
    """

    BINS_PER_OCT = 24
    OCTAVES      = 2
    F_MIN        = 32.70   # C1

    def __init__(self, in_ch: int, out_ch: int,
                 n_mels: int = N_MELS, sample_rate: int = SAMPLE_RATE):
        super().__init__(in_ch, out_ch)
        hz_to_mel = lambda f: 2595.0 * torch.log10(1.0 + f / 700.0)
        mel_step  = hz_to_mel(torch.tensor(sample_rate / 2.0, dtype=torch.float64)) / (n_mels + 1)
        mel_hz    = 700.0 * (10.0 ** (mel_step * torch.arange(1, n_mels + 1, dtype=torch.float64)
                                      / 2595.0) - 1.0)                     # mel bin centres

        n_log  = int(self.BINS_PER_OCT * torch.log2(mel_hz[-1] / self.F_MIN)) + 1
        log_hz = self.F_MIN * 2.0 ** (torch.arange(n_log, dtype=torch.float64) / self.BINS_PER_OCT)

        to_log = _interp_matrix(hz_to_mel(log_hz) / mel_step - 1.0, n_mels)          # [L, F]
        to_mel = _interp_matrix(self.BINS_PER_OCT * torch.log2(mel_hz / self.F_MIN), n_log)  # [F, L]
        self.register_buffer("to_log", to_log, persistent=False)
        self.register_buffer("to_mel", to_mel, persistent=False)

        k = self.BINS_PER_OCT * self.OCTAVES + 1
        self.vertical = nn.Conv2d(in_ch, self.vertical.out_channels,
                                  kernel_size=(k, 1), padding=(k // 2, 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_log = torch.einsum("lf,bcft->bclt", self.to_log, x)
        v     = torch.einsum("fl,bclt->bcft", self.to_mel, self.vertical(x_log))
        return torch.cat([self.square(x), v, self.horizontal(x)], dim=1)
