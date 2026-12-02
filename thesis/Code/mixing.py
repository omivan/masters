def polymix(x: torch.Tensor, y: torch.Tensor,
            p: float = POLYMIX_P, gain_db: float = POLYMIX_GAIN_DB):
    """Synthetic polyphony: add a second training clip to a random subset.

    Unlike Mixup (which interpolates log-mel values and labels), sources are
    summed in linear power - log(e^a + g*e^b) - as two instruments playing
    together would be, and the label is the union of both labels.
    x: [B, 1, F, T] log-mel, y: [B, C] multi-hot.
    """
    B = x.size(0)
    partner = torch.randperm(B, device=x.device)
    mixed   = torch.rand(B, device=x.device) < p
    gain    = (torch.rand(B, device=x.device) * 2 - 1) * gain_db * (np.log(10) / 10)  # dB -> ln
    x_mix = torch.logaddexp(x, x[partner] + gain.view(B, 1, 1, 1))
    y_mix = torch.maximum(y, y[partner])
    m = mixed.view(B, 1, 1, 1)
    return torch.where(m, x_mix, x), torch.where(mixed.view(B, 1), y_mix, y)
