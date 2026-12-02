"""Copy the key code fragments of the model into thesis/Code/ for Appendix A.

Line ranges refer to code/instrument-id-mvp/src. Code that is not used by the final model
(CQT parameters, the genre-restricted mixing option) is left out. Non-ASCII characters in comments
are replaced with ASCII equivalents because the listings package does not typeset them reliably.
"""
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "code" / "instrument-id-mvp" / "src"
OUT = Path(__file__).resolve().parents[1] / "Code"
ASCII = {"×": "x", "—": "-", "–": "-", "→": "->", "½": "1/2", "·": "*", "Δ": "d", "²": "2", "≈": "~"}
PARTS = {
    "features.py": [("features.py", 19, 23), ("features.py", 35, 85)],      # CQT block (25-33) skipped
    "first_layer.py": [("model.py", 419, 441), ("model.py", 451, 505)],
    "mixing.py": [("combo_exp.py", 130, 155)],
}


def lines(src, a, b):
    return (SRC / src).read_text(encoding="utf-8").splitlines()[a - 1:b]


def simplify_mixing(L):
    """Drop the genre-restricted partner option (not used in the final model)."""
    t = "\n".join(L)
    reps = [
        ("def polymix(x: torch.Tensor, y: torch.Tensor, genre: torch.Tensor | None = None,\n"
         "            p: float = POLYMIX_P, gain_db: float = POLYMIX_GAIN_DB):",
         "def polymix(x: torch.Tensor, y: torch.Tensor,\n"
         "            p: float = POLYMIX_P, gain_db: float = POLYMIX_GAIN_DB):"),
        ("    genre: [B] genre ids — if given, partners come from the same genre only, so\n"
         "    mixtures resemble real ensembles (vio+cel in classical, voi+gel in pop-rock).\n", ""),
        ("    if genre is None:\n"
         "        partner = torch.randperm(B, device=x.device)\n"
         "    else:\n"
         "        partner = torch.arange(B, device=x.device)\n"
         "        for g in genre.unique():\n"
         "            idx = (genre == g).nonzero().squeeze(1)\n"
         "            partner[idx] = idx[torch.randperm(len(idx), device=x.device)]\n",
         "    partner = torch.randperm(B, device=x.device)\n"),
    ]
    for a, b in reps:
        assert a in t, a[:60]
        t = t.replace(a, b)
    return t.split("\n")


OUT.mkdir(exist_ok=True)
for name, ranges in PARTS.items():
    chunks = []
    for src, a, b in ranges:
        L = lines(src, a, b)
        if name == "mixing.py":
            L = simplify_mixing(L)
        chunks.append("\n".join(L).rstrip())
    text = ("\n\n" if name == "features.py" else "\n\n\n").join(chunks)
    for k, v in ASCII.items():
        text = text.replace(k, v)
    assert all(ord(c) < 128 for c in text), (name, [c for c in text if ord(c) >= 128])
    (OUT / name).write_text(text + "\n", encoding="utf-8")
    print(name, len(text.splitlines()), "lines")
