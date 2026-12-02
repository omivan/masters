"""
Веб-застосунок для розпізнавання музичних інструментів у звукових записах.

Користувач завантажує запис (WAV, FLAC, MP3, OGG), застосунок обробляє його
ковзним вікном 3 с з кроком 1,5 с ансамблем із п'яти навчених моделей і
показує перелік розпізнаних інструментів, нормовані оцінки для 11 класів
та ймовірності інструментів у часі.

Запуск:
    venv/Scripts/python app/app.py            # http://127.0.0.1:7860
"""

import sys
import time
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dataset import CLASSES  # noqa: E402
from evaluate_test_sliding import MODEL_MAP  # noqa: E402
from features import HOP_LENGTH, SAMPLE_RATE, _mel_transform  # noqa: E402

CKPT = [ROOT / "checkpoints" / f"Abl_AvgPool_6705_all_seed{s}.pt" for s in range(5)]
EXAMPLES = ROOT / "app" / "examples"
WIN, HOP = 130, 65                      # 3 с і 1,5 с у кадрах мел-спектрограми
DEFAULT_THR = 0.35                      # поріг, обраний на валідаційній вибірці
MAX_SECONDS = 600                       # обмеження тривалості запису
UA = {"cel": "Віолончель", "cla": "Кларнет", "flu": "Флейта", "gac": "Акустична гітара",
      "gel": "Електрогітара", "org": "Орган", "pia": "Фортепіано", "sax": "Саксофон",
      "tru": "Труба", "vio": "Скрипка", "voi": "Голос"}
NAMES = [UA[c] for c in CLASSES]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_models():
    models = []
    for path in CKPT:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = MODEL_MAP[ck["model_cls"]]().to(DEVICE).eval()
        m.load_state_dict(ck["state_dict"])
        models.append(m)
    return models


MODELS = load_models()


def load_audio(path: str) -> torch.Tensor:
    """Моно-сигнал 22 050 Гц, нормований за піковою амплітудою."""
    try:
        data, sr = sf.read(path, always_2d=True)
        x = torch.from_numpy(data.mean(axis=1)).float()
    except Exception:                                   # MP3 та інші формати
        import librosa
        y, sr = librosa.load(path, sr=None, mono=True)
        x = torch.from_numpy(y).float()
    if x.numel() == 0:
        raise gr.Error("Файл не містить звуку.")
    if x.numel() / sr > MAX_SECONDS:
        raise gr.Error(f"Запис довший за {MAX_SECONDS // 60} хв.")
    if sr != SAMPLE_RATE:
        x = AF.resample(x, sr, SAMPLE_RATE)
    peak = x.abs().max()
    return x / peak if peak > 0 else x


@torch.no_grad()
def window_probs(x: torch.Tensor):
    mel = torch.log(_mel_transform(x.unsqueeze(0))[0] + 1e-9)      # [128, T]
    if mel.shape[1] < WIN:                                           # короткий запис
        mel = torch.nn.functional.pad(mel, (0, WIN - mel.shape[1]), value=float(np.log(1e-9)))
    starts = list(range(0, mel.shape[1] - WIN + 1, HOP))
    xb = torch.stack([mel[:, s:s + WIN] for s in starts]).unsqueeze(1).to(DEVICE)
    probs = torch.stack([torch.sigmoid(m(xb)) for m in MODELS]).mean(0).cpu().numpy()   # [W, 11]
    centres = (np.array(starts) + WIN / 2) * HOP_LENGTH / SAMPLE_RATE
    return probs, centres


FG = "#e5e7eb"                                           # світлий текст для темної теми


def timeline_figure(probs, centres, present):
    order = np.argsort(-probs.sum(0))
    with plt.rc_context({"text.color": FG, "axes.labelcolor": FG, "axes.edgecolor": FG,
                         "xtick.color": FG, "ytick.color": FG}):
        return _timeline(probs, centres, present, order)


def _timeline(probs, centres, present, order):
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=220)
    fig.patch.set_alpha(0)
    step = HOP * HOP_LENGTH / SAMPLE_RATE
    im = ax.imshow(probs[:, order].T, aspect="auto", cmap="magma", vmin=0, vmax=1,
                   extent=[centres[0] - step / 2, centres[-1] + step / 2, len(order) - 0.5, -0.5])
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([NAMES[i] for i in order])
    for lab, i in zip(ax.get_yticklabels(), order):
        lab.set_fontweight("bold" if present[i] else "normal")
    comma = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax.xaxis.set_major_formatter(comma)
    ax.set_xlabel("Час, с (центр вікна 3 с)")
    ax.set_title("Ймовірність присутності інструментів у кожному вікні")
    cb = fig.colorbar(im, ax=ax, pad=0.01, label="ймовірність")
    cb.ax.yaxis.set_major_formatter(comma)
    fig.tight_layout()
    return fig


def recognise(path, threshold):
    if path is None:
        raise gr.Error("Спочатку завантажте звуковий файл.")
    t0 = time.perf_counter()
    x = load_audio(path)
    probs, centres = window_probs(x)
    s = probs.sum(0)
    score = s / s.max()                                  # нормування на максимум
    present = score >= threshold
    elapsed = time.perf_counter() - t0
    found = [NAMES[i] for i in np.argsort(-score) if present[i]]
    c = lambda v, d: f"{v:.{d}f}".replace(".", ",")        # десяткова кома
    md = ("### Розпізнані інструменти\n\n" + "\n".join(f"- **{n}**" for n in found) +
          f"\n\nТривалість запису: {c(len(x) / SAMPLE_RATE, 1)} с · вікон: {len(centres)} · "
          f"поріг: {c(threshold, 2)} · час обробки: {c(elapsed, 2)} с")
    scores = {NAMES[i]: float(score[i]) for i in range(len(NAMES))}
    return md, scores, timeline_figure(probs, centres, present)


with gr.Blocks(title="Розпізнавання музичних інструментів") as demo:
    gr.Markdown(
        "# Розпізнавання музичних інструментів у звукових записах\n"
        "Завантажте запис (WAV, FLAC, MP3, OGG) і натисніть «Розпізнати». "
        "Модель визначає присутність 11 інструментів: віолончелі, кларнета, флейти, акустичної "
        "та електрогітари, органа, фортепіано, саксофона, труби, скрипки та голосу.")
    with gr.Row():
        with gr.Column(scale=1):
            audio = gr.Audio(label="Звуковий запис", type="filepath", sources=["upload"])
            thr = gr.Slider(0.10, 0.90, value=DEFAULT_THR, step=0.05, label="Поріг рішення",
                            info="Інструмент вважається присутнім, якщо його оцінка не менша "
                                 "за поріг (0,35 обрано на валідаційній вибірці)")
            btn = gr.Button("Розпізнати", variant="primary")
            gr.Examples([[str(EXAMPLES / f)] for f in
                         ("piano_sax.wav", "electric_guitar_organ.wav", "electric_guitar_voice.wav")],
                        inputs=[audio], label="Приклади записів з тестової вибірки IRMAS")
        with gr.Column(scale=1):
            result = gr.Markdown("### Розпізнані інструменти\n\nРезультат з'явиться тут.")
            scores = gr.Label(label="Нормовані оцінки інструментів", num_top_classes=11)
    timeline = gr.Plot(label="Інструменти в часі")
    btn.click(recognise, inputs=[audio, thr], outputs=[result, scores, timeline])

FORCE_DARK = """
() => {
    const url = new URL(window.location);
    if (url.searchParams.get('__theme') !== 'dark') {
        url.searchParams.set('__theme', 'dark');
        window.location.href = url.href;
    }
}
"""

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, js=FORCE_DARK)
