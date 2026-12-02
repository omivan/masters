"""Reorder the manual thebibliography in Chapters/w2_bibliography.tex by first \\cite
in the order the chapters are included by main.tex. Reports unused and missing keys."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORDER = ["a1_abstract", "a2_shortings", "a3_introduction", "c1_chapter_01", "c2_chapter_02",
         "c3_chapter_03", "c4_chapter_04", "w1_conclusions"]
sys.stdout.reconfigure(encoding="utf-8")

cited = []
for name in ORDER:
    text = (ROOT / "Chapters" / f"{name}.tex").read_text(encoding="utf-8")
    text = re.sub(r"(?<!\\)%.*", "", text)
    for group in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]*)\}", text):
        for key in (k.strip() for k in group.split(",")):
            if key and key not in cited:
                cited.append(key)

bib = ROOT / "Chapters" / "w2_bibliography.tex"
src = bib.read_text(encoding="utf-8")
head, rest = src.split(r"\begin{thebibliography}{99}", 1)
body, tail = rest.split(r"\end{thebibliography}", 1)
items = {}
for chunk in re.split(r"(?=\\bibitem\{)", body):
    m = re.match(r"\\bibitem\{([^}]*)\}", chunk.strip())
    if m:
        items[m.group(1)] = chunk.strip()

missing = [k for k in cited if k not in items]
unused = [k for k in items if k not in cited]
ordered = [items[k] for k in cited if k in items] + [items[k] for k in unused]
bib.write_text(head + "\\begin{thebibliography}{99}\n\n" + "\n\n".join(ordered) + "\n\n\\end{thebibliography}"
               + tail, encoding="utf-8")
print("cited:", len(cited), "items:", len(items), "missing:", missing, "unused (kept at end):", unused)
