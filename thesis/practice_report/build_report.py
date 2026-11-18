# -*- coding: utf-8 -*-
"""Build «Звіт з практики Омельченко.pdf».

usage: build_report.py <build_dir> [--pmk "ПМК ....docx"]

Steps: docx -> pdf (Word), thesis with page numbers continuing the report,
report.tex (xelatex), restore thesis links (relink.py), copy to other/.
Needs python with pikepdf; xelatex, pdfinfo and MS Word on the machine.
"""
import os
import re
import shutil
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
THESIS = os.path.dirname(HERE)
OTHER = os.path.join(os.path.dirname(THESIS), "other")
build = os.path.abspath(sys.argv[1])
pmk_name = sys.argv[sys.argv.index("--pmk") + 1] if "--pmk" in sys.argv else "Omelchenko.docx"
os.makedirs(os.path.join(build, "thes"), exist_ok=True)


def run(cmd, cwd=None, env=None):
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"failed: {cmd[0]}")
    return r.stdout


def pages(pdf):
    return int(re.search(r"Pages:\s+(\d+)", run(["pdfinfo", pdf])).group(1))


# 1. documents -> pdf
for src, dst in [("ФПЗ_Омельченко.docx", "fpz.pdf"), ("Матриця.docx", "matrix.pdf"), (pmk_name, "pmk.pdf")]:
    copy = os.path.join(build, dst.replace(".pdf", ".docx"))
    shutil.copyfile(os.path.join(OTHER, src), copy)
    run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         os.path.join(HERE, "docx2pdf.ps1"), copy, os.path.join(build, dst)])
shutil.copyfile(os.path.join(OTHER, "Заява_Омельченко.pdf"), os.path.join(build, "zayava.pdf"))
n_matrix = pages(os.path.join(build, "matrix.pdf"))
print("pdf ok; matrix pages", n_matrix, "pmk pages", pages(os.path.join(build, "pmk.pdf")))

# 2. thesis with continued numbering: title, annotation, toc, s1, s2, s3 heading, matrix, s4 heading
offset = 6 + n_matrix + 1


def thesis_pass(n_pages, passes):
    with open(os.path.join(build, "thesis_rep.tex"), "w", encoding="utf-8") as f:
        f.write("\\def\\repoffset{%d}\\def\\thesispages{%d}\n" % (offset, n_pages))
        f.write("\\AddToHook{begindocument/end}{%\n"
                "  \\renewcommand\\thepage{\\number\\numexpr\\value{page}+\\repoffset\\relax}%\n"
                "  \\let\\origpageref\\pageref\n"
                "  \\renewcommand\\pageref[1]{\\ifnum\\strcmp{#1}{LastPage}=0 \\thesispages\\else\\origpageref{#1}\\fi}}\n"
                "\\input{main}\n")
    for _ in range(passes):
        run(["xelatex", "-interaction=nonstopmode", "-halt-on-error",
             "-output-directory=" + os.path.join(build, "thes"), os.path.join(build, "thesis_rep.tex")], cwd=THESIS)


# the first pass has no table of contents yet, so count pages after two passes
thesis_pass(99, 2)
n_thesis = pages(os.path.join(build, "thes", "thesis_rep.pdf"))
thesis_pass(n_thesis, 2)
assert pages(os.path.join(build, "thes", "thesis_rep.pdf")) == n_thesis
print("thesis ok:", n_thesis, "pages, numbered from", offset + 1)

# 3. report
shutil.copyfile(os.path.join(HERE, "report.tex"), os.path.join(build, "report.tex"))
env = dict(os.environ, TEXINPUTS=".;" + THESIS.replace("\\", "/") + "//;")
for _ in range(2):
    run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"], cwd=build, env=env)

# 4. restore thesis links and check them
out = os.path.join(build, "report_linked.pdf")
print(run([sys.executable, os.path.join(HERE, "relink.py"), os.path.join(build, "report.pdf"),
           os.path.join(build, "thes", "thesis_rep.pdf"), os.path.join(build, "report.aux"), out]).strip())
print(run([sys.executable, os.path.join(HERE, "verify_links.py"), out]).strip())
final = os.path.join(OTHER, "Звіт з практики Омельченко.pdf")
shutil.copyfile(out, final)
print("done:", final, pages(final), "pages")
