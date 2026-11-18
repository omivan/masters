# -*- coding: utf-8 -*-
"""Dump structure of a .docx: page setup, footers, paragraphs with
style/alignment/indent/spacing/size/bold/italic, math, tables."""
import re
import sys
import zipfile

sys.stdout.reconfigure(encoding="utf-8")
z = zipfile.ZipFile(sys.argv[1])
names = z.namelist()
doc = z.read("word/document.xml").decode("utf-8")
for s in re.findall(r"<w:sectPr.*?</w:sectPr>", doc, flags=re.S):
    print("SECT:", " ".join(re.findall(r"<w:(?:pgSz|pgMar|footerReference|headerReference|pgNumType)[^>]*/>", s)))
for n in names:
    if re.match(r"word/(footer|header)\d*\.xml", n):
        x = z.read(n).decode("utf-8")
        print(n, "PAGE field" if "PAGE" in x else "", "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", x))[:80])
st = z.read("word/styles.xml").decode("utf-8")
dflt = re.search(r"<w:docDefaults>.*?</w:docDefaults>", st, flags=re.S)
print("DEFAULTS:", re.sub(r"\s+", " ", dflt.group(0))[:500] if dflt else "")
body = doc.split("<w:body>")[1]
blocks = re.findall(r"<w:tbl>.*?</w:tbl>|<w:p[ >].*?</w:p>", body, flags=re.S)
for i, b in enumerate(blocks):
    if b.startswith("<w:tbl>"):
        sizes = sorted(set(re.findall(r'<w:sz w:val="(\d+)"', b)))
        print(f"{i:3d} TABLE sz={sizes}")
        continue
    ppr = re.search(r"<w:pPr>.*?</w:pPr>", b, flags=re.S)
    ppr = ppr.group(0) if ppr else ""
    style = re.search(r'<w:pStyle w:val="([^"]+)"', ppr)
    jc = re.search(r'<w:jc w:val="([^"]+)"', ppr)
    ind = re.search(r"<w:ind [^>]*/>", ppr)
    sp = re.search(r"<w:spacing [^>]*/>", ppr)
    runs = re.findall(r"<w:r[ >].*?</w:r>", re.sub(r"<m:oMath.*?</m:oMath>", "", b, flags=re.S), flags=re.S)
    fmt = set()
    for r in runs:
        if not re.search(r"<w:t[ >]", r):
            continue
        sz = re.search(r'<w:sz w:val="(\d+)"', r)
        f = (sz.group(1) if sz else "-") + ("B" if re.search(r"<w:b/>|<w:b w:val=\"(1|true)\"/>", r) else "") \
            + ("I" if re.search(r"<w:i/>|<w:i w:val=\"(1|true)\"/>", r) else "")
        fmt.add(f)
    math = len(re.findall(r"<m:oMath[ >]", b))
    t = "".join(re.findall(r"<w:t(?: [^>]*)?>([^<]*)</w:t>", b))
    print(f"{i:3d} [{style.group(1) if style else '-'}|{jc.group(1) if jc else '-'}|"
          f"{ind.group(0)[7:-2] if ind else ''}|{sp.group(0)[11:-2] if sp else ''}|{','.join(sorted(fmt))}"
          f"{'|M' + str(math) if math else ''}] {t[:70]}")
