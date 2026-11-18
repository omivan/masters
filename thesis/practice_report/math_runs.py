# -*- coding: utf-8 -*-
"""List OMML runs with Greek letters or multi-letter names and their style (to check
the conference rule: Greek and digits upright, Latin italic, functions upright)."""
import re
import sys
import zipfile
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")
d = zipfile.ZipFile(sys.argv[1]).read("word/document.xml").decode("utf-8")
c = Counter()
for r in re.findall(r"<m:r>(.*?)</m:r>", d, flags=re.S):
    t = "".join(re.findall(r"<m:t[^>]*>([^<]*)</m:t>", r))
    sty = re.search(r'<m:sty m:val="(\w+)"', r)
    if re.search("[Ͱ-Ͽ]", t) or re.search("[a-zA-Zа-яА-Яієї]{2,}", t):
        c[(t, sty.group(1) if sty else "-", "<m:nor/>" in r)] += 1
for k, v in sorted(c.items()):
    print(v, k)
print("func", d.count("<m:func>"), "fName", d.count("<m:fName>"))
