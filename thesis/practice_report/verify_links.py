# -*- coding: utf-8 -*-
"""Resolve every internal link of a PDF; print the number of good and broken ones."""
import sys

import pikepdf
from pikepdf import NameTree

sys.stdout.reconfigure(encoding="utf-8")
pdf = pikepdf.open(sys.argv[1])
idx = {p.obj.objgen: i for i, p in enumerate(pdf.pages)}
nt = NameTree(pdf.Root.Names.Dests)
ok = broken = uri = 0
for i, p in enumerate(pdf.pages):
    for a in p.obj.get("/Annots", []):
        act = a.get("/A")
        if act is None:
            continue
        if act.get("/S") == "/URI":
            uri += 1
            continue
        if act.get("/S") != "/GoTo":
            continue
        val = nt.get(str(act["/D"]))
        arr = None if val is None else (val["/D"] if isinstance(val, pikepdf.Dictionary) else val)
        if arr is None or arr[0].objgen not in idx:
            broken += 1
            print("BROKEN on page", i + 1, str(act["/D"]))
        else:
            ok += 1
print(f"internal links ok {ok}, broken {broken}, urls {uri}")
