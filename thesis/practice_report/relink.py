# -*- coding: utf-8 -*-
"""Replace the pdfpages copies of the thesis inside report.pdf by the original
thesis pages, keeping their links, named destinations and bookmarks.

usage: relink.py report.pdf thesis.pdf report.aux out.pdf
"""
import re
import sys

import pikepdf
from pikepdf import Name, NameTree, OutlineItem, String

sys.stdout.reconfigure(encoding="utf-8")
rep_path, th_path, aux_path, out_path = sys.argv[1:5]
PFX = "T:"

R = pikepdf.open(rep_path)
T = pikepdf.open(th_path)

# thesis starts on the page after the heading of section 4
aux = open(aux_path, encoding="utf-8").read()
sec4_page = int(re.search(r"\\newlabel\{sec4\}\{\{[^}]*\}\{(\d+)\}", aux).group(1))
start = sec4_page  # 0-based index of the page after sec4 heading
n = len(T.pages)
assert start + n <= len(R.pages), (start, n, len(R.pages))


def dest_name(d):
    return str(d) if isinstance(d, (String, str)) else None


def dest_array(val):
    return val["/D"] if isinstance(val, pikepdf.Dictionary) else val


# 1. prefix named destinations used by thesis links
for p in T.pages:
    for a in p.obj.get("/Annots", []):
        if a.get("/Subtype") != "/Link":
            continue
        if "/Dest" in a and dest_name(a["/Dest"]) is not None:
            a["/Dest"] = String(PFX + str(a["/Dest"]))
        act = a.get("/A")
        if act is not None and act.get("/S") == "/GoTo" and dest_name(act.get("/D")) is not None:
            act["/D"] = String(PFX + str(act["/D"]))

t_dests = dict(NameTree(T.Root.Names.Dests).items())

# 2. replace pages
for k in range(n):
    R.pages[start + k] = T.pages[k]

# 3. merge named destinations
r_nt = NameTree(R.Root.Names.Dests)
for name, val in t_dests.items():
    r_nt[PFX + name] = R.copy_foreign(val)

# drop report destinations that point at removed (replaced) pages
live = {p.obj.objgen for p in R.pages}
dead = [k for k, v in r_nt.items() if dest_array(v)[0].objgen not in live]
for k in dead:
    del r_nt[k]

# sanity: thesis destinations point to the copied thesis pages
r_index = {p.obj.objgen: i for i, p in enumerate(R.pages)}
t_index = {p.obj.objgen: i for i, p in enumerate(T.pages)}
bad = 0
for name, val in t_dests.items():
    ti = t_index.get(dest_array(val)[0].objgen)
    ri = r_index.get(dest_array(r_nt[PFX + name])[0].objgen)
    if ti is None or ri != start + ti:
        bad += 1
print(f"thesis pages {start + 1}..{start + n}, dests copied {len(t_dests)}, bad {bad}, "
      f"dropped report dests {len(dead)}")
assert bad == 0


# 4. bookmarks: thesis outline nested under section 4
def t_page_of(item):
    d = item.destination
    if d is None and item.action is not None:
        d = item.action.get("/D")
    if dest_name(d) is not None:
        d = t_dests[str(d)]
    return t_index[dest_array(d)[0].objgen]


def convert(item):
    new = OutlineItem(item.title, start + t_page_of(item))
    new.children.extend(convert(c) for c in item.children)
    return new


with T.open_outline() as t_ol:
    t_items = [convert(i) for i in t_ol.root]
with R.open_outline() as r_ol:
    sec4 = [i for i in r_ol.root if i.title.startswith("4 ")]
    assert len(sec4) == 1, [i.title for i in r_ol.root]
    sec4[0].children.extend(t_items)
R.Root.PageMode = Name.UseOutlines
R.save(out_path)
print("outline: thesis items", len(t_items))
