# -*- coding: utf-8 -*-
"""Small helpers for in-place text edits of a .docx that contains OMML formulas.

Text is matched inside 'segments': runs of consecutive w:t between formulas, so a
replacement never moves text across a formula.
"""
from docx.oxml.ns import qn

W_T, W_R, M_MATH, M_PARA = qn("w:t"), qn("w:r"), qn("m:oMath"), qn("m:oMathPara")


def segments(p_el):
    """Lists of w:t elements of a paragraph, split at formulas."""
    segs, cur = [], []

    def walk(el):
        nonlocal cur
        for ch in el:
            if ch.tag in (M_MATH, M_PARA):
                if cur:
                    segs.append(cur)
                cur = []
            elif ch.tag == W_R:
                cur.extend(t for t in ch if t.tag == W_T)
            elif ch.tag in (qn("w:hyperlink"), qn("w:ins"), qn("w:smartTag")):
                walk(ch)

    walk(p_el)
    if cur:
        segs.append(cur)
    return segs


def replace(p_el, old, new):
    """Replace one occurrence of old inside a paragraph; returns True on success."""
    for seg in segments(p_el):
        texts = [t.text or "" for t in seg]
        full = "".join(texts)
        i = full.find(old)
        if i < 0:
            continue
        j = i + len(old)
        pos = 0
        first = last = None
        for k, s in enumerate(texts):
            a, b = pos, pos + len(s)
            if first is None and i < b or (first is None and i == b == j):
                first = k
                off_first = i - a
            if j <= b and first is not None:
                last = k
                off_last = j - a
                break
            pos = b
        if first == last:
            s = texts[first]
            seg[first].text = s[:off_first] + new + s[off_last:]
        else:
            seg[first].text = texts[first][:off_first] + new
            for k in range(first + 1, last):
                seg[k].text = ""
            seg[last].text = texts[last][off_last:]
        for t in (seg[first], seg[last]):
            t.set(qn("xml:space"), "preserve")
        return True
    return False


def text(p_el):
    return "".join(t.text or "" for seg in segments(p_el) for t in seg)
