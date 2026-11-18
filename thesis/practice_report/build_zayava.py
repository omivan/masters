# -*- coding: utf-8 -*-
"""Заява магістранта про затвердження теми та наукового керівника (за зразком Додатка 4
методичних рекомендацій з практики). usage: build_zayava.py out.docx"""
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

out = sys.argv[1]
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.top_margin = sec.bottom_margin = Cm(2)
sec.left_margin, sec.right_margin = Cm(3), Cm(1.5)

st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(14)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
pf = st.paragraph_format
pf.space_before = pf.space_after = Pt(0)
pf.line_spacing = 1.5


def para(text="", align=None, indent_left=None, first_line=None, bold=False, space_before=0):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    if indent_left is not None:
        p.paragraph_format.left_indent = indent_left
    if first_line is not None:
        p.paragraph_format.first_line_indent = first_line
    p.paragraph_format.space_before = Pt(space_before)
    if text:
        r = p.add_run(text)
        r.bold = bold
    return p


HEAD = Cm(7)
for line in ["Завідувачу кафедри прикладної математики",
             "Данилу ТАВРОВУ",
             "студента",
             "Омельченка Івана Юрійовича",
             "Курс 2, група КМ-51мп"]:
    para(line, indent_left=HEAD)

para("ЗАЯВА", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=36)
para()
body = [
    "Для виконання магістерської дисертації прошу призначити мені наукового "
    "керівника, професора кафедри прикладної математики ФПМ, доктора "
    "фіз.-мат. наук, професора Лося В. М.",
    "Прошу затвердити за мною тему магістерської дисертації «Модель для "
    "ідентифікації музичних інструментів в аудіозаписах на основі методів "
    "машинного навчання».",
    "Формалізація постановки задачі дисертаційного дослідження додається.",
]
for t in body:
    para(t, align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_line=Cm(1.25))

para("«____» ____________ 2026 р.", align=WD_ALIGN_PARAGRAPH.RIGHT, space_before=28)


def signature(name):
    p = para(space_before=24)
    p.paragraph_format.left_indent = Cm(1.25)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(11), WD_TAB_ALIGNMENT.LEFT)
    p.add_run(name + "\t_______________")
    q = para()
    q.paragraph_format.line_spacing = 1.0
    q.paragraph_format.tab_stops.add_tab_stop(Cm(12.8), WD_TAB_ALIGNMENT.CENTER)
    r = q.add_run("\t(підпис)")
    r.font.size = Pt(10)


signature("Іван ОМЕЛЬЧЕНКО")
signature("Валерій ЛОСЬ")

doc.core_properties.author = "Омельченко Іван Юрійович"
doc.core_properties.title = "Заява"
doc.save(out)
print("saved", out)
