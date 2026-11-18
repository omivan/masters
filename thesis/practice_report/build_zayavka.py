# -*- coding: utf-8 -*-
"""Заявка на участь у конференції ПМК-2026 і відомості про авторів тез
(за зразками з «Правил оформлення матеріалів 2026»).

usage: build_zayavka.py <zayavka.docx> <vidomosti.docx>
"""
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml.ns import qn
from docx.shared import Cm, Mm, Pt

TITLE = "МОДЕЛЬ РОЗПІЗНАВАННЯ МУЗИЧНИХ ІНСТРУМЕНТІВ У БАГАТОІНСТРУМЕНТНИХ ЗВУКОВИХ ЗАПИСАХ"
CONF = "«Прикладна математика та комп’ютинг»"


def new_doc():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297)
    sec.top_margin, sec.bottom_margin = Mm(20), Mm(20)
    sec.left_margin = sec.right_margin = Mm(25)
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(14)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    pf = st.paragraph_format
    pf.space_before = pf.space_after = Pt(0)
    pf.line_spacing = 1.0
    return doc


def para(doc, text="", align=WD_ALIGN_PARAGRAPH.JUSTIFY, first=Mm(10), left=None, bold=False, size=None):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.first_line_indent = first
    if left is not None:
        p.paragraph_format.left_indent = left
    if text:
        r = p.add_run(text)
        r.bold = bold
        if size:
            r.font.size = Pt(size)
    return p


# ---------------- Заявка ----------------
doc = new_doc()
para(doc, "До Оргкомітету конференції " + CONF, align=WD_ALIGN_PARAGRAPH.RIGHT, first=0, left=Cm(8.5))
para(doc)
para(doc, "ЗАЯВКА", align=WD_ALIGN_PARAGRAPH.CENTER, first=0)
para(doc)
para(doc, "Ми, що нижче підписалися, ОМЕЛЬЧЕНКО Іван Юрійович, студент 6-го курсу ФПСПМ, гр. КМ-51мп, "
          "та ЛОСЬ Валерій Миколайович, доктор фіз.\u2011мат. наук, професор кафедри ПМА, просимо допустити нас до участі "
          "в конференції з доповіддю на тему «" + TITLE + "».")
para(doc, "З правилами оформлення матеріалів для участі в конференції ознайомлені.")
para(doc)
para(doc)


def sign(name, date=False):
    p = para(doc, first=Mm(10), align=WD_ALIGN_PARAGRAPH.LEFT)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(9), WD_TAB_ALIGNMENT.LEFT)
    p.add_run(("«____» листопада 2026 р." if date else "") + "\t____________ " + name)
    q = para(doc, first=0, align=WD_ALIGN_PARAGRAPH.LEFT)
    q.paragraph_format.tab_stops.add_tab_stop(Cm(10.2), WD_TAB_ALIGNMENT.CENTER)
    r = q.add_run("\t(підпис)")
    r.font.size = Pt(10)


sign("Омельченко І.Ю.", date=True)
sign("Лось В.М.")
doc.core_properties.author = "Омельченко Іван Юрійович"
doc.core_properties.title = "Заявка на участь у конференції ПМК-2026"
doc.save(sys.argv[1])

# ---------------- Відомості про авторів ----------------
doc = new_doc()
for line in ["ВІДОМОСТІ", "ПРО АВТОРІВ ТЕЗ ДОПОВІДІ", "НА ТЕМУ", "«" + TITLE + "»",
             "на конференції " + CONF]:
    para(doc, line, align=WD_ALIGN_PARAGRAPH.CENTER, first=0)
para(doc)
BL = "________________________________"
para(doc, "1) ОМЕЛЬЧЕНКО Іван Юрійович – магістрант ФПСПМ КПІ ім. Ігоря Сікорського, група КМ-51мп.")
para(doc, "Домашня адреса: м. Миколаїв, вул. Ковальська, 28, кв. 4, контактний телефон: "
          "+44 7592 297118, електронна адреса: ivan.omelchenk@gmail.com.")
para(doc)
para(doc, "2) ЛОСЬ Валерій Миколайович – доктор фіз.\u2011мат. наук, професор, професор кафедри "
          "прикладної математики ФПСПМ КПІ ім. Ігоря Сікорського.")
para(doc, "Службова адреса: 03056, м. Київ, пр. Берестейський, 37, КПІ ім. Ігоря Сікорського, "
          "контактний телефон: ______________, електронна адреса: ______________.")
doc.core_properties.author = "Омельченко Іван Юрійович"
doc.core_properties.title = "Відомості про авторів тез доповіді"
doc.save(sys.argv[2])
print("saved")
