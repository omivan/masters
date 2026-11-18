# -*- coding: utf-8 -*-
"""Правки тез ПМК-2026 за «Правилами оформлення матеріалів 2026» та вичитка граматики.

usage: fix_pmk.py in.docx out.docx      (in = «ПМК Омельченко Іван v2.docx»)

Правила: 4–5 с. А4, 14 пт, одинарний інтервал, поля 25/35/25/25 мм (колонтитул 25 мм),
абзац 10 мм, без номерів сторінок; заголовок: УДК, через рядок напівжирні автори,
організація, назва 16 пт; резюме англійською 12 пт курсивом (імена прямим напівжирним,
назва напівжирним курсивом), 3–4 речення, до 8 рядків; розділи «через один рядок з абзацу»,
назва розділу не в останньому рядку сторінки; у формулах латиниця курсивом, грецькі
літери й цифри прямим; назви таблиць 12 пт звичайним шрифтом; до 5 джерел.
"""
import copy
import re
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Mm, Pt
from docx.text.paragraph import Paragraph

from docx_edit import W_T, replace, text

src, dst = sys.argv[1], sys.argv[2]
doc = Document(src)
body = doc.element.body
paras = lambda: [el for el in body if el.tag == qn("w:p")]
P = lambda el: Paragraph(el, None)

EDITS = [
    # ---------- заголовок і резюме ----------
    ("Д-р фіз.-мат. наук, проф. Лось В. М., магістрант Омельченко І. Ю.",
     "Д.ф.-м.н., професор Лось В.М., магістрант Омельченко І.Ю."),
    ("A MODEL FOR MUSICAL INSTRUMENT RECOGNITION IN MULTI-INSTRUMENT AUDIO RECORDINGS",
     "A model for musical instrument recognition in multi-instrument audio recordings"),
    ("A convolutional neural network is proposed whose first layer combines square, temporal and timbral filters, "
     "the latter applied on a logarithmic frequency axis so that each filter covers a constant musical interval "
     "regardless of pitch. To reduce the mismatch between single-instrument training data and multi-instrument "
     "test data, the model is trained on synthetic mixtures obtained by adding training excerpts in linear power. "
     "On the IRMAS dataset, with a validation split grouped by recordings and a decision threshold chosen without "
     "test data, the model achieves",
     "A convolutional neural network is proposed whose timbral filters operate on a logarithmic frequency axis, "
     "so that each filter covers a constant musical interval regardless of pitch; the model is trained on "
     "synthetic mixtures of training excerpts added in linear power. On the IRMAS dataset the model achieves"),
    ("exceeding the published results of known convolutional models with 656 thousand parameters.",
     "exceeding the published results of known convolutional models while having only 656 thousand parameters."),
    # ---------- Вступ: невирішене питання — точність ----------
    ("Найскладнішим є випадок багатоінструментних записів, у яких кілька інструментів звучать одночасно. "
     "Найкращі опубліковані згорткові моделі на стандартному наборі даних IRMAS досягають макроусередненої "
     "F1-міри 0,503 [1] та 0,516 [2], проте навчаються на фрагментах з одним інструментом, а застосовуються "
     "до записів з кількома інструментами.",
     "Найскладнішими для розпізнавання є багатоінструментні записи, у яких одночасно звучать кілька "
     "інструментів. Навіть найкращі опубліковані згорткові моделі на стандартному наборі даних IRMAS "
     "досягають макроусередненої F1-міри лише 0,503 [1] і 0,516 [2], тож підвищення їхньої точності "
     "залишається відкритою проблемою."),
    # ---------- Постановка задачі ----------
    ("шляхом розроблення моделі згорткової нейронної мережі з музично обґрунтованими фільтрами та методу її "
     "навчання на синтетичних сумішах записів.",
     "шляхом розроблення моделі згорткової нейронної мережі."),
    ("а тестові записи тривалістю 5–20 с одним або кількома [3].",
     "а тестові записи тривалістю 5–20 с містять один або кілька інструментів [3]."),
    # ---------- Темброві фільтри ----------
    ("Тембральні фільтри на логарифмічній частотній осі", "Темброві фільтри на логарифмічній частотній осі"),
    ("Вхідними даними моделі є логарифмічна мел-спектрограма з 128 смугами та її часові похідні.",
     "Модель працює з логарифмічною мел-спектрограмою зі 128 смугами."),
    ("Для частот 55–110 Гц октава займає 3 смуги, а для 3,5–7 кГц 28 смуг, тобто",
     "Октава 55–110 Гц займає 3 смуги, а октава 3,5–7 кГц займає 28 смуг, отже,"),
    ("Тому тембральні фільтри виконуються на логарифмічній частотній осі",
     "Тому темброві фільтри застосовуються на логарифмічній частотній осі"),
    # ---------- Архітектура ----------
    ("Вхідними даними моделі є тензор ", "Вхідний тензор "),
    ("розміром 3×128×130, що відповідає фрагменту тривалістю 3 с.",
     "розміром 3×128×130 містить мел-спектрограму фрагмента тривалістю 3 с та її першу й другу часові похідні."),
    ("є 8 тембральними фільтрами", "є 8 тембровими фільтрами"),
    ("Далі слідують три згорткові блоки з фільтрами 3×3, кожен з яких містить згортку, пакетну нормалізацію, "
     "випрямлення та підвибір максимуму. В останньому блоці використовується адаптивний вибір максимуму, який, "
     "на відміну від усереднення, зберігає сильну реакцію на інструмент, що звучить лише частину фрагмента. "
     "Класифікатор з двох повнозв’язних шарів повертає 11 незалежних ймовірностей присутності інструментів "
     "через сигмоїдну функцію. Архітектуру наведено в таблиці 1; модель має 656 тис. параметрів.",
     "Після першого шару застосовано пакетну нормалізацію, випрямлення та вибір максимуму у вікнах 2×2. "
     "Далі розміщено три згорткові блоки з фільтрами 3×3 і тими самими операціями, що формують відповідно "
     "64, 128 і 256 карт ознак. В останньому блоці застосовано адаптивний вибір максимуму до "
     "розміру 2×2, який, на відміну від усереднення, зберігає сильний відгук на інструмент, що звучить лише "
     "частину фрагмента. Класифікатор із двох повнозв’язних шарів (1024 і 256 нейронів) через сигмоїдну "
     "функцію повертає 11 незалежних імовірностей присутності інструментів. Модель має 656 тис. параметрів."),
    # ---------- Навчання на сумішах ----------
    ("Оскільки звуки додаються в лінійній потужності,",
     "Оскільки під час накладання звуків додаються їхні потужності,"),
    # ---------- Вибір порогу ----------
    ("а звичайна перевірочна вибірка містить по одному інструменту і схиляє до порогу, що пригнічує "
     "другорядні інструменти.",
     "а в звичайній перевірочній вибірці кожен фрагмент містить один інструмент, що схиляє до порогу, "
     "який пригнічує другорядні інструменти."),
    ("Найкращі значення лежать на плато 0,40–0,50, і обрано поріг 0,5.",
     "Найкращі значення F1-міри досягаються за порогів 0,40–0,50, тому обрано поріг 0,5."),
    # ---------- Результати ----------
    (" Перевірочну вибірку сформовано за записами, щоб фрагменти одного запису не потрапляли одночасно до "
     "навчальної та перевірочної вибірок: випадковий поділ фрагментів завищує F1-міру на перевірочній вибірці "
     "з 0,72 до 0,81.", ""),
    ("Порівняння з існуючими рішеннями наведено в таблиці 2.",
     "Порівняння з існуючими рішеннями наведено у таблиці 1."),
    ("маючи в 2,2 раза менше параметрів", "маючи у 2,2 раза менше параметрів"),
    ("Найкраще розпізнаються голос (F1-міра 0,92) та саксофон (0,73), найгірше кларнет (0,21) і віолончель (0,31), "
     "які рідко трапляються в тестовій вибірці.",
     "Найкраще розпізнаються голос (F1-міра 0,92) і саксофон (0,73), а найгірше розпізнаються кларнет (0,21) "
     "і віолончель (0,31), які рідко трапляються у тестовій вибірці."),
    # (абзац про внесок складових і гармонічне представлення [5] прибрано — див. нижче)
    # ---------- Висновки ----------
    ("Розроблено модель згорткової нейронної мережі, у якій тембральні фільтри працюють на логарифмічній "
     "частотній осі й охоплюють сталий музичний інтервал, та метод її навчання на синтетичних "
     "багатоінструментних сумішах.",
     "Розроблено модель згорткової нейронної мережі для розпізнавання музичних інструментів "
     "у багатоінструментних звукових записах. Її темброві фільтри працюють на логарифмічній частотній осі, "
     "тому однаково описують тембр інструмента на будь-якій висоті ноти, а перша та друга часові похідні "
     "спектрограми на вході підкреслюють атаку й згасання звуку. Запропоновано також метод навчання "
     "моделі на синтетичних сумішах записів, що наближає умови навчання до умов застосування."),
    ("Подальші дослідження передбачають навчання на повній версії набору IRMAS та підвищення якості "
     "розпізнавання інструментів акомпанементу і рідкісних класів.",
     "Подальші дослідження передбачають перевірку моделі на інших наборах даних та поліпшення розпізнавання "
     "інструментів акомпанементу і рідкісних класів."),
    # ---------- Література: у стилі прикладу з Правил ----------
    ("Han Y., Kim J., Lee K. Deep convolutional neural networks for predominant instrument recognition in "
     "polyphonic music. IEEE/ACM Transactions on Audio, Speech, and Language Processing. 2017. Vol. 25, No. 1. "
     "P. 208–221.",
     "Han Y. Deep convolutional neural networks for predominant instrument recognition in polyphonic music / "
     "Y. Han, J. Kim, K. Lee // IEEE/ACM Transactions on Audio, Speech, and Language Processing. – 2017. – "
     "Vol. 25, № 1. – P. 208–221."),
    ("Pons J., Slizovskaia O., Gong R., Gómez E., Serra X. Timbre analysis of music audio signals with "
     "convolutional neural networks. Proceedings of the 25th European Signal Processing Conference (EUSIPCO). "
     "Kos, 2017. P. 2744–2748.",
     "Pons J. Timbre analysis of music audio signals with convolutional neural networks / J. Pons, "
     "O. Slizovskaia, R. Gong, E. Gómez, X. Serra // Proceedings of the 25th European Signal Processing "
     "Conference (EUSIPCO). – Kos, 2017. – P. 2744–2748."),
    ("Bosch J. J., Janer J., Fuhrmann F., Herrera P. A comparison of sound segregation techniques for predominant "
     "instrument recognition in musical audio signals. Proceedings of the 13th International Society for Music "
     "Information Retrieval Conference (ISMIR). Porto, 2012. P. 559–564.",
     "Bosch J. J. A comparison of sound segregation techniques for predominant instrument recognition in musical "
     "audio signals / J. J. Bosch, J. Janer, F. Fuhrmann, P. Herrera // Proceedings of the 13th International "
     "Society for Music Information Retrieval Conference (ISMIR). – Porto, 2012. – P. 559–564."),
    ("Zhang H., Cisse M., Dauphin Y. N., Lopez-Paz D. mixup: beyond empirical risk minimization. Proceedings of "
     "the 6th International Conference on Learning Representations (ICLR). Vancouver, 2018.",
     "Zhang H. mixup: beyond empirical risk minimization / H. Zhang, M. Cisse, Y. N. Dauphin, D. Lopez-Paz // "
     "Proceedings of the 6th International Conference on Learning Representations (ICLR). – Vancouver, 2018."),
]

missing = []
for old, new in EDITS:
    if not any(replace(p, old, new) for p in paras()):
        missing.append(old[:60])

# абзац про внесок складових (суміші, довше навчання, гармонічне представлення [5]) — прибрати
contrib = [p for p in paras() if text(p).startswith("Найбільший внесок дають синтетичні суміші")]
if len(contrib) == 1:
    body.remove(contrib[0])
else:
    missing.append("contribution paragraph")

# джерело [5] (Bittner) більше не цитується — прибрати зі списку літератури
assert not any("[5]" in text(p) for p in paras()), "[5] still cited"
bittner = [p for p in paras() if text(p).startswith("5. Bittner")]
if len(bittner) == 1:
    body.remove(bittner[0])
else:
    missing.append("ref 5")

# ---------- таблиця архітектури → текст (вище); таблиця порівняння стає таблицею 1 ----------
els = list(body)
for i, el in enumerate(els):
    if el.tag == qn("w:p") and text(el).strip() == "Таблиця 1.":
        cap, title, tbl = els[i], els[i + 1], els[i + 2]
        assert text(title).strip() == "Архітектура моделі" and tbl.tag == qn("w:tbl")
        for e in (cap, title, tbl):
            body.remove(e)
        break
else:
    missing.append("table 1")

ps = paras()
for k, p in enumerate(ps):
    if text(p).strip() == "Таблиця 2.":
        title = ps[k + 1]
        assert text(title).strip().startswith("Порівняння з існуючими рішеннями"), text(title)
        replace(p, "Таблиця 2.", "Таблиця 1 – Порівняння з існуючими рішеннями на тестовій вибірці IRMAS")
        body.remove(title)
        pp = P(p)
        pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pp.paragraph_format.first_line_indent = 0
        pp.paragraph_format.keep_with_next = True
        for r in pp.runs:  # назва таблиці: 12 пт, звичайний шрифт
            r.font.size = Pt(12)
            r.font.bold = False
        break
else:
    missing.append("table 2 caption")

# таблиця не розривається між сторінками
for tbl in doc.tables:
    for row in tbl.rows:
        trpr = row._tr.get_or_add_trPr()
        if trpr.find(qn("w:cantSplit")) is None:
            trpr.append(trpr.makeelement(qn("w:cantSplit"), {}))
        for cell in row.cells:
            for cp in cell.paragraphs:
                cp.paragraph_format.keep_with_next = True


# ---------- заголовки розділів ----------
def is_heading(p):
    ppr = p.find(qn("w:pPr"))
    st = ppr.find(qn("w:pStyle")) if ppr is not None else None
    return st is not None and st.get(qn("w:val")).lower().startswith("heading")


ps = paras()
for k, p in enumerate(ps):
    t = text(p).strip()
    if t == "Abstract":  # «Abstract» з абзацу, як у зразку
        P(p).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        P(p).paragraph_format.first_line_indent = Mm(10)
    if is_heading(p) or t == "Abstract":
        # назва розділу не в останньому рядку сторінки: тримати разом з порожнім рядком і текстом
        P(p).paragraph_format.keep_with_next = True
        if k + 1 < len(ps) and not text(ps[k + 1]).strip():
            P(ps[k + 1]).paragraph_format.keep_with_next = True

# абзац, що вводить виокремлену формулу, тримати на одній сторінці з нею
for k, p in enumerate(ps[:-1]):
    nxt = ps[k + 1]
    if nxt.find(".//" + qn("m:oMathPara")) is not None and not text(nxt).strip():
        P(p).paragraph_format.keep_with_next = True

# ---------- одиниці в одному рядку з числом (нерозривний пробіл) ----------
UNIT = re.compile(r"(\d) (с|Гц|кГц|дБ|мел|тис\.|млн)(?=[\s,.;:)]|$)")
for t in body.iter(W_T):
    if t.text and UNIT.search(t.text):
        t.text = UNIT.sub("\\1\u00a0\\2", t.text)
    if t.text and " ± " in t.text:  # 0,524 ± 0,004 — не розривати
        t.text = t.text.replace(" ± ", "\u00a0±\u00a0")

# ---------- грецькі літери у формулах прямим шрифтом ----------
M_R, M_T, M_RPR, M_STY = qn("m:r"), qn("m:t"), qn("m:rPr"), qn("m:sty")
GREEK = re.compile("([\u0370-\u03ff]+)")
n_greek = 0
for mr in list(body.iter(M_R)):
    mt = mr.find(M_T)
    if mt is None or not mt.text or not GREEK.search(mt.text):
        continue
    parent, pos = mr.getparent(), mr.getparent().index(mr)
    for j, piece in enumerate(x for x in GREEK.split(mt.text) if x):
        new = copy.deepcopy(mr)
        new.find(M_T).text = piece
        if GREEK.fullmatch(piece):
            rpr = new.find(M_RPR)
            if rpr is None:
                rpr = new.makeelement(M_RPR, {})
                new.insert(0, rpr)
            for old in rpr.findall(M_STY):
                rpr.remove(old)
            rpr.insert(0, rpr.makeelement(M_STY, {qn("m:val"): "p"}))
            n_greek += 1
        parent.insert(pos + j, new)
    parent.remove(mr)

# ---------- поля: колонтитул 25 мм ----------
for sec in doc.sections:
    sec.footer_distance = Mm(25)

doc.save(dst)
print("missing:", missing, "| greek runs upright:", n_greek)
