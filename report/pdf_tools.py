"""Small helpers for the two PDF files: fonts, styles, numbers from the CSV files."""

import os
import sys

import matplotlib
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import config  # noqa: E402

# The DejaVu fonts come with matplotlib, so nothing has to be installed.
FONTS = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
for name, file in [("Text", "DejaVuSerif"), ("TextB", "DejaVuSerif-Bold"), ("TextI", "DejaVuSerif-Italic"),
                   ("Sans", "DejaVuSans"), ("SansB", "DejaVuSans-Bold"), ("Mono", "DejaVuSansMono")]:
    pdfmetrics.registerFont(TTFont(name, os.path.join(FONTS, file + ".ttf")))
pdfmetrics.registerFontFamily("Text", normal="Text", bold="TextB", italic="TextI", boldItalic="TextB")
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="SansB", italic="Sans", boldItalic="SansB")

INK = colors.HexColor("#191919")
GREY = colors.HexColor("#555555")
RULE = colors.HexColor("#c8c8c8")

BODY = ParagraphStyle("body", fontName="Text", fontSize=9, leading=13, textColor=INK, spaceAfter=6)
TITLE = ParagraphStyle("title", fontName="SansB", fontSize=16, leading=21, textColor=INK, spaceAfter=3)
BYLINE = ParagraphStyle("byline", fontName="Sans", fontSize=8.5, leading=12, textColor=GREY, spaceAfter=8)
H1 = ParagraphStyle("h1", fontName="SansB", fontSize=12, leading=16, textColor=INK, spaceBefore=9,
                    spaceAfter=4, keepWithNext=1)
H2 = ParagraphStyle("h2", fontName="SansB", fontSize=9.5, leading=13, textColor=INK, spaceBefore=6,
                    spaceAfter=3, keepWithNext=1)
CAPTION = ParagraphStyle("caption", fontName="Sans", fontSize=7.8, leading=11, textColor=GREY, spaceAfter=8)
CELL = ParagraphStyle("cell", fontName="Sans", fontSize=8, leading=11, textColor=INK)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="SansB")
CELLC = ParagraphStyle("cellc", parent=CELL, alignment=TA_CENTER)
CODE = ParagraphStyle("code", fontName="Mono", fontSize=7.4, leading=10.2, textColor=INK,
                      backColor=colors.HexColor("#f4f4f4"), borderPadding=5, leftIndent=5,
                      rightIndent=5, spaceBefore=5, spaceAfter=10)


def p(text, style=BODY):
    return Paragraph(text, style)


def bullets(items):
    style = ParagraphStyle("bullet", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=3)
    return [Paragraph(item, style, bulletText="•") for item in items] + [Spacer(1, 3)]


def code(text):
    return Preformatted(text.strip("\n"), CODE)


def table(rows, widths, center_from=None):
    """First row = header. Columns from `center_from` on are centred."""
    cells = []
    for r, row in enumerate(rows):
        line = []
        for c, value in enumerate(row):
            centred = center_from is not None and c >= center_from
            style = ParagraphStyle("x", parent=CELLC if centred else CELL,
                                   fontName="SansB" if r == 0 else "Sans")
            line.append(Paragraph(str(value), style))
        cells.append(line)
    made = Table(cells, colWidths=[w * cm for w in widths], repeatRows=1, hAlign="LEFT")
    made.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 0.9, INK), ("LINEBELOW", (0, 1), (-1, -1), 0.35, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 3)]))
    return made


def picture(path, width, caption, heading=None):
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    above = [p(heading, H2)] if heading else []   # the heading stays on the page of its picture
    return KeepTogether(above + [Image(path, width=width * cm, height=width * cm * h / w), p(caption, CAPTION)])


def build(path, title, author, story):
    def footer(canvas, doc):
        canvas.setFont("Sans", 7.5)
        canvas.setFillColor(GREY)
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, str(doc.page))
    SimpleDocTemplate(path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.7 * cm,
                      bottomMargin=1.8 * cm, title=title, author=author
                      ).build(story, onFirstPage=footer, onLaterPages=footer)
    print("Wrote", path)


class Numbers:
    """Every number in the PDFs comes from here, that is from the CSV files."""

    def __init__(self):
        self.results = pd.read_csv(config.RESULTS_FILE)
        self.tuning = pd.read_csv(config.TUNING_FILE)
        self.sweep = pd.read_csv(config.LR_SWEEP_FILE)
        from make_figures import load_all_lengths
        self.length_runs = len(pd.read_csv(config.LENGTH_FILE))
        self.lengths = load_all_lengths(self.results)
        self.seeds = self.results["seed"].nunique()

    def _cells(self, method, budget, column):
        t = self.results
        return t[(t["method"] == method) & (t["images_per_class"] == budget)][column]

    def mean(self, method, budget, column="test_acc"):
        return self._cells(method, budget, column).mean()

    def text(self, method, budget, column="test_acc"):
        values = self._cells(method, budget, column)
        return f"{values.mean():.1f} ± {values.std():.1f}"

    def m(self, method, budget, column="test_acc"):
        return f"{self.mean(method, budget, column):.1f}"

    def gap(self, better, worse, budget):
        return f"{self.mean(better, budget) - self.mean(worse, budget):.1f}"

    def tuned(self, method, lr, budget):
        t = self.tuning
        return t[(t["method"] == method) & (t["head_lr"] == lr) & (t["images_per_class"] == budget)]["val_acc"].mean()

    def swept(self, lr, budget, when_chosen=False):
        """Mean over seeds. when_chosen=True: only the runs we had when the rate was chosen."""
        t = self.sweep
        rows = t[(t["backbone_lr"] == lr) & (t["images_per_class"] == budget)]
        if when_chosen:
            rows = rows[[(budget, seed) in config.TUNE_RUNS for seed in rows["seed"]]]
        return rows["val_acc"].mean()

    def wins(self, budget):
        """In how many seeds does fine-tuning beat the frozen backbone?"""
        rows = self.results[self.results["images_per_class"] == budget]
        table = rows.pivot(index="seed", columns="method", values="test_acc")
        return int((table["finetune"] > table["frozen"]).sum())

    def st(self, method, budget, steps, column="test_acc"):
        """Any training length: mean over the seeds that all lengths have."""
        return f"{self._length(method, budget, steps, column).mean():.1f}"

    def _length(self, method, budget, steps, column="test_acc"):
        t = self.lengths
        return t[(t["method"] == method) & (t["images_per_class"] == budget) & (t["steps"] == steps)][column]

    def gain(self, method, steps):
        """Points gained when the labels grow from 500 to 1500 images per class."""
        change = self._length(method, 1500, steps).mean() - self._length(method, 500, steps).mean()
        return f"{change:.1f}".replace("-", "\u2212")

    def lead(self, steps, budget=1500):
        """Fine-tuning minus training from scratch, in points, for one training length."""
        return f"{self._length('finetune', budget, steps).mean() - self._length('scratch', budget, steps).mean():.1f}"

    def lengths_table(self):
        names = {"scratch": "From scratch", "frozen": "Frozen backbone", "finetune": "Fine-tuning"}
        rows = [["Steps", "Method"] + [str(b) for b in config.LABEL_BUDGETS]]
        for steps in sorted(self.lengths["steps"].unique()):
            for method in config.METHODS:
                rows.append([f"{steps:,}", names[method]] + [self.st(method, b, steps) for b in config.LABEL_BUDGETS])
        return rows

    def main_table(self, column="test_acc"):
        names = {"scratch": "From scratch", "frozen": "Frozen backbone", "finetune": "Fine-tuning"}
        rows = [["Method"] + [str(b) for b in config.LABEL_BUDGETS]]
        for method in config.METHODS:
            rows.append([names[method]] + [self.text(method, b, column) for b in config.LABEL_BUDGETS])
        return rows
