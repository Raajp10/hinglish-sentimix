"""Export docs/report.md -> docs/report.docx and docs/slides.md -> docs/slides.pptx.
    pip install python-docx python-pptx
    python docs/export.py
Open report.docx in Word / Google Docs and save as PDF for submission."""
import re
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt
from pptx import Presentation
from pptx.util import Inches as PI, Pt as PP

DOCS = Path(__file__).resolve().parent
FIG = DOCS.parent / "results/figures"


def add_runs(par, text):
    # **bold** and *italic*
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if part.startswith("**"):
            par.add_run(part[2:-2]).bold = True
        elif part.startswith("*") and len(part) > 1:
            par.add_run(part[1:-1]).italic = True
        elif part:
            par.add_run(part.replace("`", ""))


def report():
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)
    lines = (DOCS / "report.md").read_text().splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[-| ]+\|$", lines[i]):
                    rows.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            t = doc.add_table(rows=len(rows), cols=len(rows[0]))
            t.style = "Light Grid Accent 1"
            for r, row in enumerate(rows):
                for c, cell in enumerate(row):
                    p = t.cell(r, c).paragraphs[0]
                    add_runs(p, cell)
                    for run in p.runs:
                        run.font.size = Pt(9)
            doc.add_paragraph()
            continue
        m = re.match(r"!\[.*\]\((.+)\)", ln)
        if m:
            doc.add_picture(str((DOCS / m.group(1)).resolve()), width=Inches(6.2))
        elif ln.startswith("# "):
            doc.add_heading(ln[2:], 0)
        elif ln.startswith("## "):
            doc.add_heading(ln[3:], 1)
        elif ln.startswith("### "):
            doc.add_heading(ln[4:], 2)
        elif ln.strip() in ("---", ""):
            pass
        elif re.match(r"^\s*- ", ln):
            add_runs(doc.add_paragraph(style="List Bullet"), ln.strip()[2:])
        elif re.match(r"^\d+\. ", ln):
            add_runs(doc.add_paragraph(style="List Number"), re.sub(r"^\d+\. ", "", ln))
        elif ln.startswith(">"):
            add_runs(doc.add_paragraph(style="Intense Quote"), ln.lstrip("> "))
        else:
            add_runs(doc.add_paragraph(), ln.strip())
        i += 1
    doc.save(DOCS / "report.docx")


def slides():
    prs = Presentation()
    prs.slide_width, prs.slide_height = PI(13.33), PI(7.5)
    text = (DOCS / "slides.md").read_text()
    for block in re.split(r"\n(?=\*\*\d+\. )", text)[1:]:
        lines = [l for l in block.strip().splitlines() if l.strip()]
        head = re.match(r"\*\*\d+\. (.+?)\*\*(.*)", lines[0])
        title, rest = head.group(1), head.group(2)
        figs = re.findall(r"`(\w+)\.png`", rest)
        s = prs.slides.add_slide(prs.slide_layouts[5])
        s.shapes.title.text = title
        s.shapes.title.text_frame.paragraphs[0].font.size = PP(32)
        body_w = PI(6.0) if figs else PI(12.3)
        tb = s.shapes.add_textbox(PI(0.5), PI(1.5), body_w, PI(5.5)).text_frame
        tb.word_wrap = True
        for j, l in enumerate(lines[1:]):
            p = tb.paragraphs[0] if j == 0 else tb.add_paragraph()
            p.text = ("• " if l.startswith("- ") else "") + l.lstrip("- ").replace("`", "")
            p.font.size = PP(18 if figs else 22)
            p.space_after = PP(8)
        for k, f in enumerate(figs):
            h = PI(5.5 / len(figs))
            s.shapes.add_picture(str(FIG / f"{f}.png"), PI(6.7), PI(1.5) + k * h, height=h - PI(0.1))
    prs.save(DOCS / "slides.pptx")


if __name__ == "__main__":
    report()
    slides()
    print("wrote docs/report.docx and docs/slides.pptx")
