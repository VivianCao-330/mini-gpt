"""Render the Markdown research reports. Requires reportlab and a CJK TrueType font."""
import os
from pathlib import Path
import re
from xml.sax.saxutils import escape, quoteattr

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent
INK = '#15283C'
BLUE = '#164867'
WIDTH = A4[0] - 98


def register_fonts():
    for name, face in [('Body', 'Light'), ('Strong', 'Medium')]:
        path = os.environ.get('REPORT_FONT_' + name.upper(), f'/System/Library/Fonts/STHeiti {face}.ttc')
        pdfmetrics.registerFont(TTFont(name, path, subfontIndex=1))
    pdfmetrics.registerFontFamily('Body', normal='Body', bold='Strong')


def style(name, size, leading, **kwargs):
    return ParagraphStyle(
        name,
        fontName='Body',
        fontSize=size,
        leading=leading,
        wordWrap='CJK',
        textColor=colors.HexColor(INK),
        **kwargs,
    )


body = style('body', 10, 15.4, spaceAfter=7)
title = style('title', 22.8, 31, spaceAfter=13)
h2 = style('heading', 16.1, 22, keepWithNext=True, spaceBefore=8)
h3 = style('subheading', 12.1, 17, spaceAfter=5, spaceBefore=6, keepWithNext=True)
h2.textColor = colors.HexColor(BLUE)
h3.textColor = colors.HexColor(BLUE)
cell = style('cell', 9.1, 13.7)
caption = style('caption', 8.6, 13, spaceAfter=6)


def para(text, fmt=body):
    text = escape(text)
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)

    def link(match):
        label, target = match.groups()
        if not target.startswith(('https://', 'http://')):
            target = 'file:' + target.partition('#')[0]
        return '<a color="' + BLUE + '" href=' + quoteattr(target) + '>' + label + '</a>'

    text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', link, text)
    return Paragraph(text.replace('`', ''), fmt)


def table(lines):
    values = [
        [x.strip() for x in line.strip('|').split('|')]
        for line in lines
        if not re.match(r'^\|[ :|-]+\|$', line)
    ]
    n = len(values[0])
    fractions = (
        [0.24, 0.13, 0.12, 0.14, 0.14, 0.10, 0.13]
        if n == 7 and '网页 BPB' in values[0]
        else [0.37, 0.11, 0.52]
        if n == 3 and values[0][0] == '试训数据'
        else [0.215, 0.505, 0.28]
        if '决策' in values[0][-1]
        else [0.31, 0.08, 0.16, 0.16, 0.17, 0.12]
        if n == 6
        else [0.27, 0.73]
        if n == 2
        else [0.40, 0.30, 0.30]
        if n == 3
        else [1 / n] * n
    )
    rows = [[para(('**' + s + '**') if i == 0 else s, cell) for s in row] for i, row in enumerate(values)]
    t = Table(rows, colWidths=[WIDTH * f for f in fractions], repeatRows=1, hAlign='LEFT')
    t.setStyle(
        TableStyle(
            [
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8eff4')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f8fa')]),
                ('GRID', (0, 0), (-1, -1), 0.42, colors.HexColor('#c9d5df')),
                ('LEFTPADDING', (0, 0), (-1, -1), 5.4),
                ('RIGHTPADDING', (0, 0), (-1, -1), 5.4),
                ('TOPPADDING', (0, 0), (-1, -1), 4.3),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 4.3),
            ]
        )
    )
    return t


def render(path):
    lines = path.read_text().splitlines()
    label = lines.pop(0).removeprefix('# ')
    flow = [para('**' + label + '**', title)]

    def footer(canvas, doc):
        canvas.setTitle(label)
        canvas.setFillColor(colors.HexColor('#4f6780'))
        canvas.setFont('Body', 8.5)
        canvas.drawString(45, 20, label)
        canvas.drawRightString(A4[0] - 44, 20, str(doc.page))

    while lines:
        line = lines.pop(0).strip()
        if not line:
            continue
        if line == '<!-- page -->':
            flow.append(PageBreak())
        elif line.startswith('## '):
            line = line[3:]
            if line.startswith('1. '):
                flow.append(PageBreak())
            rule = HRFlowable(width='100%', thickness=0.7, color=colors.HexColor(BLUE), spaceAfter=8)
            rule.keepWithNext = True
            flow += [para('**' + line + '**', h2), rule]
        elif line.startswith('### '):
            flow.append(para('**' + line[4:] + '**', h3))
        elif line.startswith('> '):
            box = Table([[para(line[2:], cell)]], colWidths=[WIDTH], hAlign='LEFT')
            box.setStyle(
                TableStyle(
                    [
                        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f0f4f7')),
                        ('LINEBEFORE', (0, 0), (0, -1), 2, colors.HexColor('#567e96')),
                        ('LEFTPADDING', (0, 0), (-1, -1), 10),
                        ('TOPPADDING', (0, 0), (-1, -1), 8),
                        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
                    ]
                )
            )
            flow.append(box)
        elif line.startswith('|'):
            rows = [line]
            while lines and lines[0].startswith('|'):
                rows.append(lines.pop(0))
            flow += [KeepTogether([table(rows)]), Spacer(1, 8)]
        elif line.startswith('!['):
            alt, img = re.fullmatch(r'!\[([^\]]+)\]\(([^)]+)\)', line).groups()
            figure = Image(str(path.parent / img))
            max_height = 175 if 'cosine' in img else 260
            scale = min(WIDTH / figure.imageWidth, max_height / figure.imageHeight)
            figure.drawWidth = figure.imageWidth * scale
            figure.drawHeight = figure.imageHeight * scale
            flow.append(KeepTogether([figure, para(alt, caption)]))
        else:
            flow.append(para(line))
    document = SimpleDocTemplate(
        str(path.with_suffix('.pdf')),
        pagesize=A4,
        leftMargin=43,
        rightMargin=43,
        topMargin=44,
        bottomMargin=42,
    )
    document.build(flow, onFirstPage=footer, onLaterPages=footer)


if __name__ == '__main__':
    register_fonts()
    for name in ('ablations', 'scaling_lab', 'innovative_experiments', 'sft_retrospective'):
        render(ROOT / (name + '.md'))
