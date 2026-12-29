"""Tata letak A4 untuk laporan UAS. Semua jarak dalam point dari atas halaman."""
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas

W, H = A4
LEFT = 38
WIDTH = W - 2 * LEFT
INK, SOFT = "#112D40", "#455F70"
TEAL, LIGHT, ALT = "#006F6A", "#DEF3ED", "#F0F5F7"
ORANGE = "#AD4828"


class Report:
    def __init__(self, path, part, subject):
        self.c = Canvas(str(path), pagesize=A4, invariant=1)
        self.part, self.subject, self.number = part, subject, 0
        self.c.setTitle(subject)

    def text(self, x, y, value, size=10, bold=False, color=INK, align="left"):
        font = "Helvetica-Bold" if bold else "Helvetica"
        self.c.setFont(font, size)
        self.c.setFillColor(HexColor(color))
        draw = {"left": self.c.drawString, "right": self.c.drawRightString,
                "center": self.c.drawCentredString}[align]
        draw(x, H - y, str(value))

    def rect(self, x, y, w, h, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, H - y - h, w, h, fill=1, stroke=0)

    def page(self, title, subtitle):
        if self.number:
            self.c.showPage()
        self.number += 1
        self.rect(LEFT, 29, 20, 3, TEAL)
        self.text(LEFT + 27, 34, f"UAS  /  MACHINE LEARNING     +     {self.subject.upper()}", 9, True, TEAL)
        self.text(W - LEFT, 34, f"BAGIAN   {self.part:02}", 9, True, SOFT, "right")
        self.text(LEFT, 72, title, 24, True)
        self.text(LEFT, 93, subtitle, 11, color=SOFT)
        self.rect(LEFT, 794, WIDTH, 0.7, "#BBCED4")
        self.text(LEFT, 811, "UAS Machine Learning    /    Alif Akbar Arraiyan, Ilma Julianti, Pricilia Apriana", 8, color=SOFT)
        self.text(W - LEFT, 811, f"{self.part:02}   /   {self.number:02}", 9, True, TEAL, "right")

    def paragraph(self, y, value, size=10.5, x=LEFT, width=WIDTH, color=INK):
        for line in simpleSplit(value, "Helvetica", size, width):
            self.text(x, y, line, size, color=color)
            y += size * 1.38
        return y

    def heading(self, y, value):
        self.text(LEFT, y, value, 13, True, TEAL)
        return y + 19

    def table(self, y, headers, rows, widths, highlight=None, height=21, size=9):
        assert abs(sum(widths) - WIDTH) < 1 and len(widths) == len(headers)
        for i, row in enumerate([headers] + rows):
            chosen = i - 1 == highlight
            bg = INK if i == 0 else LIGHT if chosen else ALT if i % 2 else "#FFFFFF"
            self.rect(LEFT, y, WIDTH, height, bg)
            x = LEFT
            for j, (cell, w) in enumerate(zip(row, widths, strict=True)):
                bold = i == 0 or chosen
                font = "Helvetica-Bold" if bold else "Helvetica"
                if self.c.stringWidth(str(cell), font, size) > w - 9:
                    raise ValueError(f"Sel terlalu lebar: {cell}")
                self.text(x + w - 5 if j else x + 5, y + (height + size * .7) / 2,
                          cell, size, bold, "#FFFFFF" if i == 0 else INK,
                          "right" if j else "left")
                x += w
            y += height
        return y

    def save(self):
        self.c.save()
