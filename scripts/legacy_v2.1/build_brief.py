"""Build docs/VoiceClean_Technical_Brief.pdf (2-page technical brief for a CV / portfolio).

Requires reportlab:  pip install reportlab   then   python scripts/build_brief.py
Run scripts/make_figures.py first so docs/images/*.png exist.
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "docs" / "images"
OUT = ROOT / "docs" / "VoiceClean_Technical_Brief.pdf"

INK, MUTED = colors.HexColor("#1a1d26"), colors.HexColor("#5b6275")
TEAL, GOLD, DARK, LIGHT = (colors.HexColor("#00a58e"), colors.HexColor("#c98a00"),
                           colors.HexColor("#12141a"), colors.HexColor("#f2f5f8"))

loc = sum(len(f.read_text(encoding="utf-8").splitlines()) for f in (ROOT / "src" / "voiceclean").glob("*.py"))
n_tests = sum(1 for f in (ROOT / "tests").glob("test_*.py")
              for l in f.read_text().splitlines() if l.startswith("def test_"))

body = ParagraphStyle("body", fontName="Helvetica", fontSize=9.4, leading=13.2, textColor=INK, alignment=TA_LEFT)
small = ParagraphStyle("small", parent=body, fontSize=8.2, leading=11, textColor=MUTED)
h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=TEAL,
                    spaceBefore=9, spaceAfter=4)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=11, bulletIndent=0, spaceAfter=2.2)
cell = ParagraphStyle("cell", parent=body, fontSize=8.6, leading=11.2)
big = ParagraphStyle("big", fontName="Helvetica-Bold", fontSize=17, leading=19, textColor=TEAL)


def B(text):
    return Paragraph(text, bullet, bulletText="\u2022")


def header():
    t = Paragraph('<font color="white" size="23"><b>VoiceClean Pro</b></font>'
                  '&nbsp;&nbsp;<font color="#ffd166" size="10"><b>ALPHA v2.1.0</b></font><br/>'
                  '<font color="#cfd5e3" size="11.5">Noise Reduction &amp; Voice Analysis Studio - Technical Brief</font><br/>'
                  '<font color="#9aa1b5" size="8.6">David Garcia (DavertBlaze)&nbsp;&nbsp;|&nbsp;&nbsp;'
                  'github.com/DavertBlaze/voiceclean&nbsp;&nbsp;|&nbsp;&nbsp;Python - DSP - Audio ML</font>',
                  ParagraphStyle("hd", leading=19))
    tb = Table([[t]], colWidths=[7.0 * inch])
    tb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), DARK), ("LEFTPADDING", (0, 0), (-1, -1), 14),
                            ("TOPPADDING", (0, 0), (-1, -1), 13), ("BOTTOMPADDING", (0, 0), (-1, -1), 13),
                            ("LINEBELOW", (0, 0), (-1, -1), 3, TEAL)]))
    return tb


def metric_cards():
    items = [("+5.6 dB", "mean SI-SDR gain vs. clean reference (4 noises, -5..10 dB); tuned baseline +4.9"),
             ("0 wrong", "confident wrong labels on noisy input (30-10 dB): it abstains when F3/F4 are masked"),
             ("~110x", "faster than real time at 16 kHz (~45x at 44.1 kHz), 1 CPU, pure NumPy/SciPy"),
             (f"{n_tests} tests", f"headless pytest + CI; installable {loc:,}-line package")]
    row = [[Paragraph(v, big), Paragraph(d, cell)] for v, d in items]
    cells = [[Table([[a], [b]], colWidths=[1.62 * inch]) for a, b in row]]
    for t in cells[0]:
        t.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 5),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 5), ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                               ("LINEABOVE", (0, 0), (-1, 0), 2, TEAL)]))
    outer = Table(cells, colWidths=[1.75 * inch] * 4)
    outer.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    return outer


def img(name, width):
    from reportlab.lib.utils import ImageReader
    w, h = ImageReader(str(IMG / name)).getSize()
    return Image(str(IMG / name), width=width, height=width * h / w)


def page_deco(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.6)
    canvas.setFillColor(MUTED)
    canvas.drawString(0.75 * inch, 0.45 * inch, "VoiceClean Pro (alpha) - Technical Brief - David Garcia")
    canvas.drawRightString(letter[0] - 0.75 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build():
    doc = BaseDocTemplate(str(OUT), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                          topMargin=0.55 * inch, bottomMargin=0.7 * inch,
                          title="VoiceClean Pro - Technical Brief", author="David Garcia (DavertBlaze)",
                          subject="Noise reduction and voice analysis (alpha)")
    doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width,
                                                              doc.height, id="f", leftPadding=0, rightPadding=0,
                                                              topPadding=0, bottomPadding=0)],
                                       onPage=page_deco)])
    s = [header(), Spacer(1, 9)]
    s.append(Paragraph(
        "<b>VoiceClean Pro</b> is a desktop and command-line studio for speech noise reduction and voice analysis, "
        "written in pure Python (NumPy / SciPy). It removes background noise with a decision-directed Wiener or "
        "MMSE-LSA spectral estimator, and characterises the speaker - pitch, formants, vocal-tract length and "
        "phonation register - live from a microphone or offline. I built it end-to-end: DSP algorithms, a "
        "real-time analyser, a Tk/Matplotlib interface, a CLI, automated tests and CI.", body))
    s += [Spacer(1, 8), metric_cards(),
          Paragraph('<font size="7.6" color="#5b6275">Measured on synthetic speech (source-filter model, Peterson &amp; Barney '
                    'formants) with a reproducible harness; real-corpus STOI / PESQ runs are the next milestone.</font>', small)]

    s.append(Paragraph("Engineering problem: male falsetto was classified as female", h2))
    s.append(Paragraph(
        "The original analyser decided mainly on fundamental frequency (F0). In falsetto a man reaches 300-500 Hz - "
        "inside the typical female range - so he was labelled female. Pitch is a behaviour; vocal-tract length is "
        "anatomy and does not change with register. The redesigned classifier therefore uses the tract first and "
        "pitch second, and reports <i>MALE (falsetto)</i> when a long tract coincides with a high F0.", body))
    s.append(Spacer(1, 4))
    s.append(img("falsetto_fix.png", 3.0 * inch))
    s.append(Paragraph("Synthetic speakers: pitch alone (red line) cannot separate male falsetto from female speech; "
                       "the vocal-tract index (green line) separates all three groups.", small))

    s.append(KeepTogether([Paragraph("System design", h2), img("pipeline.png", 5.6 * inch)]))

    s.append(Paragraph("Technical highlights", h2))
    for t in [
        "<b>Denoiser</b> - STFT (Hann, ~32 ms window adapted to the sample rate, 75 % overlap); smoothed "
        "sliding-minimum noise PSD with bias compensation (a simplification of Martin's method); "
        "Ephraim-Malah decision-directed a-priori SNR; Wiener or MMSE-LSA gain; 2-D gain smoothing to suppress "
        "musical noise; \"play noise only\" to audit what was removed.",
        "<b>Pitch-independent formants</b> - plain LPC locks onto harmonics when F0 is high. I fit the all-pole model "
        "to a cepstrally smoothed spectrum whose lifter cut-off follows the pitch period.",
        "<b>Data-driven design choice</b> - measuring each formant per vowel showed F1/F2 swing by up to 50 % with the "
        "vowel while F4 varies by under 3 %, so the vocal-tract index uses F3/F4 only.",
        "<b>YIN pitch tracker</b> (60-700 Hz, parabolic refinement); H1-H2 tilt as supporting evidence for falsetto. "
        "<b>Real-time analyser</b>: audio-callback thread + lock-protected ring buffer, 120 ms refresh, 3.5 s median smoothing.",
    ]:
        s.append(B(t))

    s.append(Paragraph("What benchmarking my own code found", h2))
    s.append(img("robustness.png", 6.7 * inch))
    for t in [
        "<b>Sample-rate bug</b> - a fixed 2048-sample FFT is a 256 ms window at 8 kHz: +0.8 dB instead of +5.8 dB "
        "SI-SDR. The window is now ~32 ms at any rate (regression-tested at 8 / 16 / 44.1 kHz).",
        "<b>Overconfident under noise</b> - 27/27 on clean synthetic voices, but noise buries F3/F4 and the "
        "classifier answered wrongly. It now measures per-band SNR, degrades F4 &rarr; F3 &rarr; pitch, and never "
        "asserts FEMALE from pitch alone.",
        "<b>Honest baseline</b> - against a tuned spectral-subtraction baseline VoiceClean wins on coloured and "
        "non-stationary noise (+9.1 vs +7.0 dB pink, +2.8 vs +0.9 dB amplitude-modulated), ties or loses on white "
        "noise and segmental SNR, and no method helps on babble. Also fixed: a 15 dB start-up artefact in "
        "the noise tracker, crashes on short input, output level following noise peaks.",
    ]:
        s.append(B(t))

    s.append(Paragraph("Engineering practices", h2))
    for t in [
        f"GUI-independent DSP core; {n_tests} headless pytest tests (one regression test per fixed defect), built-in "
        "<font face='Courier'>selftest</font>, GitHub Actions CI (Python 3.10-3.12); installable "
        "<font face='Courier'>src/</font> package with a <font face='Courier'>voiceclean</font> CLI.",
        "Reproducible benchmarks (SI-SDR, segmental SNR, optional STOI / PESQ) and an honest README: alpha status, "
        "synthetic-only validation, scope and ethical limits stated up front.",
    ]:
        s.append(B(t))

    s.append(KeepTogether([
        Paragraph("Stack and skills demonstrated", h2),
        Paragraph("<b>Languages / libraries:</b> Python, NumPy, SciPy (signal, linalg, ndimage, special), Matplotlib, "
                  "Tkinter, soundfile, sounddevice, pytest, GitHub Actions.", body),
        Spacer(1, 3),
        Paragraph("<b>DSP / audio:</b> STFT analysis-synthesis, spectral noise estimation, MMSE speech enhancement, "
                  "LPC and cepstral analysis, pitch tracking, formant estimation, real-time audio streaming, "
                  "objective audio metrics (SI-SDR, segSNR, STOI, PESQ), benchmark design.", body),
        Paragraph("Roadmap: PESQ / STOI on real corpora - causal / streaming denoiser - noise-profile capture - "
                  "chunked processing - packaged releases.", ParagraphStyle("rm", parent=small, spaceBefore=6)),
    ]))
    doc.build(s)
    print("written", OUT)


if __name__ == "__main__":
    build()
