"""Build the two-page project report from the published study summary. Requires reportlab."""
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

root = Path(__file__).resolve().parents[2]
summary = (root / "reports/SELF_COLLECTED_RESULTS.md").read_text("utf8")
scores = [[v.strip() for v in line.strip('|').split('|')]
          for line in summary.splitlines() if line.startswith('| A') and '→' not in line and '−' not in line]
assert len(scores) == 5 and all(len(r) == 10 for r in scores)
w, h = A4
pdf = Canvas(str(root/'docs/PROJECT_REPORT.pdf'), pagesize=A4, invariant=True)
pdf.setTitle('Urdu-English Education Voice Assistant')
pdf.setAuthor('')
dark, green, grey, pale, line = '#102D38', '#006D61', '#415963', '#E6F4F0', '#CAD9D9'
left, right = 40, w-40


def rect(x, y, width, height, color):
    pdf.setFillColor(HexColor(color))
    pdf.rect(x, h-y-height, width, height, fill=1, stroke=0)


def text(x, y, value, size=10, color=dark, bold=False, align=False):
    font = 'Helvetica-Bold' if bold else 'Helvetica'
    pdf.setFont(font, size)
    pdf.setFillColor(HexColor(color))
    length = pdf.stringWidth(value, font, size)
    assert x-length >= 0 if align else x+length <= w-30, value
    (pdf.drawRightString if align else pdf.drawString)(x, h-y, value)


def para(y, value, limit, x=left, width=515, size=10.5, leading=14):
    for row in simpleSplit(value, 'Helvetica', size, width):
        assert y <= limit, row
        text(x, y, row, size, grey)
        y += leading


def heading(y, value):
    text(left, y, value, 14, dark, True)


def page(n, title, subtitle):
    rect(0, 0, w, 6, green)
    text(left, 36, 'DEEP LEARNING    /    SEMESTER PROJECT', 9, green, True)
    text(right, 36, '21 DECEMBER 2026', 9, grey, True, True)
    text(left, 77, title, 25, dark, True)
    text(left, 100, subtitle, 11, grey)
    rect(left, 794, right-left, 0.7, line)
    text(left, 813, 'Urdu-English Education Voice Assistant     /     Research report', 9, grey)
    text(right, 813, f'{n}   /   2', 9, green, True, True)


def table(y, cols, rows, highlights=()):
    for i, row in enumerate(rows):
        top = y + i*23
        rect(left, top, right-left, 23, dark if not i else ('#F0F5F5' if i%2 else '#FFFFFF'))
        for j, (x, value) in enumerate(zip(cols, row)):
            hot = (i,j) in highlights
            if hot:
                rect(x-43, top+3, 48, 17, pale)
            text(x, top+15, value, 9.5, '#FFFFFF' if not i else green if hot else dark,
                 not i or hot or j == 0, j != 0)
    rect(left, y+23*len(rows), right-left, .6, line)


page(1, 'Urdu-English Education Voice Assistant',
     'A spoken university admissions assistant for students who switch between Urdu and English.')
heading(135, 'Research questions')
para(156, 'Can domain-specific training help Whisper recognize both languages within a sentence? '
     'Does audio augmentation help? Can retrieved university guidance improve the factual accuracy of spoken answers?', 190)
heading(217, 'How the assistant answers a question')
for i, (a,b) in enumerate([('01   Capture','16 kHz microphone'),('02   Detect','Silero VAD'),
                           ('03   Transcribe','Whisper ASR'),('04   Retrieve','Multilingual E5'),('05   Respond','Qwen2.5 + Piper')]):
    x = 40+i*104
    rect(x, 231, 99, 49, pale)
    text(x+7, 250, a, 9.3, green, True)
    text(x+7, 267, b, 9, dark)
para(302, 'The browser or LiveKit client captures speech. Once the speaker pauses, Whisper transcribes the turn. '
     'The retriever selects up to three of 28 passages from university and UCAS sources. The language model uses '
     'six turns of context, cites supporting passages and can decline unsupported questions. Piper reads the reply aloud.', 350)
heading(382, 'Self-collected dataset')
para(403, 'Volunteers read questions, statements and corrections about entry requirements, programmes, funding and applications. '
     'The study retained 3,497 recordings from 42 registered speaker IDs, totalling 4 hours and 37 minutes of audio.', 439)
table(452, [49,210,282,344,407,479,545], [
    ['Split','Speaker IDs','Recordings','Urdu','English','Mixed','Minutes'],
    ['Training','28','2,500','615','628','1,257','195.2'],
    ['Validation','7','478','118','120','240','38.5'],
    ['Held-out test','7','519','130','135','254','42.9'],
    ['Total','42','3,497','863','883','1,751','276.7']])
para(584, 'Speaker IDs, audio hashes and normalized transcripts did not overlap between the test set and the other splits. '
     'A volunteer could have registered more than once. Totals use unrounded durations.', 617, size=9.6)
heading(639, 'Why collect local speech?')
para(660, 'On 946 public FLEURS test clips, fine-tuning Whisper Small reduced word error rate (WER) from 45.49% '
     'to 15.60%. FLEURS contains separate Urdu and US English recordings. In a later pilot with one speaker, '
     'all three systems missed the Latin script on all four bilingual prompts. This motivated the local study.', 712)
para(739, 'On the 478 local validation clips, adapting Whisper Medium reduced mixed-language WER from 79.59% '
     'to 7.48% for the clean run. The local test set was reserved for the selected checkpoints.', 772)
pdf.showPage()

page(2, 'Speech recognition results',
     'Five models transcribed the same 519 held-out recordings containing 6,055 reference words.')
rect(left, 119, right-left, 61, pale)
for i,(metric,label) in enumerate([('6.62%','A5   /   Lowest overall WER'),('6.57%','A7   /   Lowest mixed WER'),
                                   ('3.21%','A7   /   Lowest character error')]):
    x=left+13+i*170
    text(x, 147, metric, 20, green, True)
    text(x, 166, label, 9.2, dark, True)
heading(211, 'Performance on the self-collected test set')
para(230, 'All error rates are percentages. Lower is better. The three language columns show word error rate. '
     'CER measures character error rate. The step is the checkpoint selected on validation data.', 252, size=10)
labels=['A3    Small, full','A4    Small, FLEURS then full','A3-LoRA    Small','A5    Medium, LoRA','A7    Medium, LoRA + augmentation']
table(263,[49,286,340,386,439,495,545],
      [['Training path','Step','Mixed','Urdu','English','WER','CER']]+
      [[label]+r[2:8] for label,r in zip(labels,scores)],[(4,3),(4,4),(4,5),(5,2),(5,6)])
para(419,'Each run used three epochs, automatic language detection and greedy decoding. We selected the lowest mixed-language '
     'validation WER, breaking ties by macro WER and then earlier step. LoRA updates low-rank adapters while keeping the base weights fixed.', 452, size=9.8)
heading(482,'What the comparisons show')
for y,title,body in [
    (504,'Augmentation','A7 made seven fewer mixed-language word errors than A5, but 13 more overall. The mixed WER difference was -0.23 percentage points (95% speaker bootstrap interval -0.93 to +0.25). The evidence for a benefit is inconclusive.'),
    (555,'Small models','Full tuning beat Small LoRA by 5.28 percentage points overall. Learning rates and precision also differed. Starting from FLEURS improved Urdu WER by 2.04 points but increased English WER by 0.40 points.'),
    (606,'Generalization','Seven speaker IDs contributed between 1 and 148 test clips each. Of the 519 clips, 305 received bulk approval. Independent transcript checks, spontaneous calls and controlled noise tests remain priorities.')]:
    text(40,y,title,10,green,True)
    para(y,body,y+39,x=144,width=411,size=9.8,leading=12.5)
heading(671,'Answer quality and response time')
para(692,'Across 50 held-out questions, retrieval raised expected-fact recall from 41.43% to 70.00% and correct refusals '
     'from 33.33% to 66.67%. These automatic scores still need human review. With the earlier Small model, median '
     'time from end of synthetic input to a complete synthesized reply was 5.19 seconds, excluding playback.', 744, size=10)
text(left,767,'Evidence     reports/SELF_COLLECTED_RESULTS.md    /    reports/FINAL_RESULTS.md',8.8,grey)
text(left,781,'Scope         Desktop results only. The intermediate Medium FLEURS run stopped at step 1,320 of 1,764.',8.8,grey)
pdf.showPage()
pdf.save()
