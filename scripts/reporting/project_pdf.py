"""Build the final two-page report on Windows with ReportLab and Segoe UI."""
from pathlib import Path
import os
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

root = Path(__file__).resolve().parents[2]
summary = (root/'reports/SELF_COLLECTED_RESULTS.md').read_text('utf8')
scores = [[v.strip() for v in line.strip('|').split('|')]
          for line in summary.splitlines() if line.startswith('| A') and '→' not in line and '−' not in line]
assert [r[0] for r in scores] == ['A3','A4','A3-LoRA','A5','A7']
fonts = Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
for key, file in [('R','segoeui'),('B','segoeuib'),('S','seguisb'),('M','consola')]:
    pdfmetrics.registerFont(TTFont(key,str(fonts/(file+'.ttf'))))
w,h = A4
c = Canvas(str(root/'docs/PROJECT_REPORT.pdf'),pagesize=A4,invariant=True)
c.setTitle('Urdu-English Education Voice Assistant | Final Report')
c.setAuthor('')


def text(x,y,s,size=10,font='R',align='left'):
    c.setFont(font,size)
    fn={'left':c.drawString,'right':c.drawRightString,'center':c.drawCentredString}[align]
    fn(x,h-y,s)


def rule(y,x=40,width=515,weight=.6):
    c.setLineWidth(weight)
    c.line(x,h-y,x+width,h-y)


def title(y,s,x=40,width=515):
    text(x,y,s,11.5,'B')
    rule(y+5,x,width,1)


def para(y,s,x=40,width=515,size=10,leading=14,font='R'):
    for row in simpleSplit(s,font,size,width):
        text(x,y,row,size,font)
        y+=leading
    return y


def bullet(y,s,x=40,width=515,size=10):
    c.circle(x+2.5,h-y+3,1.55,fill=1,stroke=0)
    return para(y,s,x+11,width-12,size,size+3.6)+4


def table(top,widths,rows,x=40,size=9.1,code=False,numeric=False,strong=()):
    rule(top,x,sum(widths),1)
    for i,row in enumerate(rows):
        cells=[]
        for j,(v,width) in enumerate(zip(row,widths)):
            font='B' if not i or (i,j) in strong else 'S' if j==0 else 'M' if code and j==2 else 'R'
            fs=size-.6 if font=='M' else size
            lines=simpleSplit(v,font,fs,width-10)
            assert all(pdfmetrics.stringWidth(s,font,fs)<=width-7 for s in lines),v
            cells.append((lines,font,fs))
        xx=x
        for j,(width,(lines,font,fs)) in enumerate(zip(widths,cells)):
            right=numeric and j>0
            for k,line in enumerate(lines):
                text(xx+width-5 if right else xx+5,top+size+3.5+k*(size+2.8),line,fs,font,'right' if right else 'left')
            xx+=width
        top+=max(len(t) for t,_,_ in cells)*(size+2.8)+7
        rule(top,x,sum(widths),.85 if not i else .32)
    return top


c.setLineWidth(1.15)
c.rect(40,h-115,515,78)
text(55,66,'Urdu-English Education Voice Assistant',18,'B')
text(55,85,'A real-time assistant for university admissions in Urdu, English and mixed speech',10.4)
text(55,102,'Deep Learning semester project  ·  Final report  ·  December 2026',8.7)
title(137,'1. Project idea')
c.setLineWidth(1.5)
c.line(41,h-148,41,h-191)
para(159,'Students in Pakistan often switch languages when discussing entry requirements, fees and scholarships. '
     'We built a voice assistant that transcribes these questions, retrieves relevant university guidance and '
     'speaks a reply with supporting sources.',51,496)
text(40,209,'We investigated two questions.',10,'S')
y=bullet(226,'How well does Whisper recognize bilingual admissions speech after local fine-tuning, and does training with augmented audio reduce errors?')
y=bullet(y,'Does retrieval improve the factual accuracy of answers when the language model and generation settings stay fixed?')
title(y+6,'2. Summary')
y=para(y+27,'On 946 public FLEURS test clips, fine-tuning Whisper Small on FLEURS alone reduced word error rate (WER) '
       'from 45.49% to 15.60%. On our 478 validation recordings, that same FLEURS-only model scored 38.08% WER. '
       'Further training on self-collected speech reduced it to 6.81% on the same validation set. Medium LoRA achieved '
       'the lowest overall WER on the separate 519-recording test set at 6.62%.')
validation_bottom=table(y-1,[218,77,72,74,74],[
    ['Small on 478 validation recordings','Mixed WER','Urdu WER','English WER','Total WER'],
    ['FLEURS only (A1, run 003)','56.56%','27.61%','13.07%','38.08%'],
    ['FLEURS + self-collected data (A4)','7.63%','8.59%','3.41%','6.81%']
],numeric=True,size=8.6)
assert validation_bottom<y+56
y+=60
title(y+8,'3. System pipeline')
y+=23
for i,lines in enumerate([['Microphone','16 kHz audio','from browser','or LiveKit'],['Silero VAD','Detect speech','and pauses'],['Whisper','Transcribe','with automatic','language ID'],['E5 retrieval','Select up to','three relevant','passages'],['LLM','Generate an','answer using','six prior turns'],['Neural TTS','Play speech','in Urdu or','English']]):
    x=40+88.6*i
    c.setLineWidth(.4)
    c.roundRect(x,h-y-51,72,51,4)
    for j,v in enumerate(lines):
        text(x+36,y+12+10.9*j,v,8.8,'S' if not j else 'R','center')
    if i<5:text(x+80,y+30,'→',11,'R','center')
title(y+72,'4. Modules')
bottom=table(y+82,[110,282,123],[
    ['Module','What it does','Main code'],
    ['Speech data','Converts audio to 16 kHz mono PCM16 and checks recording hashes, speaker IDs and split assignments.','training/night_freeze.py'],
    ['Audio augmentation','Changes gain and speaking rate on training clips. Validation and test recordings retain their original audio.','training/augment.py'],
    ['ASR fine-tuning','Updates all Whisper Small weights or trains low-rank adapters (LoRA) on Small and Medium.','training/overnight.py'],
    ['Speech detection','Silero VAD detects turns. Whisper transcribes speech without a forced language hint.','speech.py, voice.py'],
    ['Knowledge base','Stores 28 passages from university and UCAS sources with URLs and retrieval dates.','knowledge/'],
    ['Retrieval and dialogue','Multilingual E5 retrieves evidence. The language model cites sources and can decline unsupported questions.','retrieval.py, dialogue.py'],
    ['Voice interaction','The browser and LiveKit support spoken follow-ups and interruptions. Piper synthesizes the response.','webui.py, speech.py'],
    ['Evaluation','Selects checkpoints on validation speech, then measures word and character errors on held-out recordings.','training/night_final.py']
],code=True,size=9)
print('Page 1 bottom',bottom)
assert bottom<810
c.showPage()
title(56,'5. Features')
for x,items in [(40,[
    'Students can switch between Urdu and English within a sentence.',
    'The assistant cites university guidance and explains when the sources lack an answer.',
    'Conversation history supports follow-up questions without repeating the full request.']),
    (303,[
    'Hands-free calls support pauses and interruptions while the assistant speaks.',
    'The system supports a browser interface, a LiveKit voice agent and a text interface.',
    'Local speech recognition and synthesis let users run the voice pipeline on one GPU.'])]:
    y=79
    for item in items:y=bullet(y,item,x,252,9.55)
    assert y<200
title(201,'6. How the problems were solved')
y=table(211,[116,241,158],[
    ['Problem','Approach','Measured result'],
    ['Urdu transcribed in the wrong script','Fine-tuned Whisper Small on Urdu and English from FLEURS and used automatic language detection.','Urdu WER fell from 111.64% to 29.72% on the public test set.'],
    ['English words lost during language switches','Continued training the FLEURS-only model on bilingual admissions speech. Compared both checkpoints on the same local validation set.','Mixed WER fell from 56.56% to 7.63%. Overall WER fell from 38.08% to 6.81%.'],
    ['Limited training speech','Compared full fine-tuning with LoRA on Whisper Small, using the same local training recordings.','Full tuning scored 8.55% overall WER versus 13.84% for LoRA.'],
    ['Variation in speaking rate and volume','Compared clean and augmented Medium LoRA training. Both runs used the same validation rule.','Augmentation reduced mixed word errors from 206 to 199 but raised total errors from 401 to 414.'],
    ['Unsupported admissions claims','Compared the same language model with and without retrieval on 50 held-out questions.','Expected-fact recall rose from 41.43% to 70.00%. Unverifiable numbers fell from 16% to 2%.']
])
title(y+23,'7. Speech recognition results')
y=para(y+43,'The self-collected dataset contains 3,497 accepted recordings from 42 registered speaker IDs, totalling 276.7 minutes. '
       'Volunteers read 863 Urdu, 883 English and 1,751 mixed-language prompts. We used 2,500 recordings from 28 IDs for '
       'training, 478 from seven IDs for validation and 519 from seven IDs for testing.',size=9.7,leading=13)
y=para(y+5,'Local test results   ·   254 mixed, 130 Urdu and 135 English recordings   ·   Lower error rates are better',size=9.5,font='S')
labels=['A3   Small, full tuning','A4   Small, FLEURS then local tuning','A3-LoRA   Small, adapters','A5   Medium, adapters','A7   Medium, augmented adapters']
y=table(y-2,[197,65,60,66,67,60],[['Model','Mixed WER','Urdu WER','English WER','Total WER','CER']]+
        [[label]+[v+'%' for v in r[3:8]] for label,r in zip(labels,scores)],numeric=True,size=9,
        strong=[(4,2),(4,3),(4,4),(5,1),(5,5)])
y=para(y+15,'We selected the checkpoint with the lowest mixed-language validation WER for each run. WER counts word edits '
       'per reference word and can exceed 100% when a model inserts words. CER measures character error rate.',size=9.3,leading=12.5)
title(y+8,'8. Conclusions and limitations')
a=para(y+28,'Medium LoRA achieved the lowest overall WER. Augmentation produced the lowest mixed WER, but its advantage '
       'was small. The 95% speaker bootstrap interval for the change ranged from -0.93 to +0.25 percentage points.',40,249,9.45,12.7)
b=para(y+28,'The test set covers scripted speech from seven IDs. Repeat registrations are possible, and 305 clips received bulk approval. '
       'The results do not establish performance on spontaneous calls or in noisy rooms.',303,252,9.45,12.7)
print('Page 2 bottom',max(a,b))
assert max(a,b)<814
c.showPage()
c.save()
