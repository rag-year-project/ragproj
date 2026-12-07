"""Пересобирает вопросы Ярина в формат общего «Банка вопросов» команды."""
import sys, re, openpyxl
from openpyxl.styles import Font, Alignment, PatternFill

src, out, start_id = sys.argv[1], sys.argv[2], int(sys.argv[3])
TYPE = {'текст': 'Text', 'таблица': 'Table', 'картинка-схема': 'Image',
        'комбинация': 'Mixed', 'нет ответа': 'Unanswerable'}

ws = openpyxl.load_workbook(src, data_only=True)['Проверено']
rows = list(ws.iter_rows(values_only=True))
head = rows[0]
data = [dict(zip(head, r)) for r in rows[1:] if r[0]]

def man_id(yar):                         # YAR-02 -> MAN-73
    return f"MAN-{int(yar.split('-')[1]) + 71}"

def pages_txt(p):
    p = str(p or '').strip()
    if p in ('', '—', '-', 'None'):
        return None
    return p.replace('-', '–')            # 68-69 -> 68–69, как у команды

out_rows, problems = [], []
for i, d in enumerate(data):
    t = TYPE.get(d['answer_type'])
    if t is None:
        problems.append(f"{d['qid']}: неизвестный тип {d['answer_type']!r}")
    if d['question_source'] == 'свой':
        source = 'Свой вопрос'
    else:
        source = d['source_url'] or ''
        if not source:
            problems.append(f"{d['qid']}: реальный вопрос без ссылки")
    p = pages_txt(d['pages'])
    head_part = f"{man_id(d['doc_id'])}, стр. PDF {p}, {t}" if p else f"{man_id(d['doc_id'])}, {t}"
    answer = f"{head_part}. {str(d['answer_draft']).strip()}"
    out_rows.append([str(start_id + i), str(d['question']).strip(), source, answer, 'Ярин', d['qid'], d['doc_id']])

wb = openpyxl.Workbook()
sh = wb.active; sh.title = 'В банк'
sh.append(['question_id', 'question', 'source', 'answer', 'author'])
for r in out_rows:
    sh.append(r[:5])
for c in sh[1]:
    c.font = Font(bold=True); c.fill = PatternFill('solid', fgColor='DDEBF7')
for col, w in zip('ABCDE', (12, 60, 40, 90, 10)):
    sh.column_dimensions[col].width = w
for row in sh.iter_rows(min_row=2):
    for c in row:
        c.alignment = Alignment(wrap_text=True, vertical='top')

m = wb.create_sheet('Сверка')                # не вставлять в банк: для самопроверки
m.append(['question_id', 'мой qid', 'мой doc_id', 'MAN'])
for r in out_rows:
    m.append([r[0], r[5], r[6], r[3].split(',')[0]])
wb.save(out)

print('строк:', len(out_rows), '| id', out_rows[0][0], '…', out_rows[-1][0])
print('проблемы:', problems or 'нет')
