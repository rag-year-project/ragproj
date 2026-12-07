"""
analyze_pdfs.py — автоматическая проверка PDF-инструкций для корпуса.

Что делает для каждого PDF в папке:
  1. sha1 файла (отпечаток для поиска дубликатов);
  2. число страниц, символов, символов на страницу;
  3. язык КАЖДОЙ страницы (по буквам) -> диапазоны русских страниц;
  4. тип PDF: текстовый / скан / скан с OCR-слоем;
  5. визуальные признаки на русских страницах: картинки, векторная графика, таблицы;
  6. коды моделей, которые встречаются в русском тексте (кандидаты в models_covered).

Запуск:  python scripts/analyze_pdfs.py data/raw data/meta/yar_pdf_stats.json
"""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf

# Буквы, которые есть только в одном из кириллических языков
MARKERS = {
    "ru": set("ыэё"),
    "uk": set("іїєґ"),
    "kk": set("әғқңөұүһ"),
    "sr": set("ђћџљњј"),
}


def page_language(text: str) -> str:
    """Грубо определяет язык страницы по буквам."""
    low = text.lower()
    cyr = sum(1 for ch in low if "а" <= ch <= "я" or ch in "ёіїєґәғқңөұүһђћџљњј")
    lat = sum(1 for ch in low if "a" <= ch <= "z")
    other = sum(1 for ch in low if "֐" <= ch <= "ۿ" or "฀" <= ch <= "๿"
                or "぀" <= ch <= "鿿" or "Ͱ" <= ch <= "Ͽ")
    if max(cyr, lat, other) < 30:
        return "none"                      # почти нет текста (картинка, пустая страница)
    if other > cyr and other > lat:
        return "other"                     # арабский, иврит, тайский, китайский, греческий
    if lat >= cyr:
        return "latin"                     # английский, немецкий и т.д. — не различаем
    counts = Counter(ch for ch in low if any(ch in s for s in MARKERS.values()))
    score = {lang: sum(counts[ch] for ch in letters) for lang, letters in MARKERS.items()}
    if score["kk"] >= 3 and score["kk"] > score["ru"]:
        return "kk"
    if score["uk"] >= 3 and score["uk"] > score["ru"]:
        return "uk"
    if score["sr"] >= 3 and score["sr"] > score["ru"]:
        return "sr"
    if score["ru"] >= 2:
        return "ru"
    return "cyr?"                          # кириллица, но язык не ясен (болгарский и др.)


def ranges(pages: list[int]) -> str:
    """[3,4,5,9,10] -> '3-5, 9-10' (номера страниц с 1, как в просмотрщике PDF)."""
    if not pages:
        return ""
    out, start, prev = [], pages[0], pages[0]
    for p in pages[1:]:
        if p != prev + 1:
            out.append(f"{start}-{prev}" if start != prev else f"{start}")
            start = p
        prev = p
    out.append(f"{start}-{prev}" if start != prev else f"{start}")
    return ", ".join(out)


MODEL_RE = re.compile(r"\b(?:[A-Z]{1,6}[- /]?\d{2,5}[A-Z0-9/\-_+]*|[A-Z]\d{1,2}\+?)\b")


def analyze(path: Path) -> dict:
    data = path.read_bytes()
    doc = pymupdf.open(path)
    langs, chars_total, scan_pages, ocr_pages = [], 0, 0, 0
    ru_pages, ru_text = [], []
    vis = Counter()
    for i, page in enumerate(doc):
        text = page.get_text()
        n = len(text.strip())
        chars_total += n
        lang = page_language(text)
        langs.append(lang)

        # Скан = одна картинка почти на всю страницу
        page_area = page.rect.width * page.rect.height
        big_image = False
        for img in page.get_images():
            for r in page.get_image_rects(img[0]):
                if r.width * r.height > 0.85 * page_area:
                    big_image = True
        if big_image and n < 30:
            scan_pages += 1
        elif big_image and n >= 30:
            ocr_pages += 1

        if lang == "ru":
            ru_pages.append(i + 1)
            ru_text.append(text)
            if page.get_images():
                vis["картинки"] += 1
            if sum(len(d["items"]) for d in page.get_drawings()) > 40:
                vis["векторная графика"] += 1
            try:
                if page.find_tables().tables:
                    vis["таблицы"] += 1
            except Exception:
                pass

    pages = doc.page_count
    if scan_pages > 0.5 * pages:
        pdf_type = "скан"
    elif ocr_pages > 0.5 * pages:
        pdf_type = "скан с OCR"
    else:
        pdf_type = "текстовый"

    ru_all = "\n".join(ru_text)
    low = ru_all.lower()
    hints = []
    if re.search(r"код[а-я]* ошиб|ошибк[аи]\s*[«\"]?[EeЕе]\d|неисправност", low):
        hints.append("коды ошибок/неисправности")
    if re.search(r"установк|монтаж|подключени", low):
        hints.append("установка/подключение")
    if re.search(r"рис\.|рисун", low):
        hints.append("рисунки с подписями")
    if re.search(r"очистк|чистк|уход", low):
        hints.append("уход/чистка")

    models = Counter(m.strip() for m in MODEL_RE.findall(ru_all))
    return {
        "file": path.name,
        "sha1": hashlib.sha1(data).hexdigest(),
        "size_kb": round(len(data) / 1024),
        "pages": pages,
        "chars": chars_total,
        "avg": round(chars_total / pages, 1) if pages else 0,
        "pdf_type": pdf_type,
        "lang_counts": dict(Counter(langs)),
        "ru_pages": ranges(ru_pages),
        "ru_pages_n": len(ru_pages),
        "ru_chars": len(ru_all.strip()),
        "visual_counts": dict(vis),
        "topic_hints": hints,
        "model_codes": [m for m, _ in models.most_common(12)],
    }


if __name__ == "__main__":
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    results = [analyze(p) for p in sorted(folder.glob("*.pdf"))]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in results:
        print(f"{r['file']:<40} стр={r['pages']:>3}  RU={r['ru_pages_n']:>3} ({r['ru_pages']})  "
              f"тип={r['pdf_type']}  языки={r['lang_counts']}")
