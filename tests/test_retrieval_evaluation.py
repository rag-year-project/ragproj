"""Проверки формата бенчмарка и общего прогона на временном корпусе."""

import csv
import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

from yearproj.corpus.corpus_loader import load_corpus
from yearproj.evaluation.retrieval_benchmark import load_benchmark
from yearproj.evaluation.retrieval_evaluation import main, run_evaluation


class RetrievalEvaluationTest(unittest.TestCase):
    """Проверить путь от файлов до отчёта обеих моделей."""

    def setUp(self) -> None:
        """Создать корпус с уникальным токеном вне целевого PDF."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.manifest = root / "manifest.json"
        self.pages = root / "pages.jsonl"
        self.csv = root / "benchmark.csv"
        self.output = root / "result.json"
        self.manifest.write_text(json.dumps([
            {"doc_id": "MAN-1", "pages_count": 2},
            {"doc_id": "MAN-10", "pages_count": 1},
            {"doc_id": "MAN-2", "pages_count": 1},
            {"doc_id": "MAN-3", "pages_count": 1},
        ]), encoding="utf-8")
        pages = [
            ("MAN-1", 1, "панель режим часы"),
            ("MAN-1", 2, "панель фильтр уход"),
            ("MAN-10", 1, "пар пар пар пар"),
            ("MAN-2", 1, "духовка температура"),
            ("MAN-3", 1, "чашка нагрев"),
        ]
        self.pages.write_text("".join(
            json.dumps({"doc_id": doc_id, "page_num": page, "text": text},
                       ensure_ascii=False) + "\n"
            for doc_id, page, text in pages
        ), encoding="utf-8")
        self.corpus = load_corpus(self.manifest, self.pages)

    def write_csv(self, *rows: tuple[str, ...]) -> None:
        """Записать строки с поддержкой запятых и кавычек в вопросах."""
        with self.csv.open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("q_id", "question", "doc_id", "target_page",
                             "target_pages", "annotation_status"))
            writer.writerows(rows)

    def test_preserves_question_hash_and_multigold(self) -> None:
        """Исходный текст, порядок страниц и хеш читаются из одних байтов."""
        question = '  Какой «режим», если панель выключена?  '
        self.write_csv(
            ("q1", question, "MAN-1", "", "[2, 1]", "confirmed"),
            ("q2", "Как включить пар?", "MAN-10", "1", "", ""),
            ("q3", "Есть ли серийный номер?", "MAN-1", "", "", "unanswerable"),
        )
        benchmark = load_benchmark(self.csv, self.corpus.documents)
        first, second, third = benchmark.questions
        self.assertEqual(first.question, question)
        self.assertEqual(first.relevant_pages, (("MAN-1", 2), ("MAN-1", 1)))
        self.assertEqual(second.target_pages, (1,))
        self.assertIsNone(second.relevant_pages)
        self.assertIsNone(third.relevant_pages)
        self.assertEqual(benchmark.sha256, hashlib.sha256(self.csv.read_bytes()).hexdigest())

    def test_rejects_invalid_reference_and_annotation(self) -> None:
        """Ошибки ссылок и несовместимые поля указывают строку CSV."""
        for doc_id, single, multiple, status, expected in (
            ("MAN-01", "1", "", "confirmed", "doc_id"),
            ("MAN-10", "2", "", "confirmed", "от 1 до 1"),
            ("MAN-1", "", "[0]", "confirmed", "от 1 до 2"),
            ("MAN-1", "1", "[1]", "confirmed", "только"),
            ("MAN-1", "", "[true]", "confirmed", "целые"),
            ("MAN-1", "", "[1,1]", "confirmed", "повторяются"),
            ("MAN-1", "", "[", "confirmed", "массивом JSON"),
            ("MAN-1", "", "", "confirmed", "нужны"),
            ("MAN-1", "1", "", "unanswerable", "несовместим"),
            ("MAN-1", "1", "", "drafted", "annotation_status"),
        ):
            with self.subTest(doc_id=doc_id, single=single, multiple=multiple, status=status):
                self.write_csv(("q1", "текст", doc_id, single, multiple, status))
                with self.assertRaisesRegex(ValueError, f"Строка CSV 2: .*{expected}"):
                    load_benchmark(self.csv, self.corpus.documents)

    def test_rejects_duplicate_question_ids_and_invalid_csv(self) -> None:
        """Повторы ID и нарушение структуры CSV вызывают понятные ошибки."""
        row = ("q1", "текст", "MAN-1", "1", "", "confirmed")
        self.write_csv(row, row)
        with self.assertRaisesRegex(ValueError, "Строка CSV 3: Повтор q_id"):
            load_benchmark(self.csv, self.corpus.documents)
        for text, error in (
            ("q_id,question,doc_id,doc_id\n", "уникальные"),
            ('q_id,question,doc_id\n1,"незакрытая кавычка', "Ошибка CSV"),
            ("q_id,question,doc_id\n1,лишнее,MAN-1,слово\n", "Число полей"),
            ("q_id,question,doc_id\n1,неполная\n", "Число полей"),
        ):
            with self.subTest(text=text):
                self.csv.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, error):
                    load_benchmark(self.csv, self.corpus.documents)

    def test_original_template_defaults_to_unverified(self) -> None:
        """Таблица прежнего формата не превращает номера в эталон."""
        self.csv.write_text(
            "q_id,question,doc_id,target_page,question_type,answer\n"
            "1,Как включить пар?,MAN-10,1,text,Черновой ответ\n",
            encoding="utf-8",
        )
        question, = load_benchmark(self.csv, self.corpus.documents).questions
        self.assertEqual(question.target_pages, (1,))
        self.assertEqual(question.annotation_status, "unverified")
        self.assertIsNone(question.relevant_pages)

    def test_technical_run_ignores_gold_even_if_confirmed(self) -> None:
        """Глобальный запуск возвращает совпадение из соседнего PDF."""
        self.write_csv(("q1", "пар", "MAN-1", "1", "", "confirmed"))
        benchmark = load_benchmark(self.csv, self.corpus.documents)
        technical = run_evaluation(self.corpus, self.csv)
        for model in technical["models"].values():
            with self.subTest(model=model["parameters"]):
                self.assertIsNone(model["summary"])
                query, = model["queries"]
                self.assertIsNone(query["metrics"])
                self.assertIsNone(query["relevant_pages"])
                # Золотой doc_id не фильтрует выдачу. Уникальный токен в MAN-10.
                self.assertEqual(query["hits"][0]["doc_id"], "MAN-10")
                self.assertEqual(model["indexed_pages"], 5)
        self.assertEqual(technical["hashes"]["benchmark"], benchmark.sha256)

    def test_paired_metrics_have_hand_calculated_macro_values(self) -> None:
        """Два попадания, полный промах и два пропуска дают ручные средние."""
        self.write_csv(
            ("q1", "панель", "MAN-1", "", "[1,2]", "confirmed"),
            ("q2", "несуществующийлексическийтокен", "MAN-10", "1", "", "confirmed"),
            ("q3", "пар", "MAN-10", "1", "", "unverified"),
            ("q4", "пар", "MAN-10", "", "", "unanswerable"),
        )
        report = run_evaluation(self.corpus, self.csv, score_confirmed=True)
        for model in report["models"].values():
            with self.subTest(model=model["parameters"]):
                rows = model["queries"]
                self.assertEqual(rows[1]["hits"], [])
                self.assertEqual(rows[0]["metrics"]["recall_at_1"], 0.5)
                self.assertEqual(rows[0]["relevant_pages"], (("MAN-1", 1), ("MAN-1", 2)))
                self.assertIsNone(rows[2]["metrics"])
                self.assertIsNone(rows[2]["relevant_pages"])
                self.assertIsNone(rows[3]["metrics"])
                self.assertEqual(model["summary"], {
                    "evaluated_questions": 2, "unjudged_questions": 2,
                    "recall_at_1": 0.25, "recall_at_5": 0.5,
                    "recall_at_10": 0.5, "mrr_at_10": 0.5,
                })

    def test_unverified_only_leaves_scores_undefined(self) -> None:
        """Запуск оценивания с одними кандидатами оставляет среднее пустым."""
        self.write_csv(("q1", "пар", "MAN-10", "1", "", "unverified"))
        result = run_evaluation(self.corpus, self.csv, score_confirmed=True)
        for model in result["models"].values():
            self.assertEqual(model["summary"]["evaluated_questions"], 0)
            self.assertIsNone(model["summary"]["mrr_at_10"])

    def test_rejects_empty_benchmark_and_shallow_cutoff(self) -> None:
        """Пустой CSV и глубина меньше максимального k отклоняются."""
        self.write_csv()
        with self.assertRaisesRegex(ValueError, "не содержит вопросов"):
            run_evaluation(self.corpus, self.csv)
        for invalid in (False, 9, 10.0):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "top_k"):
                    run_evaluation(self.corpus, self.csv, top_k=invalid)

    def test_rejects_reference_outside_current_snapshot(self) -> None:
        """CSV проверяется именно по манифесту переданного снимка."""
        self.write_csv(("q1", "пар", "MAN-10", "2", "", "confirmed"))
        with self.assertRaisesRegex(ValueError, "от 1 до 1"):
            run_evaluation(self.corpus, self.csv, score_confirmed=True)

    def test_cli_writes_json_and_protects_previous_results(self) -> None:
        """JSON сохраняет метаданные, повторный запуск оставляет его целым."""
        self.write_csv(("q1", "пар", "MAN-10", "1", "", ""))
        args = [
            "--manifest", str(self.manifest), "--pages", str(self.pages),
            "--benchmark", str(self.csv), "--output", str(self.output),
            "--corpus-revision", "corpus-revision", "--code-revision", "code-revision",
            "--manifest-sha256", hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
            "--pages-sha256", hashlib.sha256(self.pages.read_bytes()).hexdigest(),
            "--benchmark-sha256", hashlib.sha256(self.csv.read_bytes()).hexdigest(),
        ]
        main(args)
        first_bytes = self.output.read_bytes()
        result = json.loads(first_bytes)
        self.assertEqual(result["corpus_revision"], "corpus-revision")
        self.assertEqual(result["code_revision"], "code-revision")
        self.assertEqual(result["mode"], "global")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main(args)
        self.assertEqual(first_bytes, self.output.read_bytes())

    def test_accepted_csv_with_mismatching_hash_blocks_output(self) -> None:
        """Иное содержимое CSV отклоняется даже при корректном формате."""
        self.write_csv(("q1", "пар", "MAN-10", "1", "", "confirmed"))
        expected = self.corpus.report.sha256 | {
            "benchmark": hashlib.sha256(self.csv.read_bytes()).hexdigest(),
        }
        self.write_csv(("q1", "панель", "MAN-10", "1", "", "confirmed"))
        with self.assertRaisesRegex(ValueError, "SHA-256 benchmark"):
            run_evaluation(self.corpus, self.csv, expected_sha256=expected)

    def test_primary_summary_uses_only_selected_queries(self) -> None:
        """Объединённый прогон сохраняет выдачу и отдельные знаменатели."""
        first = ("q1", "панель", "MAN-1", "", "[1,2]", "confirmed")
        self.write_csv(first)
        primary = self.csv.with_name("primary.csv")
        primary.write_bytes(self.csv.read_bytes())
        self.write_csv(
            first,
            ("q2", "несуществующийлексическийтокен", "MAN-10", "1", "", "confirmed"),
            ("q14", "пар", "MAN-10", "", "", "unverified"),
        )
        paired = run_evaluation(
            self.corpus, self.csv, score_confirmed=True, primary_benchmark_path=primary,
            expected_sha256={"primary": hashlib.sha256(primary.read_bytes()).hexdigest()},
        )
        independent = run_evaluation(self.corpus, primary, score_confirmed=True)
        self.assertEqual(paired["primary_q_ids"], ["q1"])
        self.assertEqual(paired["benchmark_size"], 3)
        for name, model in paired["models"].items():
            with self.subTest(model=name):
                self.assertEqual(model["summary"]["evaluated_questions"], 2)
                self.assertEqual(model["summary"]["unjudged_questions"], 1)
                self.assertEqual(model["summary"]["recall_at_1"], 0.25)
                self.assertEqual(model["primary"]["summary"],
                                 independent["models"][name]["summary"])
                self.assertEqual(model["primary"]["summary"]["recall_at_1"], 0.5)
                self.assertEqual(model["queries"][0]["hits"],
                                 independent["models"][name]["queries"][0]["hits"])

    def test_rejects_diverging_primary_annotation(self) -> None:
        """Совпадения q_id недостаточно при разном тексте или эталоне."""
        self.write_csv(("q1", "панель", "MAN-1", "1", "", "unverified"))
        primary = self.csv.with_name("primary.csv")
        primary.write_bytes(self.csv.read_bytes())
        for query, page, status in (("режим", "1", "unverified"),
                                    ("панель", "2", "unverified"),
                                    ("панель", "1", "confirmed")):
            with self.subTest(query=query, page=page, status=status):
                self.write_csv(("q1", query, "MAN-1", page, "", status))
                with self.assertRaisesRegex(ValueError, "основного набора отличается"):
                    run_evaluation(self.corpus, self.csv, primary_benchmark_path=primary)
