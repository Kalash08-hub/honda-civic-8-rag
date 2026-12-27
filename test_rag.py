import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from ask import answer, search
from build_index import check_index, embed, read_corpus
from experiment import CASES, PDF


class Tests(unittest.TestCase):
    def test_corpus(self):
        rows = read_corpus()
        self.assertEqual(len(rows), 70)
        self.assertEqual(len({r['text'] for r in rows}), len(rows))
        for row in rows:
            self.assertIn(PDF + "#page=", row["source"])
            self.assertNotIn("CR1616", row["text"])
        self.assertIn("наружное освещение", rows[0]["text"])
        self.assertIn("Мигающий индикатор", rows[2]["text"])
        self.assertIn("индикатор VSA мигает", rows[50]["text"])
        self.assertEqual(len(CASES), 4)

    def test_order(self):
        client = Mock()
        items = [SimpleNamespace(index=1, embedding=[2]), SimpleNamespace(index=0, embedding=[1])]
        client.embeddings.create.return_value.data = items
        self.assertEqual(embed(client, ["F07", "F12"]), [[1], [2]])
        client.embeddings.create.return_value.data = items[:1]
        with self.assertRaises(ValueError):
            embed(client, ["F07", "F12"])

    def test_search(self):
        client = Mock()
        client.embeddings.create.return_value.data = [SimpleNamespace(index=0, embedding=[1, 0])]
        index = [{"id": i, "embedding": v} for i, v in enumerate([[1, .02], [1, .01], [-1, 0], [0, 1]])]
        top = search(client, index, "Вопрос")[:3]
        self.assertEqual([r["id"] for s, r in top], [1, 0, 3])

    def test_validation(self):
        row = read_corpus()[0]
        for vector in [[0, 0], [float("nan")], []]:
            with self.assertRaises(ValueError):
                check_index([row], [dict(row, embedding=vector)])

    def test_calls(self):
        client = Mock()
        client.responses.create.return_value = SimpleNamespace(output_text="Ответ", status="completed", usage=None)
        answer(client, "Текст и вопрос")
        answer(client, "Вопрос")
        a, b = [call.kwargs.copy() for call in client.responses.create.call_args_list]
        self.assertNotEqual(a.pop("input"), b.pop("input"))
        self.assertEqual(a, b)
        self.assertNotIn("previous_response_id", b)

    def test_comparison(self):
        import io
        from contextlib import redirect_stdout
        from ask import compare
        client = Mock()
        client.responses.create.return_value = SimpleNamespace(output_text="Ответ", status="completed", usage=None)
        top = [(1.0, r) for r in read_corpus()[:3]]
        with redirect_stdout(io.StringIO()):
            compare(client, "Что означает VSA?", top)
        first, second = client.responses.create.call_args_list
        self.assertEqual(second.kwargs["input"], "Что означает VSA?")
        for _, row in top:
            self.assertIn("[" + row["id"] + "] " + row["text"], first.kwargs["input"])
        self.assertNotIn("previous_response_id", second.kwargs)

    def test_changed_index(self):
        rows = read_corpus()[:2]
        index = [dict(r, embedding=[1, 0]) for r in rows]
        self.assertEqual(check_index(rows, index), 2)
        index[1]["embedding"] = [1]
        with self.assertRaises(ValueError):
            check_index(rows, index)
        index[1]["text"] = "Другой текст"
        with self.assertRaises(ValueError):
            check_index(rows, index)
