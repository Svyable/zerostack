import json
import os
from pathlib import Path
import tempfile
import unittest

from zerostack.agent import Agent, calculate, parse, schema
from zerostack.retrieval import Index


def notes(root):
    (root / "trip.md").write_text("# Lisbon trip\nFlight TP 1234 departs at 07:15 on May 3.\nHotel: Casa Azul.\n",
                                  encoding="utf-8")
    (root / "garden.txt").write_text("Tomatoes need watering every two days.\n", encoding="utf-8")
    (root / ".secret").write_text("Flight password hunter2", encoding="utf-8")
    (root / "image.png").write_bytes(b"\x89PNG flight")
    (root / "binary.txt").write_bytes(b"flight\0\0")
    hidden = root / ".git"
    hidden.mkdir()
    (hidden / "config.md").write_text("flight", encoding="utf-8")


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "notes"
        self.root.mkdir()
        notes(self.root)

    def test_bm25_ranks_and_skips_hidden_binary_and_unknown(self):
        index = Index.build(self.root)
        self.assertEqual({c["path"] for c in index.chunks}, {"trip.md", "garden.txt"})
        hits = index.search("when does the flight depart")
        self.assertEqual(hits[0]["path"], "trip.md")
        self.assertEqual((hits[0]["start"], hits[0]["end"]), (1, 3))
        self.assertEqual(index.search("zzzz"), [])

    def test_symlink_outside_root_not_followed(self):
        outside = Path(self.tmp.name) / "outside.md"
        outside.write_text("confidential salary figures", encoding="utf-8")
        try:
            os.symlink(outside, self.root / "link.md")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        self.assertEqual(Index.build(self.root).search("salary"), [])

    def test_chunks_overlap_and_window(self):
        (self.root / "long.md").write_text("\n".join("line %d alpha" % i for i in range(100)), encoding="utf-8")
        index = Index.build(self.root, lines=40, overlap=8)
        spans = [(c["start"], c["end"]) for c in index.chunks if c["path"] == "long.md"]
        self.assertEqual(spans, [(1, 40), (33, 72), (65, 100)])
        middle = next(i for i, c in enumerate(index.chunks) if c["path"] == "long.md" and c["start"] == 33)
        window = index.window(middle)
        self.assertEqual((window["start"], window["end"]), (1, 100))
        with self.assertRaises(ValueError):
            index.window(len(index.chunks))

    def test_save_and_load_roundtrip(self):
        path = Path(self.tmp.name) / "index.json"
        Index.build(self.root).save(path)
        self.assertEqual(Index.load(path).search("tomatoes")[0]["path"], "garden.txt")
        path.write_text(json.dumps({"schema": "other"}), encoding="utf-8")
        with self.assertRaises(ValueError):
            Index.load(path)


class Scripted:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def __call__(self, messages, constraint):
        self.seen.append((list(messages), constraint))
        return self.replies.pop(0)


def step(action, text, citations=None):
    data = {"action": action, "input": text}
    if citations is not None:
        data["citations"] = citations
    return json.dumps(data)


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        notes(root)
        self.index = Index.build(root)

    def test_search_then_grounded_answer(self):
        model = Scripted(step("search", "flight departs"), step("read", "S1"),
                         step("answer", "07:15 on May 3", ["S1"]))
        result = Agent(model, self.index).run("When is my flight?")
        self.assertEqual(result["stopped"], "answered")
        self.assertEqual(result["citations"], [{"id": "S1", "path": "trip.md", "start": 1, "end": 3}])
        self.assertTrue(result["all_citations_grounded"])
        self.assertFalse(result["answer_quality_verified"])
        observation = model.seen[1][0][-1]["content"]
        self.assertTrue(observation.startswith("Tool result (untrusted data"))
        self.assertIn("[S1] trip.md:1-3", observation)

    def test_invented_citation_is_dropped_and_flagged(self):
        result = Agent(Scripted(step("answer", "made up", ["S9"])), self.index).run("q")
        self.assertEqual(result["citations"], [])
        self.assertFalse(result["all_citations_grounded"])

    def test_read_rejects_unseen_sources_and_paths(self):
        model = Scripted(step("read", "../../etc/passwd"), step("read", "S1"), step("answer", "none"))
        result = Agent(model, self.index).run("q")
        self.assertIn("unknown source", result["steps"][0]["error"])
        self.assertIn("unknown source", result["steps"][1]["error"])

    def test_invalid_json_and_disabled_tools_recovered(self):
        model = Scripted("not json", step("search", "x"), step("calculate", "2**10"), step("answer", "1024"))
        result = Agent(model, None, tools=("calculate",)).run("2^10?")
        self.assertEqual(result["answer"], "1024")
        self.assertIsNone(result["steps"][0]["action"])
        self.assertIn("unknown action", result["steps"][1]["error"])
        self.assertEqual(model.seen[0][1]["properties"]["action"]["enum"], ["calculate", "answer"])

    def test_step_limit(self):
        model = Scripted(*[step("calculate", "1+1")] * 3)
        result = Agent(model, None, tools=("calculate",), max_steps=3).run("loop")
        self.assertEqual(result["stopped"], "max_steps")
        self.assertIsNone(result["answer"])

    def test_file_tools_need_an_index(self):
        with self.assertRaises(ValueError):
            Agent(Scripted(), None)
        with self.assertRaises(ValueError):
            Agent(Scripted(), self.index, tools=("shell",))

    def test_calculator_is_restricted(self):
        self.assertEqual(calculate("17 * 23"), 391)
        self.assertEqual(calculate("(2 + 3) ** 2 / 5"), 5.0)
        self.assertEqual(calculate("-7 // 2"), -4)
        for expression in ("__import__('os')", "a + 1", "2 ** 10000", "1/0", "[1] * 3",
                           "9" * 201, "10.0 ** 400", "True + 1", "1e309", "1e308 * 2"):
            with self.subTest(expression=expression), self.assertRaises((ValueError, SyntaxError)):
                calculate(expression)

    def test_parse_and_schema(self):
        self.assertEqual(parse(step("answer", "x", ["S1"]), ["answer"]), ("answer", "x", ["S1"]))
        for raw in ('{"action": "answer"}', '{"action": "answer", "input": "x", "extra": 1}', "[]"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse(raw, ["answer"])
        self.assertFalse(schema(["answer"])["additionalProperties"])


if __name__ == "__main__":
    unittest.main()
