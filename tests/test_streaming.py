import io
import json
import unittest
from unittest.mock import Mock, patch
from zerostack.streaming import parse_stream, stream_request


def event(choices, **extra):
    return b"data: " + json.dumps({"id": "test", "choices": choices, **extra}).encode() + b"\n\n"


def delta(text=None, finish=None, **extra):
    return event([{"index": 0, "delta": {"content": text, **extra}, "finish_reason": finish}])


def usage(count=3):
    return event([], usage={"completion_tokens": count}, timings={"predicted_per_second": 25.0})


def complete():
    return delta("Hel") + delta("lo") + delta(finish="stop") + usage() + b"data: [DONE]\n\n"


class StreamTests(unittest.TestCase):
    def parse(self, content, callback=None, limit=8):
        # Deterministic increasing monotonic time for timing assertions.
        ticks = iter(i / 100 for i in range(1000))
        return parse_stream(io.BytesIO(content), 0, 5, limit, callback, lambda: next(ticks))

    def test_valid_stream_and_timing(self):
        visible = []
        result = self.parse(complete(), visible.append)
        self.assertEqual(visible, ["Hel", "lo"])
        self.assertEqual(result["answer"], "Hello")
        self.assertEqual(result["completion_tokens"], 3)
        self.assertGreater(result["time_to_first_visible_text_seconds"], 0)
        self.assertEqual(result["backend_decode_tokens_per_second"], 25.0)

    def test_truncated_or_missing_usage(self):
        for bad in (complete().split(b"data: [DONE]")[0], delta("x") + delta(finish="stop") + b"data: [DONE]\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.parse(bad)

    def test_invalid_tokens_or_tool_calls(self):
        for count in (0, True, 9):
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.parse(delta("x") + delta(finish="stop") + usage(count) + b"data: [DONE]\n")
        with self.assertRaises(ValueError):
            self.parse(delta("x", tool_calls=[{}]))

    def test_reasoning_not_visible_answer(self):
        result = self.parse(delta(reasoning_content="private reasoning") + complete())
        self.assertEqual(result["answer"], "Hello")

    def test_wrong_identity(self):
        with self.assertRaises(ValueError):
            self.parse(delta("x") + delta("y").replace(b'"test"', b'"different"'))

    def test_oversized_line(self):
        with self.assertRaises(ValueError):
            self.parse(b"data: " + b"x" * (256 * 1024))

    def test_timeout(self):
        with self.assertRaises(TimeoutError):
            parse_stream(io.BytesIO(complete()), 0, 1, 8, clock=lambda: 2)

    def test_redirect_refused(self):
        conn = Mock()
        conn.getresponse.return_value.status = 302
        with patch("zerostack.streaming.http.client.HTTPConnection", return_value=conn) as factory:
            with self.assertRaises(ValueError):
                stream_request(1234, "secret", {}, 1, 8)
        factory.assert_called_once_with("127.0.0.1", 1234, timeout=1)
        conn.close.assert_called_once()
