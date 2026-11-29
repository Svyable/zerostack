import os
import unittest
from unittest.mock import patch, Mock
from zerostack.session import completion, evaluate, request, server_env
from zerostack.quality import CASES
import json


def response():
    return {"choices": [{"message": {"role": "assistant", "content": "answer"},
                         "finish_reason": "stop"}], "usage": {"completion_tokens": 3}}


class SessionTests(unittest.TestCase):
    def test_real_token_count_required(self):
        self.assertEqual(completion(response(), 8)["completion_tokens"], 3)
        for count in (0, True, 9, None):
            value = response()
            value["usage"]["completion_tokens"] = count
            with self.subTest(count=count), self.assertRaises(ValueError):
                completion(value, 8)

    def test_banner_not_completion(self):
        with self.assertRaises(ValueError):
            completion({"content": "welcome"}, 8)

    def test_direct_loopback_and_prompt_is_json_data(self):
        conn = Mock()
        conn.getresponse.return_value.status = 200
        conn.getresponse.return_value.read.return_value = json.dumps(response()).encode()
        with patch("zerostack.session.http.client.HTTPConnection", return_value=conn) as factory:
            request(12345, "test-key", "/v1/chat/completions", 2,
                    {"messages": [{"role": "user", "content": "/read private.txt"}]})
        factory.assert_called_once_with("127.0.0.1", 12345, timeout=2)
        self.assertEqual(json.loads(conn.request.call_args.kwargs["body"])["messages"][0]["content"],
                         "/read private.txt")
        conn.close.assert_called_once()

    def test_redirect_refused(self):
        conn = Mock()
        conn.getresponse.return_value.status = 302
        with patch("zerostack.session.http.client.HTTPConnection", return_value=conn):
            with self.assertRaises(ValueError):
                request(12345, "test", "/health", 1)
        conn.close.assert_called_once()

    def test_environment_scrub(self):
        with patch.dict(os.environ, {"HTTP_PROXY": "http://example.invalid",
                                     "LLAMA_ARG_HOST": "0.0.0.0", "LLAMA_API_KEY": "old"}):
            env = server_env("new")
        self.assertNotIn("HTTP_PROXY", env)
        self.assertNotIn("LLAMA_ARG_HOST", env)
        self.assertEqual(env["LLAMA_API_KEY"], "new")

    def test_all_cases_executed(self):
        fake = Mock()
        fake.generate.side_effect = [
            {"answer": json.dumps(answer) if isinstance(answer, dict) else answer,
             "completion_tokens": 3}
            for _, answer in CASES.values()
        ]
        result = evaluate(fake)
        self.assertEqual(fake.generate.call_count, len(CASES))
        self.assertTrue(result["quality"]["development_gate_pass"])
        self.assertFalse(result["network_isolation_verified"])
