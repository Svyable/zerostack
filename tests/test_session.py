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


class ChatTests(unittest.TestCase):
    def running(self):
        from zerostack.session import Session
        session = Session.__new__(Session)
        session.process = Mock()
        session.process.poll.return_value = None
        session.port, session.key, session.timeout, session.context = 1, "k", 1, 4096
        return session

    def test_schema_becomes_response_format(self):
        session = self.running()
        constraint = {"type": "object"}
        with patch("zerostack.session.request", return_value=response()) as call:
            session.chat([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
                         16, constraint)
        payload = call.call_args.args[4]
        self.assertEqual(payload["response_format"],
                         {"type": "json_schema", "json_schema": {"name": "zerostack", "schema": constraint}})
        self.assertEqual(payload["temperature"], 0)
        with patch("zerostack.session.request", return_value=response()) as call:
            session.generate("plain", 16)
        self.assertNotIn("response_format", call.call_args.args[4])

    def test_messages_validated_before_any_request(self):
        session = self.running()
        bad = [[], [{"role": "tool", "content": "x"}], [{"role": "user", "content": 1}],
               [{"role": "user", "content": "x", "name": "y"}],
               [{"role": "user", "content": "x" * (256 * 1024 + 1)}]]
        with patch("zerostack.session.request") as call:
            for messages in bad:
                with self.subTest(messages=str(messages)[:40]), self.assertRaises(ValueError):
                    session.chat(messages, 16)
            with self.assertRaises(ValueError):
                session.chat([{"role": "user", "content": "x"}], 4096)
            call.assert_not_called()
