"""Managed local llama-server session; prompts are data, never CLI commands."""
import argparse
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time

from zerostack.cli import backend_env, backend_path, local_file, positive, integer
from zerostack.quality import CASES, score
from zerostack.streaming import stream_request

MAX_RESPONSE = 4 * 1024 * 1024


MAX_PROMPT = 256 * 1024
ROLES = {"system", "user", "assistant"}


def checked_messages(messages):
    if not isinstance(messages, list) or not messages or len(messages) > 64:
        raise ValueError("expected 1 to 64 chat messages")
    size = 0
    for message in messages:
        if not isinstance(message, dict) or set(message) != {"role", "content"} \
                or message["role"] not in ROLES or not isinstance(message["content"], str):
            raise ValueError("invalid chat message")
        size += len(message["content"].encode("utf-8"))
    if size > MAX_PROMPT:
        raise ValueError("conversation exceeds size limit")
    return messages


def available_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def server_env(key):
    env = {k: v for k, v in backend_env().items()
           if k.upper() not in {"LLAMA_API_KEY", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"}}
    env["LLAMA_API_KEY"] = key
    return env


def request(port, key, path, timeout, payload=None):
    # Direct numeric loopback connection: no DNS, redirect handling, or proxy discovery.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn.request("GET" if body is None else "POST", path, body=body,
                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("local server returned HTTP " + str(response.status))
        data = response.read(MAX_RESPONSE + 1)
        if len(data) > MAX_RESPONSE:
            raise ValueError("local response exceeds size limit")
        return json.loads(data)
    finally:
        conn.close()


def completion(data, limit):
    if not isinstance(data, dict):
        raise ValueError("invalid completion")
    choices = data.get("choices")
    usage = data.get("usage")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(usage, dict):
        raise ValueError("missing structured generation evidence")
    choice = choices[0]
    message = choice.get("message") if isinstance(choice, dict) else None
    tokens = usage.get("completion_tokens")
    if type(tokens) is not int or not 0 < tokens <= limit:
        raise ValueError("invalid generated token count")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ValueError("missing assistant content")
    if message.get("role") != "assistant" or choice.get("finish_reason") not in {"stop", "length"}:
        raise ValueError("incomplete or unsupported generation")
    return {"answer": message["content"], "completion_tokens": tokens,
            "finish_reason": choice["finish_reason"]}


class Session:
    def __init__(self, backend, model, context=4096, gpu_layers=0, timeout=120, threads=None):
        self.backend = backend_path(backend)
        self.model = local_file(model)
        with self.model.open("rb") as stream:
            if self.model.suffix.lower() != ".gguf" or stream.read(4) != b"GGUF":
                raise ValueError("expected local GGUF model")
        self.context, self.gpu_layers, self.timeout = context, gpu_layers, timeout
        if threads is not None and (type(threads) is not int or threads < 1):
            raise ValueError("threads must be positive")
        self.threads = threads
        self.key = secrets.token_urlsafe(32)
        self.port = None
        self.process = None

    def __enter__(self):
        self.port = available_port()
        command = [self.backend, "--model", str(self.model), "--offline",
                   "--host", "127.0.0.1", "--port", str(self.port),
                   "--ctx-size", str(self.context), "--gpu-layers", str(self.gpu_layers),
                   "--parallel", "1", "--no-webui"]
        if self.threads is not None:
            command.extend(["--threads", str(self.threads)])
        self.process = subprocess.Popen(command, shell=False, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        env=server_env(self.key))
        deadline = time.monotonic() + self.timeout
        try:
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise ValueError("local server exited during startup")
                try:
                    # Unlike /health, the models endpoint requires authentication.
                    health = request(self.port, self.key, "/health", min(2, max(.1, deadline-time.monotonic())))
                    if not isinstance(health, dict) or health.get("status") != "ok":
                        raise ValueError("local model not ready")
                    models = request(self.port, self.key, "/v1/models", min(2, max(.1, deadline-time.monotonic())))
                    if isinstance(models, dict) and models.get("data") and self.process.poll() is None:
                        return self
                except (OSError, ValueError, http.client.HTTPException):
                    pass
                time.sleep(.1)
            raise ValueError("local server readiness timed out")
        except BaseException:
            self.close()
            raise

    def payload(self, prompt, tokens):
        if self.process is None or self.process.poll() is not None:
            raise ValueError("local session is not running")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode("utf-8")) > 256 * 1024:
            raise ValueError("invalid or oversized prompt")
        if type(tokens) is not int or not 0 < tokens < self.context:
            raise ValueError("token limit must be below context size")
        return {"messages": [{"role": "user", "content": prompt}],
                "max_tokens": tokens, "temperature": 0, "seed": 42, "stream": False}

    def generate(self, prompt, tokens=256):
        self.payload(prompt, tokens)
        return self.chat([{"role": "user", "content": prompt}], tokens)

    def chat(self, messages, tokens=256, schema=None):
        """Multi-turn completion. schema (a JSON Schema object) constrains output."""
        if self.process is None or self.process.poll() is not None:
            raise ValueError("local session is not running")
        if type(tokens) is not int or not 0 < tokens < self.context:
            raise ValueError("token limit must be below context size")
        payload = {"messages": checked_messages(messages), "max_tokens": tokens,
                   "temperature": 0, "seed": 42, "stream": False}
        if schema is not None:
            if not isinstance(schema, dict):
                raise ValueError("schema must be a JSON object")
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": "zerostack", "schema": schema}}
        data = request(self.port, self.key, "/v1/chat/completions", self.timeout, payload)
        return completion(data, tokens)

    def stream(self, prompt, tokens=256, on_text=None):
        payload = self.payload(prompt, tokens)
        payload.update(stream=True, stream_options={"include_usage": True})
        return stream_request(self.port, self.key, payload, self.timeout, tokens, on_text)

    def close(self):
        if self.process is not None:
            process, self.process = self.process, None
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)

    def __exit__(self, *exc):
        self.close()


def evaluate(session, tokens=128):
    outputs, counts = {}, {}
    for name, (prompt, _) in CASES.items():
        result = session.generate(prompt, tokens)
        outputs[name] = result["answer"]
        counts[name] = result["completion_tokens"]
    return {"quality": score(outputs), "completion_tokens_by_case": counts,
            "generation_verified_by_backend": True,
            "network_isolation_verified": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, help="trusted local llama-server executable")
    parser.add_argument("--model", required=True)
    parser.add_argument("--context", type=positive, default=4096)
    parser.add_argument("--gpu-layers", type=integer, default=0)
    parser.add_argument("--timeout", type=positive, default=120)
    parser.add_argument("--threads", type=positive, help="explicit backend generation threads")
    parser.add_argument("--tokens", type=positive, default=128)
    delivery = parser.add_mutually_exclusive_group()
    delivery.add_argument("--stream", action="store_true", help="emit visible text as it arrives; metrics on stderr")
    delivery.add_argument("--profile", action="store_true", help="stream internally and emit JSON latency metrics")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prompt-file", type=Path)
    modes.add_argument("--evaluate", action="store_true")
    args = parser.parse_args(argv)
    if args.evaluate and (args.stream or args.profile):
        parser.error("streaming options require --prompt-file")
    try:
        with Session(args.backend, args.model, args.context, args.gpu_layers, args.timeout, args.threads) as session:
            if args.evaluate:
                result = evaluate(session, args.tokens)
                print(json.dumps(result, indent=2))
                return 0 if result["quality"]["development_gate_pass"] else 1
            with args.prompt_file.open("rb") as stream:
                prompt = stream.read(256 * 1024 + 1)
            if len(prompt) > 256 * 1024:
                raise ValueError("oversized prompt")
            text = prompt.decode("utf-8")
            if args.stream:
                result = session.stream(text, args.tokens, lambda chunk: print(chunk, end="", flush=True))
                print()
                result.pop("answer")
                print(json.dumps(result), file=sys.stderr)
            elif args.profile:
                print(json.dumps(session.stream(text, args.tokens), ensure_ascii=False))
            else:
                print(json.dumps(session.generate(text, args.tokens), ensure_ascii=False))
            return 0
    except (OSError, ValueError, http.client.HTTPException, subprocess.TimeoutExpired) as exc:
        print("Local inference failed: " + str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
