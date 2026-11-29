"""Direct local SSE streaming for the pinned llama-server protocol."""
import http.client
import json
import math
import time

MAX_STREAM_BYTES = 4 * 1024 * 1024
MAX_LINE_BYTES = 256 * 1024


def parse_stream(response, started, timeout, limit, on_text=None, clock=time.monotonic):
    """Require a completed response, valid token usage and terminal SSE marker."""
    total_bytes = 0
    fragments = []
    first = None
    finish = None
    count = None
    stream_id = None
    timing = None
    while True:
        if clock() - started >= timeout:
            raise TimeoutError("stream time budget exceeded")
        line = response.readline(MAX_LINE_BYTES + 1)
        total_bytes += len(line)
        if len(line) > MAX_LINE_BYTES or total_bytes > MAX_STREAM_BYTES:
            raise ValueError("stream exceeds size limit")
        if not line:
            raise ValueError("stream ended without terminal marker")
        if clock() - started >= timeout:
            raise TimeoutError("stream time budget exceeded")
        line = line.strip()
        if not line or line.startswith(b":"):
            continue
        if not line.startswith(b"data:"):
            raise ValueError("unexpected local SSE framing")
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        row = json.loads(payload)
        if not isinstance(row, dict) or not isinstance(row.get("choices"), list):
            raise ValueError("invalid streamed completion")
        identity = row.get("id")
        if not isinstance(identity, str) or not identity or (stream_id is not None and identity != stream_id):
            raise ValueError("inconsistent stream identity")
        stream_id = identity
        choices = row["choices"]
        if choices:
            if len(choices) != 1 or finish is not None or not isinstance(choices[0], dict):
                raise ValueError("unexpected streamed choice")
            choice = choices[0]
            delta = choice.get("delta")
            if not isinstance(delta, dict) or choice.get("index") != 0 or delta.get("tool_calls"):
                raise ValueError("unsupported streamed delta")
            content = delta.get("content")
            if content is not None and not isinstance(content, str):
                raise ValueError("invalid streamed content")
            if content:
                if first is None:
                    first = clock() - started
                fragments.append(content)
                if on_text is not None:
                    on_text(content)
            reason = choice.get("finish_reason")
            if reason is not None:
                if reason not in {"stop", "length"}:
                    raise ValueError("unsupported finish reason")
                finish = reason
        else:
            usage = row.get("usage")
            if finish is None or count is not None or not isinstance(usage, dict):
                raise ValueError("unexpected usage event")
            count = usage.get("completion_tokens")
            if type(count) is not int or not 0 < count <= limit:
                raise ValueError("invalid generated token count")
            stats = row.get("timings")
            if isinstance(stats, dict):
                value = stats.get("predicted_per_second")
                if type(value) in (int, float) and math.isfinite(value) and value > 0:
                    timing = value
    elapsed = clock() - started
    if finish is None or count is None or first is None or elapsed <= 0:
        raise ValueError("stream lacks completed visible generation evidence")
    return {"answer": "".join(fragments), "completion_tokens": count,
            "finish_reason": finish, "time_to_first_visible_text_seconds": first,
            "elapsed_seconds": elapsed, "end_to_end_tokens_per_second": count / elapsed,
            "backend_decode_tokens_per_second": timing}


def stream_request(port, key, payload, timeout, limit, on_text=None):
    started = time.monotonic()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn.request("POST", "/v1/chat/completions", body=body,
                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                              "Accept": "text/event-stream"})
        response = conn.getresponse()
        if response.status != 200 or not response.getheader("Content-Type", "").lower().startswith("text/event-stream"):
            raise ValueError("local server did not return a successful SSE response")
        return parse_stream(response, started, timeout, limit, on_text)
    finally:
        conn.close()
