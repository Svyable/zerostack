"""Write tiny synthetic GGUF headers for tests. Contains no model weights."""
import struct


def _string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _value(value):
    if isinstance(value, bool):
        return struct.pack("<I", 7) + struct.pack("<?", value)
    if isinstance(value, int):
        return struct.pack("<I", 4) + struct.pack("<I", value)
    if isinstance(value, float):
        return struct.pack("<I", 6) + struct.pack("<f", value)
    if isinstance(value, str):
        return struct.pack("<I", 8) + _string(value)
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return struct.pack("<I", 9) + struct.pack("<IQ", 8, len(value)) + b"".join(map(_string, value))
    if isinstance(value, list):
        return struct.pack("<I", 9) + struct.pack("<IQ", 5, len(value)) + b"".join(struct.pack("<i", v) for v in value)
    raise TypeError(value)


def write(path, metadata, version=3, padding=0):
    body = b"GGUF" + struct.pack("<IQQ", version, 0, len(metadata))
    for key, value in metadata.items():
        body += _string(key) + _value(value)
    path.write_bytes(body + b"\0" * padding)
    return path


def llama_like(layers=4, heads=8, kv_heads=2, embd=256, context=2048):
    return {"general.architecture": "llama", "general.name": "synthetic",
            "llama.block_count": layers, "llama.embedding_length": embd,
            "llama.attention.head_count": heads, "llama.attention.head_count_kv": kv_heads,
            "llama.context_length": context,
            "tokenizer.ggml.tokens": ["tok" + str(i) for i in range(2000)]}
