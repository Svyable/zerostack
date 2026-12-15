"""Read GGUF metadata without loading weights. Bounded, fail-closed parser.

Only the header and key/value metadata are read. Large arrays (tokenizer
vocabularies) are skipped and recorded by length. No tensor data is touched.
"""
import struct

MAGIC = b"GGUF"
MAX_KEY = 64 * 1024
MAX_STRING = 16 * 1024 * 1024
MAX_KV = 100_000
MAX_ARRAY = 1 << 28
KEEP_ARRAY = 1024  # arrays up to this length are returned; longer ones only by length

# GGUF value types
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
           10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9


class Reader:
    def __init__(self, stream):
        self.stream = stream
        position = stream.tell()
        self.end = stream.seek(0, 2)
        stream.seek(position)

    def skip(self, size):
        if size > self.end - self.stream.tell():
            raise ValueError("truncated GGUF header")
        self.stream.seek(size, 1)

    def take(self, size):
        data = self.stream.read(size)
        if len(data) != size:
            raise ValueError("truncated GGUF header")
        return data

    def unpack(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self, limit=MAX_STRING, keep=True):
        size = self.unpack("<Q")
        if size > limit:
            raise ValueError("GGUF string exceeds limit")
        if not keep:
            self.skip(size)
            return None
        try:
            return self.take(size).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("GGUF string is not UTF-8") from exc

    def value(self, kind, keep=True):
        if kind in SCALARS:
            return self.unpack(SCALARS[kind])
        if kind == STRING:
            return self.string(keep=keep)
        if kind == ARRAY:
            inner = self.unpack("<I")
            count = self.unpack("<Q")
            if count > MAX_ARRAY or inner == ARRAY:
                raise ValueError("unsupported or oversized GGUF array")
            store = keep and count <= KEEP_ARRAY
            if inner in SCALARS and not store:
                self.skip(count * struct.calcsize(SCALARS[inner]))
                return {"array_length": count}
            if inner not in SCALARS and inner != STRING:
                raise ValueError("unknown GGUF array type")
            if store:
                return [self.value(inner) for _ in range(count)]
            for _ in range(count):
                self.value(inner, keep=False)
            return {"array_length": count}
        raise ValueError("unknown GGUF value type")


def read_metadata(path):
    """Return (version, tensor_count, metadata dict) for a local GGUF file."""
    with open(path, "rb") as stream:
        reader = Reader(stream)
        if reader.take(4) != MAGIC:
            raise ValueError("missing GGUF magic header")
        version = reader.unpack("<I")
        if version not in (2, 3):
            raise ValueError("unsupported GGUF version " + str(version))
        tensors = reader.unpack("<Q")
        count = reader.unpack("<Q")
        if count > MAX_KV:
            raise ValueError("too many GGUF metadata entries")
        metadata = {}
        for _ in range(count):
            key = reader.string(MAX_KEY)
            if key in metadata:
                raise ValueError("duplicate GGUF metadata key: " + key)
            metadata[key] = reader.value(reader.unpack("<I"))
        return version, tensors, metadata


def _per_layer(value, layers, label):
    if isinstance(value, bool):
        raise ValueError("invalid " + label)
    if isinstance(value, int):
        return [value] * layers
    if isinstance(value, list) and len(value) == layers and all(
            isinstance(v, int) and not isinstance(v, bool) for v in value):
        return value
    raise ValueError("invalid " + label)


def architecture(metadata):
    """Extract the attention shape needed for a KV-cache estimate.

    Returns None for kv_bytes_per_token when the model does not declare a
    standard attention shape (for example recurrent or state-space models).
    """
    arch = metadata.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        raise ValueError("GGUF does not declare general.architecture")
    def get(name):
        return metadata.get(arch + "." + name)
    layers = get("block_count")
    embd = get("embedding_length")
    info = {"architecture": arch, "name": metadata.get("general.name"),
            "layers": layers, "embedding_length": embd,
            "training_context": get("context_length"),
            "expert_count": get("expert_count"),
            "file_type": metadata.get("general.file_type"),
            "kv_bytes_per_token_f16": None}
    heads = get("attention.head_count")
    if not isinstance(layers, int) or layers < 1 or heads is None or not isinstance(embd, int):
        return info
    heads = _per_layer(heads, layers, "head count")
    kv_heads = _per_layer(get("attention.head_count_kv") or heads, layers, "KV head count")
    per_token = 0
    for h, kv in zip(heads, kv_heads):
        if h <= 0:
            continue  # layer without attention (hybrid models)
        key = get("attention.key_length") or embd // h
        value = get("attention.value_length") or embd // h
        per_token += kv * (key + value)
    info["kv_bytes_per_token_f16"] = per_token * 2
    return info
