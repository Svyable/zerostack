"""Local lexical retrieval (BM25) over a user-chosen folder. Stdlib only.

The index never leaves the machine. It is held in memory unless the user names
an index file, which then contains copies of the indexed text: store it where
the source files themselves would be acceptable. Symlinks are not followed and
nothing outside the chosen root is read.
"""
import json
import math
import os
from pathlib import Path
import re

TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".rst", ".org", ".tex", ".py", ".js", ".mjs",
                 ".ts", ".tsx", ".jsx", ".java", ".c", ".h", ".cc", ".cpp", ".hpp", ".rs",
                 ".go", ".rb", ".sh", ".toml", ".yaml", ".yml", ".json", ".csv", ".html",
                 ".css", ".sql", ".lean", ".ipynb"}
SKIP_DIRS = {"node_modules", "__pycache__", "venv", ".venv", "build", "dist", "target"}
TOKEN = re.compile(r"[a-z0-9]+")
SCHEMA = "zerostack-index-v1"


def tokens(text):
    return TOKEN.findall(text.lower())


def files(root, max_files, max_bytes):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("retrieval root must be a directory")
    found = []
    for directory, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS)
        for name in sorted(names):
            path = Path(directory) / name
            if name.startswith(".") or path.suffix.lower() not in TEXT_SUFFIXES or path.is_symlink():
                continue
            try:
                if not path.is_file() or path.stat().st_size > max_bytes:
                    continue
            except OSError:
                continue
            found.append(path)
            if len(found) >= max_files:
                return root, found
    return root, found


class Index:
    def __init__(self, root, chunks):
        self.root = str(root)
        self.chunks = chunks
        self.counts, self.lengths, self.df = [], [], {}
        for chunk in chunks:
            words = tokens(chunk["text"])
            counts = {}
            for word in words:
                counts[word] = counts.get(word, 0) + 1
            for word in counts:
                self.df[word] = self.df.get(word, 0) + 1
            self.counts.append(counts)
            self.lengths.append(len(words))
        self.avgdl = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0

    @classmethod
    def build(cls, root, max_files=5000, max_bytes=1024 * 1024, lines=40, overlap=8):
        if lines < 1 or not 0 <= overlap < lines:
            raise ValueError("invalid chunk size or overlap")
        root, paths = files(root, max_files, max_bytes)
        chunks = []
        for path in paths:
            try:
                data = path.read_bytes()
                if b"\0" in data:
                    continue
                text = data.decode("utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            rows = text.splitlines()
            rel = path.relative_to(root).as_posix()
            start = 0
            while start < len(rows):
                end = min(len(rows), start + lines)
                body = "\n".join(rows[start:end]).strip()
                if body:
                    chunks.append({"path": rel, "start": start + 1, "end": end, "text": body})
                if end == len(rows):
                    break
                start = end - overlap
        return cls(root, chunks)

    def search(self, query, k=5, k1=1.2, b=0.75):
        words = tokens(query)
        if not words or not self.chunks:
            return []
        n = len(self.chunks)
        scores = []
        for i, counts in enumerate(self.counts):
            total = 0.0
            for word in set(words):
                tf = counts.get(word)
                if not tf:
                    continue
                idf = math.log(1 + (n - self.df[word] + 0.5) / (self.df[word] + 0.5))
                total += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self.lengths[i] / (self.avgdl or 1)))
            if total > 0:
                scores.append((total, i))
        scores.sort(key=lambda pair: (-pair[0], pair[1]))
        return [{"chunk": i, "score": round(s, 4), **{k: self.chunks[i][k] for k in ("path", "start", "end")},
                 "text": self.chunks[i]["text"]} for s, i in scores[:k]]

    def window(self, chunk, radius=1):
        """Neighbouring chunks of the same file, for reading more context."""
        if type(chunk) is not int or not 0 <= chunk < len(self.chunks):
            raise ValueError("unknown chunk")
        path = self.chunks[chunk]["path"]
        lo = chunk
        while lo > 0 and chunk - lo < radius and self.chunks[lo - 1]["path"] == path:
            lo -= 1
        hi = chunk
        while hi + 1 < len(self.chunks) and hi - chunk < radius and self.chunks[hi + 1]["path"] == path:
            hi += 1
        parts = self.chunks[lo:hi + 1]
        return {"path": path, "start": parts[0]["start"], "end": parts[-1]["end"],
                "text": "\n".join(p["text"] for p in parts)}

    def save(self, path):
        with open(path, "w", encoding="utf-8") as stream:
            json.dump({"schema": SCHEMA, "root": self.root, "chunks": self.chunks}, stream)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
        if not isinstance(data, dict) or data.get("schema") != SCHEMA or not isinstance(data.get("chunks"), list):
            raise ValueError("not a ZeroStack index file")
        for chunk in data["chunks"]:
            if not isinstance(chunk, dict) or not all(isinstance(chunk.get(k), str) for k in ("path", "text")) \
                    or not all(type(chunk.get(k)) is int for k in ("start", "end")):
                raise ValueError("malformed index chunk")
        return cls(data.get("root", ""), data["chunks"])

    def stats(self):
        return {"root": self.root, "files": len({c["path"] for c in self.chunks}),
                "chunks": len(self.chunks), "vocabulary": len(self.df)}
