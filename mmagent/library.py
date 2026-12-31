"""Incremental SQLite index. One row per file and a separate table for page text."""

import re
import sqlite3
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .encoders import Encoders
from .papers import Chunk, read_paper
from .weights import MODELS


EXTENSIONS = {
    "paper": {".pdf"},
    "image": {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"},
}


def scan(root: Path, kind: str) -> list[Path]:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"目录不存在或不是文件夹：{root}")
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTENSIONS[kind]
                  and p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root))


def stamp(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def noise_penalty(text: str) -> float:
    """Reduce the influence of dense tables, bibliographies and isolated page labels."""
    citations = re.findall(r"\b(?:19|20)\d\d[a-z]?\b|arXiv:|https?://|\b[A-Z]\. ", text)
    numeric_table = re.search(r"(?:\b\d+(?:\.\d+)?\s+){5}", text)
    if (len(text) < 85 or len(citations) >= 5 or numeric_table
            or text.count(",") > 0.024 * len(text)
            or sum(c.isalpha() for c in text) < len(text) * 0.52):
        return 0.06
    return 0.0


def snippet(text: str, query: str, limit: int = 260) -> str:
    if len(text) <= limit:
        return text
    words = re.findall(r"[A-Za-z0-9-]{4,}|[\u4e00-\u9fff]{2,}", query.lower())
    heading = re.search(r"\babstract\b\s*|摘\s*要\s*", text, re.I)
    offset = next((text.lower().find(w) for w in sorted(words, key=len, reverse=True)
                   if w in text.lower()), heading.end() if heading else 0)
    stops = list(re.finditer(r"[。！？]|[.!?]\s+", text[:offset]))
    start = max(0, min(offset - 70, len(text) - limit))
    if stops and offset - stops[-1].end() < limit // 2:
        start = stops[-1].end()
    elif heading and 0 <= offset - heading.end() < limit // 2:
        start = heading.end()
    elif start:
        space = text.find(" ", start, start + 30)
        start = space + 1 if space >= 0 else start
    end = start + limit
    if end < len(text):
        space = text.rfind(" ", end - 25, end)
        end = space if space > 0 else end
    return ("…" if start else "") + text[start:end] + ("…" if end < len(text) else "")


class Library:
    def __init__(self, db_path: Path, encoders: Encoders):
        self.encoders = encoders
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(db_path, timeout=30)
        self.db.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS files(
                id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,
                revision TEXT NOT NULL, size INTEGER, modified INTEGER, vectors BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks(
                file_id INTEGER REFERENCES files(id) ON DELETE CASCADE,
                position INTEGER, page INTEGER, content TEXT, penalty REAL,
                PRIMARY KEY(file_id, position)
            );
        """)

    def current(self, path, kind):
        return self.db.execute(
            "SELECT id FROM files WHERE path=? AND kind=? AND revision=? AND size=? AND modified=?",
            (str(path), kind, MODELS[kind][1], *stamp(path))).fetchone()

    def save(self, path, kind, before, vectors, chunks=()):
        if before != stamp(path):
            raise ValueError("处理期间文件已变动，请重试")
        with self.db:
            cur = self.db.execute(
                "INSERT OR REPLACE INTO files(path, kind, revision, size, modified, vectors) "
                "VALUES(?,?,?,?,?,?)",
                (str(path), kind, MODELS[kind][1], *before, vectors.astype("<f4").tobytes()))
            self.db.executemany("INSERT INTO chunks VALUES(?,?,?,?,?)", [
                (cur.lastrowid, i, c.page, c.text, noise_penalty(c.text))
                for i, c in enumerate(chunks)])

    def paper(self, path: Path, *, preview=False):
        row = self.current(path, "paper")
        if row:
            return [Chunk(*r) for r in self.db.execute(
                "SELECT page, content FROM chunks WHERE file_id=? ORDER BY position", row)]
        before = stamp(path)
        chunks = read_paper(path)
        if not preview:
            vectors = self.encoders.texts([c.text for c in chunks], query=False)
            self.save(path, "paper", before, vectors, chunks)
        return chunks

    def index(self, root: Path, kind: str, progress=None):
        paths = scan(root, kind)
        failed, skipped, indexed = [], 0, 0
        for start in range(0, len(paths), 16):
            batch, images = [], []
            for i, path in enumerate(paths[start:start + 16], start=start + 1):
                try:
                    if self.current(path, kind):
                        skipped += 1
                        continue
                    if progress:
                        progress(i, len(paths), path)
                    if kind == "paper":
                        self.paper(path)
                        indexed += 1
                    else:
                        before = stamp(path)
                        with Image.open(path) as raw:
                            images.append(ImageOps.exif_transpose(raw).convert("RGB"))
                        batch.append((path, before))
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    failed.append({"path": str(path), "error": str(exc)})
            if batch:
                vectors = self.encoders.images(images)
                for (path, before), vector in zip(batch, vectors, strict=True):
                    try:
                        self.save(path, kind, before, vector)
                        indexed += 1
                    except (OSError, ValueError) as exc:
                        failed.append({"path": str(path), "error": str(exc)})
        return dict(total=len(paths), indexed=indexed, skipped=skipped, errors=failed)

    def search(self, kind: str, query: str, k: int) -> list[dict]:
        rows = self.db.execute(
            "SELECT id, path, size, modified, vectors FROM files WHERE kind=? AND revision=?",
            (kind, MODELS[kind][1]))
        q = None
        matches = []
        for file_id, path, size, modified, blob in rows:
            try:
                if stamp(Path(path)) != (size, modified):
                    continue
            except OSError:
                continue
            if q is None:
                q = (self.encoders.texts([query], query=True)[0] if kind == "paper"
                     else self.encoders.image_query(query))
            vectors = np.frombuffer(blob, dtype="<f4").reshape(-1, q.size)
            scores = vectors @ q
            if kind == "paper":
                penalties = self.db.execute(
                    "SELECT penalty FROM chunks WHERE file_id=? ORDER BY position", (file_id,))
                scores -= np.fromiter((r[0] for r in penalties), dtype=np.float32)
            best = int(scores.argmax())
            # The first two chunks usually contain the title and abstract. Balance
            # document relevance against the best local match, even for long PDFs.
            score = (scores[best] + scores[:2].max()) / 2 if kind == "paper" else scores[best]
            matches.append((float(score), path, file_id, best))
        results = []
        for score, path, file_id, best in sorted(matches, key=lambda r: (-r[0], r[1]))[:k]:
            item = dict(path=path, score=score)
            if kind == "paper":
                page, text = self.db.execute(
                    "SELECT page, content FROM chunks WHERE file_id=? AND position=?",
                    (file_id, best)).fetchone()
                item.update(page=page, snippet=snippet(text, query))
            results.append(item)
        return results
