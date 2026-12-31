"""Exercise the real PDF, image and SQLite pipeline with small deterministic vectors."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

from mmagent.library import Library


class TinyEncoders:
    def __init__(self):
        self.encoded_texts = []
        self.batch_sizes = []

    def texts(self, texts, *, query):
        if not query:
            self.encoded_texts.extend(texts)
        vectors = {"exact": [1, 0], "similar": [0.8, 0.6], "other": [0, 1]}
        return np.array([vectors[t] for t in texts], dtype=np.float32)

    def images(self, images):
        self.batch_sizes.append(len(images))
        return np.array([[1, 0] if im.getpixel((0, 0))[0] else [0, 1]
                         for im in images], dtype=np.float32)

    def image_query(self, query):
        return np.array([1, 0], dtype=np.float32)


def make_pdf(path, *texts):
    with pymupdf.open() as doc:
        for text in texts:
            doc.new_page().insert_text((50, 50), text)
        path.write_bytes(doc.tobytes())


class LibraryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.encoder = TinyEncoders()
        self.lib = Library(self.root / "index.sqlite3", self.encoder)
        self.addCleanup(self.lib.db.close)

    def test_only_changed_files_are_reencoded(self):
        changed = self.root / "新版.pdf"
        make_pdf(changed, "other", "exact")
        make_pdf(self.root / "unchanged.PDF", "similar")
        self.assertEqual(self.lib.index(self.root, "paper")["indexed"], 2)
        self.encoder.encoded_texts.clear()
        self.assertEqual(self.lib.index(self.root, "paper")["skipped"], 2)
        make_pdf(changed, "other")
        result = self.lib.index(self.root, "paper")
        self.assertEqual(result, dict(total=2, indexed=1, skipped=1, errors=[]))
        self.assertEqual(self.encoder.encoded_texts, ["other"])
        hits = self.lib.search("paper", "exact", 10)
        self.assertEqual([h["snippet"] for h in hits], ["similar", "other"])

    def test_best_chunk_per_file_and_real_page(self):
        nested = self.root / "文献"
        nested.mkdir()
        best = nested / "b.pdf"
        make_pdf(best, "similar", "exact", "similar")
        other = self.root / "a.pdf"
        make_pdf(other, "other")
        self.lib.index(self.root, "paper")
        hits = self.lib.search("paper", "exact", 2)
        self.assertEqual([h["path"] for h in hits], [str(best), str(other)])
        self.assertEqual((hits[0]["page"], hits[0]["snippet"]), (2, "exact"))
        self.assertEqual(self.lib.search("paper", "exact", 1), hits[:1])

    def test_deleted_and_modified_files_are_filtered_before_top_k(self):
        removed, stale, valid = (self.root / name for name in ("a.pdf", "b.pdf", "c.pdf"))
        make_pdf(removed, "exact")
        make_pdf(stale, "exact")
        make_pdf(valid, "other")
        self.lib.index(self.root, "paper")
        removed.unlink()
        make_pdf(stale, "other", "similar")
        hits = self.lib.search("paper", "exact", 1)
        self.assertEqual([h["path"] for h in hits], [str(valid)])

    def test_corrupt_image_does_not_shift_paths_across_batches(self):
        bad = self.root / "05.jpg"
        bad.write_bytes(b"bad")
        for i in range(17):
            color = "red" if i in (7, 16) else "blue"
            Image.new("RGB", (3, 2), color).save(self.root / f"{i:02}.PNG")
        result = self.lib.index(self.root, "image")
        self.assertEqual(result["indexed"], 17)
        self.assertEqual([e["path"] for e in result["errors"]], [str(bad)])
        self.assertEqual(self.encoder.batch_sizes, [15, 2])
        hits = self.lib.search("image", "red", 20)
        self.assertEqual(len(hits), 17)
        self.assertEqual({Path(h["path"]).name for h in hits[:2]}, {"07.PNG", "16.PNG"})
