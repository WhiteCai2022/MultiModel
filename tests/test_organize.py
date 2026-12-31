import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf

from mmagent.library import Library
from mmagent.organize import organize, parse_topics
from mmagent.report import write_report


class FakeEncoder:
    def texts(self, texts, *, query):
        return np.array([[1, 0] if "vision" in t.lower() else [0, 1] for t in texts],
                        dtype=np.float32)


class OrganizeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.lib = Library(self.root / "db.sqlite", FakeEncoder())
        self.addCleanup(self.lib.db.close)
        self.src = self.root / "unknown.pdf"
        with pymupdf.open() as doc:
            doc.new_page().insert_text((50, 50), "Abstract This work studies computer vision.")
            doc.save(self.src)

    def run_organize(self, path, preview=False):
        return organize(self.lib, path, ["CV", "NLP"], None,
                        single=path.is_file(), dry_run=preview)

    def test_preview_does_not_move_or_index(self):
        result = self.run_organize(self.root, preview=True)
        self.assertEqual(result["items"][0]["topic"], "CV")
        self.assertTrue(self.src.is_file())
        self.assertFalse((self.root / "CV").exists())
        self.assertFalse(self.lib.current(self.src, "paper"))

    def test_single_move_collision_and_rerun(self):
        folder = self.root / "CV"
        folder.mkdir()
        old = folder / self.src.name
        old.write_bytes(b"keep this file")
        result = self.run_organize(self.src)
        self.assertFalse(result["errors"])
        dest = folder / "unknown (1).pdf"
        self.assertEqual(old.read_bytes(), b"keep this file")
        self.assertTrue(dest.is_file())
        self.assertFalse(self.src.exists())
        self.assertEqual(self.lib.search("paper", "vision", 2)[0]["path"], str(dest))
        self.assertEqual(self.run_organize(dest)["items"][0]["destination"], str(dest))
        self.assertEqual(self.lib.db.execute("SELECT count(*) FROM files").fetchone()[0], 1)

    def test_error_leaves_original_intact(self):
        content = self.src.read_bytes()
        with patch("mmagent.organize.shutil.copyfileobj", side_effect=OSError("write failed")):
            result = self.run_organize(self.src)
        self.assertEqual(len(result["errors"]), 1)
        self.assertEqual(self.src.read_bytes(), content)
        self.assertFalse((self.root / "CV" / self.src.name).exists())

    def test_topics_are_safe_folder_names(self):
        self.assertEqual(parse_topics(" CV,cv，语言处理 "), ["CV", "语言处理"])
        for topics in ["", "  ", "CV,", "CV,..", "x/y", "x\\y", "C:", "CON", "NUL.txt"]:
            with self.subTest(topics=topics), self.assertRaises(ValueError):
                parse_topics(topics)

    def test_html_escapes_query_and_links_to_page(self):
        out = self.root / "results.html"
        self.run_organize(self.src)
        write_report(out, {"command": "search_paper", "query": "<script>bad()</script>",
                           "items": self.lib.search("paper", "vision", 1)})
        html = out.read_text(encoding="utf-8")
        self.assertNotIn("<script>", html)
        self.assertIn("#page=1", html)
        self.assertIn("&lt;script&gt;", html)
