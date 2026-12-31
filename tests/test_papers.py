import tempfile
import unittest
from pathlib import Path

import pymupdf

from mmagent.papers import Chunk, _clean, _split, read_paper


class PaperTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "论文.pdf"

    def test_real_page_numbers_and_cleanup(self):
        with pymupdf.open() as doc:
            page = doc.new_page()
            page.insert_text((40, 50), "Self-attention\nauthor@example.com\nAbstract\nNeural networks.")
            page.insert_text((40, 750), "arXiv:1234.12345v1 [cs.CL]")
            doc.new_page()
            page = doc.new_page()
            page.insert_text((40, 50), "强化学习\n和机器人。", fontname="china-s")
            page.insert_text((40, 750), "3")
            doc.save(self.path)
        self.assertEqual(read_paper(self.path), [
            Chunk(1, "Self-attention Abstract Neural networks."),
            Chunk(3, "强化学习和机器人。"),
        ])

    def test_sentence_boundaries_and_overlap(self):
        text = " ".join(f"Sentence {n} discusses machine learning." for n in range(90))
        parts = list(_split(text))
        self.assertGreater(len(parts), 2)
        for part in parts:
            self.assertLessEqual(len(part), 1100)
            self.assertTrue(part.endswith("."))
        for first, second in zip(parts, parts[1:]):
            self.assertIn(second[:50], first)
        for sentence in text.split(". "):
            self.assertTrue(any(sentence in part for part in parts))

    def test_unbroken_chinese_text(self):
        text = "中文测试" * 300
        parts = list(_split(text))
        self.assertTrue(all(0 < len(part) <= 366 for part in parts))
        self.assertGreater(sum(map(len, parts)), len(text))

    def test_contents_and_numbers(self):
        self.assertEqual(_clean("Design . . . . . . 18\nAppendix......52"), "Design 18 Appendix 52")
        self.assertEqual(_clean("Model\n512\nfeatures"), "Model 512 features")

    def test_invalid_pdf(self):
        for payload in (b"", b"not a PDF"):
            with self.subTest(payload=payload):
                self.path.write_bytes(payload)
                with self.assertRaisesRegex(ValueError, "PDF"):
                    read_paper(self.path)

    def test_no_text(self):
        with pymupdf.open() as doc:
            doc.new_page()
            doc.save(self.path)
        with self.assertRaisesRegex(ValueError, "OCR"):
            read_paper(self.path)

    def test_locked_pdf(self):
        with pymupdf.open() as doc:
            doc.new_page()
            doc.save(self.path, encryption=pymupdf.PDF_ENCRYPT_AES_256,
                     owner_pw="owner", user_pw="test")
        with self.assertRaisesRegex(ValueError, "加密"):
            read_paper(self.path)
