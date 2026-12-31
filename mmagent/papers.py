"""按 PDF 的实际页码提取可检索片段，保留原文便于核对。"""

import re
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path

import pymupdf


@dataclass(frozen=True)
class Chunk:
    page: int
    text: str


_NOISE = re.compile(
    r"arXiv:\s*\d{4}\.\d{4,5}.*|(?:\{[^}]*\}|\S+)\s*@\s*[\w.-]+\.\w+",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"[。！？]|[.!?](?=\s)")
_WORD = re.compile(r"\s")


def _clean(raw: str) -> str:
    stripped = (line.strip() for line in raw.splitlines())
    lines = [line for line in stripped if line and not _NOISE.fullmatch(line)]
    if lines and re.fullmatch(r"\d{1,4}", lines[-1]):
        lines.pop()
    text = re.sub(r"[\x00-\x1f\ue000-\uf8ff\ufffd\s]+", " ", " ".join(lines))
    text = re.sub(r" ?(?:\. ?){5,}", " ", text)  # 目录中连接标题与页码的点线
    return re.sub(r"(?<=[一-鿿]) (?=[一-鿿])", "", text).strip()


def _boundary(text: str, left: int, right: int) -> int:
    """在指定范围内优先按句、其次按词断开，无分隔符时按字符断开。"""
    for pattern in (_SENTENCE, _WORD):
        ends = [match.end() for match in pattern.finditer(text, left, right)]
        if ends:
            return ends[-1]
    return right


def _weight(c: str) -> int:
    # 中文按 3 倍计，数字密集的表格和公式也额外计权。精确 token 上限由编码器控制。
    if ord(c) >= 0x2E80:
        return 3
    return 2 if c.isdigit() or not c.isascii() or c in "\\{}^_=+" else 1


def _split(text: str) -> Iterator[str]:
    costs = list(accumulate(map(_weight, text), initial=0))
    start = 0
    while start < len(text):
        end = bisect_right(costs, costs[start] + 1100) - 1
        if end == len(text):
            yield text[start:].strip()
            return
        lower = bisect_right(costs, costs[start] + 850) - 1
        end = _boundary(text, lower, end)
        yield text[start:end].strip()
        # 让相邻段共享约 80 至 180 个英文字符，避免答案在分段处断开。
        left = bisect_right(costs, costs[end] - 180) - 1
        right = bisect_right(costs, costs[end] - 80) - 1
        start = _boundary(text, left, right)


def read_paper(path: Path) -> list[Chunk]:
    """读取文字层。保留 PDF 内部阅读顺序，避免按坐标排序时交错拼接双栏。"""
    flags = (pymupdf.TEXTFLAGS_TEXT | pymupdf.TEXT_DEHYPHENATE) & ~pymupdf.TEXT_PRESERVE_LIGATURES
    chunks = []
    try:
        with pymupdf.open(path) as doc:
            if not doc.is_pdf:
                raise ValueError("文件不是 PDF")
            if doc.needs_pass:
                raise ValueError("PDF 已加密，请先解锁")
            for number, page in enumerate(doc, start=1):
                text = _clean(page.get_text("text", flags=flags))
                if any(c.isalnum() for c in text):
                    chunks.extend(Chunk(number, part) for part in _split(text))
    except (OSError, RuntimeError, pymupdf.mupdf.FzErrorBase) as exc:
        raise ValueError("无法读取 PDF，请检查文件是否存在、为空或损坏") from exc
    if not chunks:
        raise ValueError("PDF 中没有可提取的文字，扫描件请先进行 OCR")
    return chunks
