"""Content-based classification and non-overwriting file moves."""

import os
import re
import shutil
from pathlib import Path

from .library import Library, scan, stamp


# Expand ambiguous abbreviations before embedding. Arbitrary topic names still work.
DESCRIPTIONS = {
    "cv": "computer vision, image recognition, object detection, visual features and segmentation",
    "nlp": "natural language processing, language models, machine translation, text and question answering",
    "rl": "reinforcement learning, agents, rewards, policy optimization and value functions",
    "multimodal": "multimodal learning, vision-language models and image-text matching",
    "generative": "generative models, image synthesis, diffusion and adversarial networks",
    "robotics": "robotics, embodied intelligence, robot control and manipulation",
}
ALIASES = {"计算机视觉": "cv", "自然语言处理": "nlp", "强化学习": "rl", "多模态": "multimodal",
           "生成模型": "generative", "具身智能": "robotics"}
_RESERVED = re.compile(r"(?:con|aux|nul|prn|com[1-9]|lpt[1-9])(?:\..*)?", re.I)


def parse_topics(text: str) -> list[str]:
    topics, seen = [], set()
    for name in re.split("[,，]", text):
        name = name.strip()
        if (not name or name.endswith(".") or _RESERVED.fullmatch(name)
                or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)):
            raise ValueError(f"无效主题 {name!r}，主题必须是可作为单层目录名的非空文字。")
        if name.casefold() not in seen:
            seen.add(name.casefold())
            topics.append(name)
    return topics


def describe(name: str) -> str:
    key = ALIASES.get(name, name.lower())
    return DESCRIPTIONS.get(key, name)


def abstract(chunks) -> str:
    text = " ".join(c.text for c in chunks[:6])
    heading = re.search(r"\babstract\b|摘\s*要", text, re.I)
    if heading:
        text = text[heading.end():].strip(" :-—：")
    return text[:1100]


def destination(root: Path, topic: str, src: Path, planned: set[Path]) -> Path:
    folder = root / topic
    if folder.resolve().parent != root or folder.is_symlink():
        raise ValueError(f"主题目录指向了其他位置：{folder}")
    path = folder / src.name
    n = 1
    while path != src and (os.path.lexists(path) or path in planned):
        path = folder / f"{src.stem} ({n}){src.suffix}"
        n += 1
    return path


def move_indexed(lib: Library, src: Path, dest: Path):
    if src == dest:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects against a file created after the preview.
    with src.open("rb") as source, dest.open("xb") as target:
        try:
            shutil.copyfileobj(source, target)
            target.flush()
        except BaseException:
            target.close()
            dest.unlink(missing_ok=True)
            raise
    try:
        shutil.copystat(src, dest)
        if not lib.current(src, "paper"):
            raise ValueError("源文件已被修改，取消移动")
        with lib.db:
            lib.db.execute("DELETE FROM files WHERE path=?", (str(dest),))
            lib.db.execute("UPDATE files SET path=?, size=?, modified=? WHERE path=?",
                           (str(dest), *stamp(dest), str(src)))
            src.unlink()
    except BaseException:
        if src.exists():
            dest.unlink(missing_ok=True)
        raise


def organize(lib: Library, source: Path, topics: list[str], output: Path | None,
             *, single: bool, dry_run: bool):
    if single:
        if source.suffix.lower() != ".pdf" or not source.is_file():
            raise ValueError(f"请提供现有的 PDF 文件：{source}")
        paths = [source]
        # Repeating add_paper on an already archived file must not nest folders.
        parent = source.parent
        root = output or (parent.parent if parent.name in topics else parent)
    else:
        paths = scan(source, "paper")
        root = output or source
    result = dict(topics=topics, dry_run=dry_run, items=[], errors=[])
    if not paths:
        return result
    labels = lib.encoders.texts([describe(t) for t in topics], query=True)
    planned = set()
    for src in paths:
        try:
            chunks = lib.paper(src, preview=dry_run)
            summary = lib.encoders.texts([abstract(chunks)], query=False)[0]
            scores = labels @ summary
            best = int(scores.argmax())
            topic = topics[best]
            dest = destination(root, topic, src, planned)
            if not dry_run:
                move_indexed(lib, src, dest)
            planned.add(dest)
            result["items"].append(dict(path=str(src), destination=str(dest),
                                        topic=topic, score=float(scores[best])))
        except (OSError, ValueError) as exc:
            result["errors"].append(dict(path=str(src), error=str(exc)))
    return result
