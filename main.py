"""Command-line entry point for MultiModel."""

import argparse
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from mmagent.encoders import Encoders
from mmagent.library import Library
from mmagent.organize import organize, parse_topics
from mmagent.report import write_report


def parser():
    cli = argparse.ArgumentParser(description="MultiModel · 本地论文与图像管理助手")
    commands = cli.add_subparsers(dest="command", required=True, title="可用命令")
    for name, help_text in (
        ("index_papers", "递归导入 PDF"),
        ("index_images", "递归导入图片"),
        ("search_paper", "检索论文，返回页码和片段"),
        ("search_image", "用自然语言检索图片"),
        ("add_paper", "按主题归档一篇 PDF 并建索引"),
        ("organize_papers", "按主题批量归档目录中的 PDF 并建索引"),
    ):
        cmd = commands.add_parser(name, help=help_text, description=help_text)
        cmd.add_argument("--db", type=Path, default=os.getenv("MM_DB", ".multimodel/index.sqlite3"),
                         help="SQLite 文件，默认 .multimodel/index.sqlite3")
        cmd.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                         help="推理设备，默认自动选择")
        cmd.add_argument("--json", action="store_true", help="输出 JSON")
        if name.startswith("search"):
            cmd.add_argument("query", help="中英文自然语言问题或描述")
            cmd.add_argument("-k", "--top-k", type=int, default=5, help="返回文件数，默认 5")
            cmd.add_argument("--files-only", action="store_true", help="仅输出文件路径")
        else:
            cmd.add_argument("path", type=Path, help="PDF 路径" if name == "add_paper" else "目录路径")
        if name.startswith("index"):
            cmd.add_argument("--verbose", action="store_true", help="显示处理进度")
        else:
            cmd.add_argument("--html", type=Path, help="将可点击的结果页保存到 .html 文件")
        if name in ("add_paper", "organize_papers"):
            cmd.add_argument("--topics", required=True, help="主题列表，以英文或中文逗号分隔")
            cmd.add_argument("-o", "--output", type=Path, help="归档根目录，默认原目录")
            cmd.add_argument("--dry-run", action="store_true", help="仅预览，不移动文件或添加索引")
    return cli


def execute(args, lib):
    name = args.command
    result = {"command": name}
    if name.startswith("index"):
        def progress(i, n, path):
            print(f"[{i}/{n}] {path.name}", file=sys.stderr, flush=True)
        result.update(lib.index(args.path.expanduser().resolve(),
                                "paper" if name == "index_papers" else "image",
                                progress if args.verbose else None))
    elif name.startswith("search"):
        query = args.query.strip()
        if not query or args.top_k < 1:
            raise ValueError("检索内容不能为空，--top-k 必须是正整数。")
        kind = "paper" if name == "search_paper" else "image"
        result.update(query=query, items=lib.search(kind, query, args.top_k))
    else:
        if args.path.is_symlink():
            raise ValueError("请使用原始文件或目录路径，避免移动符号链接的目标。")
        output = args.output.expanduser().resolve() if args.output else None
        result.update(organize(lib, args.path.expanduser().resolve(), parse_topics(args.topics),
                               output, single=name == "add_paper", dry_run=args.dry_run))
    return result


def display(args, result):
    items = result.get("items", [])
    if getattr(args, "files_only", False):
        files = [item["path"] for item in items]
        if args.json:
            print(json.dumps(files, ensure_ascii=False))
        else:
            for path in files:
                print(path)
    elif args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.command.startswith("index"):
        print("共 {total} 个文件，已索引 {indexed}，未变动 {skipped}，失败 {0}。".format(
            len(result["errors"]), **result))
    elif args.command.startswith("search"):
        if not items:
            print("没有可用的索引记录。请先导入文件，检查 --db 是否一致。")
        for rank, item in enumerate(items, 1):
            page = f"  第 {item['page']} 页" if "page" in item else ""
            print(f"{rank:02}  {item['score']:.4f}{page}  {item['path']}")
            if "snippet" in item:
                print(f"    {item['snippet']}\n")
    else:
        for item in items:
            print(f"[{item['topic']} · {item['score']:.4f}] {item['path']}  →  {item['destination']}")
        print(f"{'预览' if args.dry_run else '归档'} {len(items)} 篇，失败 {len(result['errors'])}。")
    if not args.json:
        for error in result.get("errors", []):
            print(f"跳过 {error['path']}，{error['error']}", file=sys.stderr)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        html = getattr(args, "html", None)
        if html and (html.suffix.lower() not in {".html", ".htm"} or html.is_symlink()
                     or html.is_dir() or html.resolve() == args.db.expanduser().resolve()):
            raise ValueError("--html 应指向独立的 .html 或 .htm 文件。")
        if html:
            html.parent.mkdir(parents=True, exist_ok=True)
        library = Library(args.db.expanduser(), Encoders(args.device))
        with closing(library.db):
            result = execute(args, library)
        display(args, result)
        if html:
            try:
                write_report(html, result)
            except OSError as exc:
                print(f"命令已执行，但未能写入 HTML 报告：{exc}", file=sys.stderr)
                return 1
        return 1 if result.get("errors") else 0
    except (OSError, ValueError, RuntimeError, sqlite3.Error, ImportError) as exc:
        print(f"运行失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    # Also make redirected results readable on Windows when the system code page is GBK.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
