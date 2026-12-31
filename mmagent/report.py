"""Render search hits and archive operations as a standalone, offline page."""

from base64 import b64encode
from html import escape
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageOps


_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f5f6f2;color:#172c2c;font:16px/1.5 "Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}
main{margin:auto;max-width:1192px;padding:0 4% 32px;overflow-wrap:anywhere}
header,.brand,.heading,.caption,.folder h2,footer{display:flex;align-items:center;gap:12px}
header,.heading,footer{justify-content:space-between}
header{height:74px;border-bottom:1px solid #d6ded8}
.brand{font-size:22px;letter-spacing:-.6px}
.brand svg{width:34px;height:34px}
.mode{font-size:15px;border-left:1px solid #ccd7d1;padding-left:16px;margin-left:4px;letter-spacing:1px;color:#386059}
code,small,.rank,.score{font:14px/1.3 Consolas,monospace}
code,small,footer{color:#59716c}
.heading{padding:26px 0;flex-wrap:wrap}
h1,h2,p{margin:0}
h1{font-size:clamp(24px,2.8vw,34px);line-height:1.4;letter-spacing:-.4px}
.count{font-size:15px;color:#46635e}
.count b{font-size:20px;color:#007668;margin:0 3px}
a{color:inherit;text-decoration:none;display:block}
.tile,.paper,.folder,.empty{background:white;border:1px solid #dce3dd;border-radius:14px;overflow:hidden}
a:hover,a:focus-visible{background:#eef9f4;color:#006960;border-color:#7eb9ac}
.score{color:#007568;font-weight:700;font-size:16px;white-space:nowrap}
.rank{font-size:18px;font-weight:700;color:#087768}
.gallery{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px}
.tile{position:relative}
.tile .rank{position:absolute;top:12px;left:12px;background:#112f30de;color:white;font-size:14px;border-radius:6px;padding:4px 8px}
.tile img,.unavailable{display:block;width:100%;height:202px;object-fit:cover;background:#e7ece9}
.unavailable{display:grid;place-items:center;color:#476960}
.caption{padding:14px 18px;justify-content:space-between}
.caption span{font-size:15px;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.papers,.folders{display:grid;gap:14px}
.paper{display:grid;grid-template-columns:auto minmax(0,1fr) auto;gap:18px;padding:20px 24px}
.paper .rank{padding-top:3px}
.paper h2{font-size:20px;line-height:1.4}
.paper p{margin-top:8px;font-size:16px;color:#475a58;line-height:1.55}
.meta{text-align:right;min-width:76px}
.page{display:block;margin-top:12px;font-size:14px;color:#526862}
.folder{display:grid;grid-template-columns:184px minmax(0,1fr)}
.folder h2{padding:24px;background:#e1efe9;flex-direction:column;align-items:start;justify-content:center;gap:4px;font-size:21px}
.folder svg{width:38px;margin-bottom:4px}
.folder a{display:flex;align-items:center;gap:15px;padding:19px 24px;font-size:17px;font-weight:600;min-height:76px}
.folder a+a{border-top:1px solid #ebeeea}
.folder a span{flex:1}
.folder a small{font-weight:700;color:#b45230;font-size:13px}
.empty{color:#59716c;padding:64px 24px;text-align:center}
footer{font-size:13px;margin-top:21px;flex-wrap:wrap}
@media(max-width:850px){.gallery{grid-template-columns:repeat(2,minmax(0,1fr))}.folder{grid-template-columns:135px minmax(0,1fr)}}
@media(max-width:600px){
  header code{display:none}.gallery,.folder{grid-template-columns:1fr}.heading{padding:20px 0}
  .folder h2{flex-direction:row;align-items:center;justify-content:start;padding:12px 16px;gap:12px}
  .folder svg{width:28px;margin:0}.folder a{padding:15px;gap:10px;font-size:15px}
  .paper{grid-template-columns:auto 1fr;gap:8px;padding:16px}
  .paper h2{font-size:18px}.paper p{font-size:15px}.meta{grid-column:2;display:flex;gap:12px}.page{margin:0}
}
@media print{.tile,.paper,.folder a{break-inside:avoid}body{background:white}main{padding:0}}
"""

_MARK = """<svg viewBox="0 0 36 36" aria-hidden="true">
<rect width="36" height="36" rx="10" fill="#00685e"/>
<path d="M8 26V10l10 11 10-11v16" fill="none" stroke="white" stroke-width="3.5" stroke-linejoin="round"/>
<circle cx="18" cy="10" r="3" fill="#ffbd72"/></svg>"""

_FOLDER = """<svg viewBox="0 0 40 32" aria-hidden="true">
<path d="M1 6Q1 2 5 2H15L20 7H35Q39 7 39 11V26Q39 30 35 30H5Q1 30 1 26Z" fill="#075e56"/>
<rect x="4" y="10" width="32" height="9" rx="2" fill="white"/>
<rect x="1" y="13" width="38" height="17" rx="4" fill="#279788"/></svg>"""


def _thumbnail(path: Path) -> str:
    try:
        with Image.open(path) as image:
            image.thumbnail((840, 840), Image.Resampling.LANCZOS)
            thumb = ImageOps.exif_transpose(image).convert("RGB")
            buffer = BytesIO()
            thumb.save(buffer, format="JPEG", quality=87)
    except (OSError, ValueError, Image.DecompressionBombError):
        return '<div class="unavailable">无法读取缩略图</div>'
    data = b64encode(buffer.getvalue()).decode("ascii")
    return f'<img alt="{escape(path.name)}" src="data:image/jpeg;base64,{data}">'


def _hit(item: dict, rank: int, image: bool) -> str:
    path = Path(item["path"])
    url = escape(path.absolute().as_uri())
    number = f'<span class="rank">{rank:02d}</span>'
    score = f'<b class="score">{item["score"]:.4f}</b>'
    if image:
        return (f'<a class="tile" href="{url}">{number}{_thumbnail(path)}'
                f'<div class="caption"><span>{escape(path.name)}</span>{score}</div></a>')
    page = int(item["page"])
    return (f'<a class="paper" href="{url}#page={page}">{number}'
            f'<div><h2>{escape(path.stem)}</h2><p>{escape(item["snippet"])}</p></div>'
            f'<div class="meta">{score}<span class="page">第 {page} 页</span></div></a>')


def _folders(items: list[dict], topics: list[str], preview: bool) -> str:
    groups = {topic: [] for topic in topics}
    for item in items:
        target = Path(item["destination"])
        path = Path(item["path"]) if preview else target
        link = escape(path.absolute().as_uri())
        groups.setdefault(item["topic"], []).append(
            f'<a href="{link}"><small>PDF</small><span>{escape(target.name)}</span>'
            f'<b class="score">{item["score"]:.4f}</b></a>'
        )
    return "".join(
        f'<section class="folder"><h2>{_FOLDER}{escape(topic)}<small>{len(rows)} 篇</small></h2>'
        f'<div>{"".join(rows)}</div></section>'
        for topic, rows in groups.items() if rows
    )


def write_report(output: Path, result: dict) -> None:
    """Save an HTML report. File links point to the originals on this computer."""
    output = Path(output)
    if output.suffix.lower() not in {".html", ".htm"}:
        raise ValueError("报告文件名应以 .html 或 .htm 结尾")
    command = result["command"]
    items = result["items"]
    mode = {"search_image": "以文搜图", "search_paper": "论文检索",
            "organize_papers": "批量整理", "add_paper": "单篇分类"}[command]
    if command.startswith("search_"):
        image = command == "search_image"
        heading = escape(result["query"])
        count = f'返回 <b>{len(items)}</b> {"张图片" if image else "篇论文"}'
        layout = "gallery" if image else "papers"
        body = "".join(_hit(item, i, image) for i, item in enumerate(items, 1))
        hint = "点击图片查看原图" if image else "点击论文打开对应 PDF 页码"
        metric = "按相似度从高到低排列"
    else:
        preview = result.get("dry_run", False)
        heading = "归档预览" if preview else "论文归档结果"
        layout = "folders"
        body = _folders(items, result.get("topics", []), preview)
        count = f'<b>{len(items)}</b> 篇论文 · <b>{len({i["topic"] for i in items})}</b> 个主题'
        hint = "文件尚未移动，点击文件名打开原文" if preview else "点击文件名打开归档后的 PDF"
        metric = "右侧数值为分类得分"
    if not items:
        layout, body, hint, metric = "empty", "暂无结果", "", ""
    output.parent.mkdir(parents=True, exist_ok=True)
    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{mode} · MultiModel</title><style>{_STYLE}</style></head>
<body><main>
<header><div class="brand">{_MARK}<b>MultiModel</b><b class="mode">{mode}</b></div>
<code>{escape(command)}</code></header>
<div class="heading"><h1>{heading}</h1><div class="count">{count}</div></div>
<div class="{layout}">{body}</div>
<footer><span>{hint}</span><span>{metric}</span></footer>
</main></body></html>
"""
    with NamedTemporaryFile(dir=output.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_text(page, encoding="utf-8")
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)
