"""Print local HTML and KaTeX as a vector A4 document."""

import base64
import os
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
from html import escape
from pathlib import Path
from secrets import token_urlsafe

import pymupdf as fitz
from fastapi import HTTPException, Response
from fastapi.responses import HTMLResponse


FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
PAGE_WIDTH = 595.28
PAGE_HEIGHT = 841.89
_FONT_SOURCES = re.compile(r'src:url\(fonts/([\w-]+\.woff2)\) format\("woff2"\)[^;}]+')
NOT_READY_MARK = "HIT_PDF_RENDER_NOT_READY"

PRINT_CSS = """
@page { size: A4 portrait; margin: 16mm 15mm 18mm 15mm; }
* { box-sizing: border-box; }
html { color-scheme: light; }
body { margin: 0; color: #151515; background: #fff; font-family: "Noto Sans SC", "Microsoft YaHei", SimSun, sans-serif;
       font-size: 10pt; line-height: 1.62; font-variant-numeric: tabular-nums; }
h1, h2, h3, p { margin: 0; }
h1 { margin-bottom: 3mm; font-size: 19pt; line-height: 1.32; }
h2 { margin-top: 6mm; margin-bottom: 2.8mm; font-size: 13pt; }
h3 { margin-bottom: 1.4mm; font-size: 11pt; }
p { margin-bottom: 1.5mm; }
h1, h2, h3 { break-after: avoid; }
li { margin-bottom: 1mm; }
table { border-collapse: collapse; width: 100%; }
th, td { padding: 1.5mm 2mm; border: .65pt solid #606060; text-align: left; }
thead { display: table-header-group; }
tr, .avoid-break { break-inside: avoid; }
.math-text { white-space: pre-wrap; overflow-wrap: anywhere; }
.math-text .katex { white-space: normal; font-size: 1.06em; }
.math-text .math-inline { display: inline; overflow: visible; padding-inline: .06em; }
.math-text .math-inline .katex { font-size: 1.04em; line-height: 1; }
.katex-display { margin: .45em 0; }
.meta { color: #454545; font-size: 9pt; }
.print-toolbar { display: none; }
@media screen {
  body { max-width: 210mm; margin: 0 auto; padding: 16mm 15mm 18mm; }
  .print-toolbar { display: flex; gap: 1em; align-items: center; margin-bottom: 20px; }
  .print-toolbar button { border: 1px solid #737373; background: #f1f1f1; color: #151515;
                          border-radius: 8px; padding: .5em 1em; cursor: pointer; font: inherit; }
}
"""
PRINT_CSS += f'@media print {{ html:not([data-print-ready]) body::before {{ content: "{NOT_READY_MARK}"; }} }}'

RENDER_MATH = """
if (!window.katex) throw new Error('KaTeX is unavailable')
for (const element of document.querySelectorAll('.math-text')) {
  const content = document.createDocumentFragment()
  for (const piece of parseMath(element.textContent)) {
    if (typeof piece === 'string') { content.append(piece); continue }
    const formula = document.createElement('span')
    if (!piece.display) formula.className = 'math-inline'
    try {
      if (!piece.latex || piece.latex.length > 1200) throw new Error()
      katex.render(piece.latex, formula, {
        displayMode: piece.display, output: 'html', trust: false, strict: 'ignore',
        maxExpand: 100, maxSize: 10, throwOnError: true,
      })
    } catch {
      formula.textContent = '〔公式暂未排版〕'
    }
    content.append(formula)
  }
  element.replaceChildren(content)
}
const printButton = document.querySelector('[data-print]')
document.fonts.ready.then(() => {
  document.documentElement.dataset.printReady = ''
  printButton.disabled = false
  printButton.addEventListener('click', () => window.print())
})
"""


@lru_cache(maxsize=1)
def _assets():
    directory = FRONTEND / "node_modules" / "katex" / "dist"

    def embed_font(match):
        data = (directory / "fonts" / match[1]).read_bytes()
        return f'src:url(data:font/woff2;base64,{base64.b64encode(data).decode("ascii")}) format("woff2")'

    try:
        css = _FONT_SOURCES.sub(embed_font, (directory / "katex.min.css").read_text(encoding="utf-8"))
        katex = (directory / "katex.min.js").read_text(encoding="utf-8")
        formatter = (FRONTEND / "src" / "math-format.js").read_text(encoding="utf-8")
    except OSError:
        raise HTTPException(503, "PDF 排版资源未安装。请在项目根目录运行 npm.cmd --prefix frontend ci。") from None
    return css, katex, formatter


def math_text(value):
    """Escape untrusted notes; the browser formats only this safe text node."""
    return escape(str(value) if value is not None else "")


def html_document(title, body_html, *, css=""):
    """Build print HTML from trusted markup with escaped text values."""
    katex_css, katex_js, formatter = _assets()
    nonce = token_urlsafe(18)
    policy = f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'unsafe-inline'; font-src data:; base-uri 'none'; form-action 'none'"
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="{policy}">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<style>{katex_css}\n{PRINT_CSS}\n{css}</style></head>
<body><div class="print-toolbar"><button type="button" data-print disabled>打开 A4 打印</button>
<span class="meta">选择 A4 纵向，可打印或另存为 PDF。</span></div>
{body_html}
<script nonce="{nonce}">{katex_js}</script>
<script nonce="{nonce}" type="module">{formatter}\n{RENDER_MATH}</script></body></html>'''


def find_chromium():
    for name in ("msedge", "chrome", "chromium", "chromium-browser", "google-chrome"):
        if found := shutil.which(name):
            return found
    for key in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        if base := os.environ.get(key):
            for name in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
                candidate = Path(base) / name
                if candidate.is_file():
                    return str(candidate)
    return None


def _page_marks(document, header):
    for index, page in enumerate(document, start=1):
        if abs(page.rect.width - PAGE_WIDTH) > 2 or abs(page.rect.height - PAGE_HEIGHT) > 2:
            raise ValueError("Expected an A4 page")
        left = 15 * 72 / 25.4
        right = page.rect.width - left
        options = {"fontname": "china-s", "fontsize": 8.5, "color": (0.24, 0.24, 0.24)}
        page.insert_textbox(fitz.Rect(left, 17, right, 33), header, **options)
        page.insert_textbox(fitz.Rect(left, page.rect.height - 32, right, page.rect.height - 15),
                            f"第 {index} 页 / 共 {len(document)} 页", align=fitz.TEXT_ALIGN_CENTER, **options)


def render_pdf(document_html, header):
    browser = find_chromium()
    if not browser:
        raise HTTPException(503, "未找到 Edge 或 Chrome。可打开 A4 打印预览，使用浏览器打印。")
    try:
        with tempfile.TemporaryDirectory(prefix="hit-print-") as working:
            root = Path(working)
            html = root / "print.html"
            pdf = root / "print.pdf"
            html.write_text(document_html, encoding="utf-8")
            subprocess.run(
                [browser, "--headless", f"--user-data-dir={root / 'profile'}", "--no-first-run",
                 "--no-default-browser-check", "--disable-background-networking", "--disable-extensions",
                 "--no-pdf-header-footer", "--virtual-time-budget=5000", f"--print-to-pdf={pdf}", html.as_uri()],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=40,
            )
            with fitz.open(pdf) as document:
                if not len(document) or NOT_READY_MARK in document[0].get_text():
                    raise ValueError("Formula rendering did not finish")
                _page_marks(document, header)
                return document.tobytes(garbage=4, deflate=True)
    except (subprocess.SubprocessError, OSError, RuntimeError, ValueError):
        raise HTTPException(503, "本机生成 PDF 失败。可打开 A4 打印预览，使用浏览器打印。") from None


def export_document(document_html, header, filename, *, format="pdf"):
    headers = {"Cache-Control": "no-store"}
    if format == "html":
        return HTMLResponse(document_html, headers=headers)
    headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    return Response(render_pdf(document_html, header), media_type="application/pdf", headers=headers)
