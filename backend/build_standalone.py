"""Package the Roofline frontend and a single- or multi-device JSON report as one HTML file."""

import argparse
import base64
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"


def _inline_assets(html):
    def inline_font(match):
        data = (FRONTEND / match[1]).read_bytes()
        return 'url("data:font/woff2;base64,' + base64.b64encode(data).decode("ascii") + '")'

    licenses = [p.read_text(encoding="utf-8") for p in sorted((FRONTEND / "fonts").glob("*-OFL.txt"))]
    license_header = "".join("/*\n" + license_text + "\n*/\n" for license_text in licenses)

    def inline_style(match):
        css = (FRONTEND / match[1]).read_text(encoding="utf-8")
        css = re.sub(r'url\("(fonts/[\w-]+\.woff2)"\)', inline_font, css)
        if match[1] == "styles.css":
            css = license_header + css
        return "<style>\n" + css + "</style>"

    def inline_script(match):
        code = (FRONTEND / match[1]).read_text(encoding="utf-8")
        return "<script>\n" + code + "\n</script>"

    html = re.sub(r'<link rel="stylesheet" href="([\w-]+\.css)">', inline_style, html)
    html = re.sub(r'<script src="([\w-]+\.js)"></script>', inline_script, html)
    return html


def build_page(report):
    html = _inline_assets((FRONTEND / "index.html").read_text(encoding="utf-8"))
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return html.replace("</main>", '</main>\n  <script type="application/json" id="roofline-data">' + payload + "</script>", 1)


def build_blog_page(blogs_dir=ROOT / "blogs"):
    html = _inline_assets((FRONTEND / "blog.html").read_text(encoding="utf-8"))
    posts = [
        {"file": path.relative_to(blogs_dir).as_posix(), "markdown": path.read_text(encoding="utf-8")}
        for path in sorted(blogs_dir.rglob("*.md"))
        if path.is_file()
    ]
    payload = json.dumps(posts, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return html.replace("</main>", '</main>\n  <script type="application/json" id="blog-posts-data">' + payload + "</script>", 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "backend" / "roofline.json")
    parser.add_argument("--output", type=Path, default=ROOT / "roofline_report.html")
    parser.add_argument("--blog-output", type=Path, help="Optional output path for standalone optimization blog HTML")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    args.output.write_text(build_page(report), encoding="utf-8")
    if args.blog_output is not None:
        args.blog_output.write_text(build_blog_page(), encoding="utf-8")


if __name__ == "__main__":
    main()
