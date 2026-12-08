"""Package the Roofline frontend and a single- or multi-device JSON report as one HTML file."""

import argparse
import base64
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"


def build_page(report):
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    css = (FRONTEND / "styles.css").read_text(encoding="utf-8")

    def inline_font(match):
        data = (FRONTEND / match[1]).read_bytes()
        return 'url("data:font/woff2;base64,' + base64.b64encode(data).decode("ascii") + '")'

    css = re.sub(r'url\("(fonts/[\w-]+\.woff2)"\)', inline_font, css)
    licenses = [p.read_text(encoding="utf-8") for p in sorted((FRONTEND / "fonts").glob("*-OFL.txt"))]
    css = "".join("/*\n" + license_text + "\n*/\n" for license_text in licenses) + css
    html = html.replace('<link rel="stylesheet" href="styles.css">', "<style>\n" + css + "</style>")
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")

    def inline_script(match):
        code = (FRONTEND / match[1]).read_text(encoding="utf-8")
        return "<script>\n" + code + "\n</script>"

    html = re.sub(r'<script src="([\w-]+\.js)"></script>', inline_script, html)
    return html.replace("</main>", '</main>\n  <script type="application/json" id="roofline-data">' + payload + "</script>", 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "backend" / "roofline.json")
    parser.add_argument("--output", type=Path, default=ROOT / "roofline_report.html")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    args.output.write_text(build_page(report), encoding="utf-8")


if __name__ == "__main__":
    main()
