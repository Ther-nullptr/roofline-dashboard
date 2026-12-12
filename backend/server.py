"""Serve the Roofline report frontend and expose its data through GET /api/roofline."""

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
from urllib.parse import unquote

from build_roofline_data import add_source_arguments, build_report


ROOT = Path(__file__).resolve().parent.parent
ASSETS = {
    "/fonts/barlow-OFL.txt": "text/plain; charset=utf-8",
    "/fonts/barlow-bold.woff2": "font/woff2",
    "/fonts/barlow-regular.woff2": "font/woff2",
    "/fonts/barlow-semibold.woff2": "font/woff2",
    "/fonts/bricolage-grotesque-OFL.txt": "text/plain; charset=utf-8",
    "/fonts/bricolage-grotesque.woff2": "font/woff2",
    "/index.html": "text/html; charset=utf-8",
    "/blog.html": "text/html; charset=utf-8",
    "/styles.css": "text/css; charset=utf-8",
    "/blog.css": "text/css; charset=utf-8",
    "/language.js": "text/javascript; charset=utf-8",
    "/app.js": "text/javascript; charset=utf-8",
    "/data-client.js": "text/javascript; charset=utf-8",
    "/markdown.js": "text/javascript; charset=utf-8",
    "/blog.js": "text/javascript; charset=utf-8",
}
JSON_TYPE = "application/json; charset=utf-8"


def load_report(args):
    if args.report is not None:
        return json.loads(args.report.read_text(encoding="utf-8"))
    if args.live:
        return build_report(args.mma_run, args.roofline_run, args.aligned_run, args.dispatch_run)
    source = ROOT / "backend" / "roofline.json"
    return json.loads(source.read_text(encoding="utf-8"))


def load_blogs(blogs_dir):
    if not blogs_dir.is_dir():
        return {"posts": []}
    posts = [
        {"file": path.relative_to(blogs_dir).as_posix(), "markdown": path.read_text(encoding="utf-8")}
        for path in sorted(blogs_dir.rglob("*.md"))
        if path.is_file()
    ]
    return {"posts": posts}


def resolve_blog_asset(blogs_root, route):
    rel = unquote(route[len("/blogs/"):]).lstrip("/")
    if not rel:
        return None
    root = blogs_root.resolve()
    target = (root / rel).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return None
    if not target.is_file():
        return None
    mime, _ = mimetypes.guess_type(target.name)
    if target.suffix.lower() == ".md":
        content_type = "text/markdown; charset=utf-8"
    elif mime and mime.startswith("text/"):
        content_type = f"{mime}; charset=utf-8"
    else:
        content_type = mime or "application/octet-stream"
    return (content_type, target.read_bytes())


def make_server(host, port, report, frontend, blogs_dir=None):
    blogs_root = blogs_dir if blogs_dir is not None else ROOT / "blogs"
    reports = report.get("devices", [report]) if isinstance(report, dict) else []
    if not isinstance(reports, list) or not reports or not all(
        isinstance(item, dict) and "ceilings" in item and "operators" in item for item in reports
    ):
        raise ValueError("Each roofline report must contain ceilings and operators")
    if "devices" in report:
        ids = set()
        for item in reports:
            hardware = item.get("hardware")
            if not isinstance(hardware, dict) or not all(
                isinstance(hardware.get(key), str) and hardware[key].strip() for key in ("id", "name")
            ):
                raise ValueError("Each device needs hardware.id and hardware.name")
            device_id = hardware["id"].strip()
            if device_id in ids:
                raise ValueError(f"Duplicate hardware.id: {device_id}")
            ids.add(device_id)
    assets = {
        route: (content_type, (frontend / route[1:]).read_bytes())
        for route, content_type in ASSETS.items()
    }
    assets["/"] = assets["/index.html"]
    assets["/blog"] = assets["/blog.html"]
    assets["/blog/"] = assets["/blog.html"]
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    assets["/api/roofline"] = (JSON_TYPE, payload)
    missing = b'{"error":"Not found"}'

    class RooflineHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.serve_resource(include_body=True)

        def do_HEAD(self):
            self.serve_resource(include_body=False)

        def serve_resource(self, *, include_body):
            route = self.path.partition("?")[0]
            if route == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return
            if route == "/api/blogs":
                blog_payload = json.dumps(
                    load_blogs(blogs_root), ensure_ascii=False, allow_nan=False, separators=(",", ":")
                ).encode("utf-8")
                asset = (JSON_TYPE, blog_payload)
            elif route.startswith("/blogs/"):
                asset = resolve_blog_asset(blogs_root, route)
            else:
                asset = assets.get(route)
            status = HTTPStatus.OK if asset else HTTPStatus.NOT_FOUND
            content_type, body = asset or (JSON_TYPE, missing)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            if include_body:
                self.wfile.write(body)

    return ThreadingHTTPServer((host, port), RooflineHandler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Address to listen on")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    parser.add_argument("--report", type=Path, help="Serve an existing roofline JSON file")
    parser.add_argument("--live", action="store_true", help="Build report live from run directories")
    add_source_arguments(parser)
    args = parser.parse_args(argv)

    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    try:
        report = load_report(args)
        with make_server(args.host, args.port, report, ROOT / "frontend") as service:
            print(f"Roofline Report: http://{args.host}:{service.server_port}/", flush=True)
            print(f"Optimization Blog: http://{args.host}:{service.server_port}/blog.html", flush=True)
            print(f"JSON API: http://{args.host}:{service.server_port}/api/roofline", flush=True)
            try:
                service.serve_forever()
            except KeyboardInterrupt:
                pass
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Cannot serve roofline report: {error}\n")


if __name__ == "__main__":
    main()
