"""Loopback-only entrypoints for the local demo."""
import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .run_local import DEMO_UPSTREAM, PORTS, credentials_path, local_upstream, require_upstream

WEBSITE = b"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>Local Demo Website</title><style>
body{font:16px system-ui;background:#fff;color:#111827;margin:10vh auto;padding:20px;max-width:640px}
a,button{color:#fff;background:#1d4ed8;padding:10px 14px;border:0;border-radius:8px;
text-decoration:none;font:inherit;display:inline-block;cursor:pointer;margin:6px 5px 5px 0}
a:hover,button:hover{background:#1e40af}
:focus-visible{outline:2px solid #2563eb;outline-offset:3px}
p{color:#475569} input{font:inherit;padding:8px;border-radius:6px;border:1px solid #94a3b8} form{margin-top:20px}
</style><main><h1>Local Demo Website</h1>
<p>Use the links or form to send a request through the SecBERT gateway.</p>
<a href="/demo/health">Send normal GET</a>
<a href="/demo/alert">Send alternative GET</a>
<form method="post" action="/demo/message"><label>Test message
<input name="message" value="Hello from the demo" maxlength="120" required></label>
<button>Send POST</button></form></main></html>"""


class DemoWebsite(BaseHTTPRequestHandler):
    def send_content(self, content, status=200, mime="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(content)

    def send_data(self, value, status=200):
        self.send_content(json.dumps(value).encode(), status)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self.send_content(WEBSITE, mime="text/html; charset=utf-8")
        elif path == "/demo/health":
            self.send_data({"upstream": "ok", "method": self.command})
        elif path == "/demo/alert":
            self.send_data({"upstream": "ok", "method": self.command})
        else:
            self.send_data({"error": "not found"}, 404)

    do_HEAD = do_GET

    def do_POST(self):
        if urlsplit(self.path).path != "/demo/message":
            self.send_data({"error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if not 0 <= length <= 1024 * 1024:
            self.send_data({"error": "invalid body size"}, 413)
            return
        self.send_data({"upstream": "ok", "method": "POST", "received_bytes": len(self.rfile.read(length))})

    def log_message(self, *_args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=PORTS)
    parser.add_argument("--upstream", type=local_upstream, help="Local HTTP origin for the gateway.")
    args = parser.parse_args()
    component = args.component
    if args.upstream and component != "gateway":
        parser.error("--upstream is only used by the gateway.")

    port = PORTS[component]
    if component == "website":
        with ThreadingHTTPServer(("127.0.0.1", port), DemoWebsite) as website:
            print(f"Test website: {DEMO_UPSTREAM}", flush=True)
            website.serve_forever()
        return

    gateway = component == "gateway"
    if gateway:
        try:
            upstream = args.upstream or local_upstream(os.environ.get("GATEWAY_UPSTREAM", DEMO_UPSTREAM))
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
        require_upstream(upstream)
        os.environ["GATEWAY_UPSTREAM"] = upstream

    credential_path = credentials_path()
    if not os.environ.get("DJANGO_SECRET_KEY"):
        if not credential_path.is_file():
            parser.error("Initialize the demo first with python -m soc_demo.run_local --init-only.")
        os.environ["DJANGO_SECRET_KEY"] = json.loads(credential_path.read_text(encoding="utf-8"))["secret"]

    from django.core.wsgi import get_wsgi_application
    from django.conf import settings
    from waitress import serve

    os.environ["DJANGO_SETTINGS_MODULE"] = (
        "soc_demo.ingress_settings" if gateway else "soc_demo.settings"
    )
    application = get_wsgi_application()
    from .request_content import start_cleanup
    start_cleanup()
    if gateway:
        from .detection import verify_model
        from .models import Event

        print("Loading SecBERT...", flush=True)
        verify_model()
        print("SecBERT ready.", flush=True)
        Event.objects.filter(detection_status="pending").update(detection_status="unknown")
        Event.objects.filter(action="processing").update(action="error", reason="gateway_restarted")
    limit = settings.GATEWAY_MAX_BODY if gateway else 16 * 1024
    host = "127.0.0.1" if gateway else "localhost"
    print(f"{component.title()}: http://{host}:{port}/", flush=True)
    serve(application, host="127.0.0.1", port=port,
          max_request_body_size=limit + 1)


if __name__ == "__main__":
    main()
