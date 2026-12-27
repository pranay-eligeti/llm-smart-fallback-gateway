"""A second Ollama-compatible endpoint under our control, used to stage a real outage.

It forwards /api/chat and /api/tags to an Ollama instance. Killing this process makes
the gateway's primary endpoint genuinely unreachable (TCP refused) without stopping
an Ollama service that other programs on the machine are using.
"""
import argparse
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def make_server(upstream, host="127.0.0.1", port=8111):
    class Handler(BaseHTTPRequestHandler):
        timeout = 30

        def forward(self, body=None):
            if self.path not in ("/api/chat", "/api/tags"):
                return self.send_error(404)
            request = urllib.request.Request(upstream + self.path, body,
                                             {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    status, data = response.status, response.read()
            except urllib.error.HTTPError as exc:
                status, data = exc.code, exc.read()
            except OSError:
                return self.send_error(502)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.forward()

        def do_POST(self):
            self.forward(self.rfile.read(int(self.headers.get("Content-Length", "0"))))

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8111)
    parser.add_argument("--upstream", default="http://127.0.0.1:11434")
    args = parser.parse_args()
    server = make_server(args.upstream, port=args.port)
    print(f"forwarding http://127.0.0.1:{args.port} -> {args.upstream}", flush=True)
    server.serve_forever()
