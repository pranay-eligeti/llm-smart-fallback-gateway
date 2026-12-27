"""Exercise network failover with two independently stoppable fixture servers."""
import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from gateway import Gateway, Provider, make_server


def fixture(name):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            payload = json.dumps({"choices":[{"message":{"role":"assistant","content":f"Fixture response: {name}"}}],
                                  "usage":{"prompt_tokens":12,"completion_tokens":5}}).encode()
            self.send_response(200)
            self.send_header("Content-Length",str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(("127.0.0.1",0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def run(log="runs/fixture_events.jsonl"):
    a,b = fixture("primary"),fixture("secondary")
    servers = [a,b]
    providers = [Provider("fixture-"+n,f"http://127.0.0.1:{s.server_port}/v1/chat/completions","fixture",input_price=0,output_price=0)
                 for n,s in zip(("primary","secondary"),servers)]
    server = make_server(Gateway(providers,log),{"demo-key":"demo"},port=0)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    def request():
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
              json.dumps({"messages":[{"role":"user","content":"Hello"}]}).encode(),
              {"Content-Type":"application/json","Authorization":"Bearer demo-key"})
        return json.load(urllib.request.urlopen(req))["gateway"]["provider"]
    try:
        first = request()
        a.shutdown()
        a.server_close()
        second = request()
        assert (first,second)==("fixture-primary","fixture-secondary")
        return first,second
    finally:
        server.shutdown()
        server.server_close()
        b.shutdown()
        b.server_close()


if __name__ == "__main__":
    print("Fixture only; primary -> shut down -> secondary:", run())
