import json
import tempfile
import unittest
from pathlib import Path
from demo import run, fixture
from gateway import Gateway, Provider


class GatewayTests(unittest.TestCase):
    def test_real_http_fixture_failover(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"log.jsonl"
            self.assertEqual(run(path), ("fixture-primary","fixture-secondary"))
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([r["status"] for r in rows], ["ok","error","ok"])
            self.assertEqual(rows[1]["request_id"], rows[2]["request_id"])

    def test_budget_denial(self):
        with tempfile.TemporaryDirectory() as d:
            g = Gateway([],Path(d)/"log",token_budget=1)
            self.assertEqual(g.chat("team",[{"role":"user","content":"hello"}])[0],429)

    def test_failure(self):
        with tempfile.TemporaryDirectory() as d:
            g = Gateway([],Path(d)/"log")
            self.assertEqual(g.chat("team",[])[0],503)

if __name__=="__main__":
    unittest.main()
