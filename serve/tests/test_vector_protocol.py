"""A real ProcessEngine talking to a synthetic resident process. No model or device."""
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from serve.engine.errors import EngineError, EngineDied
from serve.engine.process import ProcessEngine
from serve.reasoning_vector import resolve_vector_effort


CHILD = r"""
import sys
from pathlib import Path

directory = Path(sys.argv[1])
mode = (directory / "mode").read_text()
if mode != "old":
    print("INFO decode_cvec=1")
if mode != "solo":
    print("INFO batch_slots=2 continuous=1 slot0_solo=1 slot_cache=1")
print("READY 4096 stop", flush=True)
sizes = [0, 0]
for line in sys.stdin:
    fields = line.split()
    op = fields[0]
    if op == "QUIT":
        break
    if op == "PROMPTI":
        n = len(fields[-1].split(","))
        print("PROMPT 1", n, flush=True)
    if op == "PMATCH":
        print("PMATCH 1", *(f"{n}:{n}" for n in sizes), flush=True)
    if op in ("BGEN", "GEN"):
        with (directory / "keys").open("a") as log:
            print(op, next((k for k in fields if k.startswith("cvec=")), "default"), file=log)
        if op == "GEN":
            print("T 41")
            print("DONE 1 4 1 1 length 0 0 0", flush=True)
            continue
        b = int(fields[1])
        print(f"DONE 0 {n} 1 0 length 0 0 0", flush=True)
        if mode == "fail":
            print("ERR direction activation failed", flush=True)
            sys.exit(1)
        print("BADM", b, 2)
        print("BT", b, 41, 42)
        sizes[b] = n - 1 if "cvec=1" in fields else n + 1
        print("BDONE", b, 2, "length", 1, flush=True)
"""


class NativeProtocol(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        script = self.directory / "child.py"
        script.write_text(CHILD)
        self.mode = self.directory / "mode"
        self.keys = self.directory / "keys"
        real = subprocess.Popen
        stub = patch.object(subprocess, "Popen", lambda cmd, **kw: real(
            [sys.executable, str(script), str(self.directory)], **kw))
        stub.start()
        self.addCleanup(stub.stop)
        self.engine = ProcessEngine("basalt", ["--max-running", "2"], lazy=True)
        self.addCleanup(self.engine.close)
        self.request = resolve_vector_effort({"reasoning_effort": "refusal"})

    def start(self, mode):
        self.mode.write_text(mode)
        self.engine.restart(tries=1)

    def generate(self):
        return [t for t in self.engine.generate([1, 2, 3, 4], 2, self.request, threading.Event()) if t is not None]

    def test_effective_child_after_lazy_load_and_restart(self):
        self.start("batch")
        e = self.engine
        epoch = list(e.slot_epoch)
        self.assertEqual(self.generate(), [41, 42])
        self.assertFalse(any(e.slot_busy))
        self.assertNotEqual(epoch, e.slot_epoch)
        handle, _ = e._hold_prompt([1, 2, 3, 4, 41, 42], None)
        meet, _ = e._meet(handle, e.gen)
        self.assertEqual(sorted(meet), [0, 3])
        self.assertEqual(sorted(e.slot_held), [0, 3])
        e._send(f"PFREE {handle}")
        self.start("old")
        with self.assertLogs("serve.reasoning_vector"):
            self.assertEqual(self.generate(), [41, 42])
        self.start("solo")
        self.assertEqual(self.generate(), [41])
        self.assertEqual(self.keys.read_text().splitlines(), ["BGEN cvec=1", "BGEN cvec=0", "GEN cvec=1"])

    def test_error_after_prompt_before_admission(self):
        self.start("fail")
        with self.assertRaises((EngineError, EngineDied)):
            self.generate()
        self.assertFalse(any(self.engine.slot_busy))
        self.start("old")
        with self.assertLogs("serve.reasoning_vector"):
            self.assertEqual(self.generate(), [41, 42])
        self.assertEqual(self.keys.read_text().splitlines(), ["BGEN cvec=1", "BGEN cvec=0"])
