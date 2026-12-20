#!/usr/bin/env python3
"""GPU regression for DeepSeek slot-to-slot prefix copies. Pass ENGINE MODEL.basalt [ENGINE ARGS...]."""
import sys
import tempfile
from pathlib import Path

from batch_stop_test import Engine
from prompt_yield_test import solo


def fixture(name):
    path = Path(__file__).resolve().parents[2] / "data" / "bench" / "deepseek41" / (name + ".ids")
    return [int(t) for t in path.read_text().replace(",", " ").split()]


def main():
    engine, model, *extra = sys.argv[1:]
    # Odd boundary: the partial compressor group must come from the checkpoint,
    # even when the source has already completed it with a different suffix.
    root = [t for t in fixture("prefill") if t != 9][:2049]
    first = root + [9, 12] + fixture("conv") + [9, 13, 5]
    second = root + [9, 12] + fixture("struct") + [9, 13, 5]
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "engine.log"
        eng = Engine([engine, "--model", model, "--serve", "--max-running", "2", "--prompt-cache", "4",
                      "--prompt-cache-root", "2048", "--turn-token", "9", "--max-context", "8192",
                      "--spec", "0", "--no-prompt-skip", *extra], log)
        try:
            n, reference = solo(eng, 0, first)
            assert n == 0 and reference, (n, reference)
            n, other = solo(eng, 1, second)
            assert n == len(root) and other, (n, other)
            n, replay = solo(eng, 0, first)
            assert n >= len(root) and replay == reference, (n, replay, reference)
            changed = [8] + first[1:]
            n, _ = solo(eng, 0, changed)
            assert n == 0, n
            n, copied = solo(eng, 0, first)
            assert n == len(root) and copied == reference, (n, copied, reference)
            n, replay = solo(eng, 1, second)
            assert n >= len(root) and replay == other, (n, replay, other)
            assert "gave back" in log.read_text(errors="replace")
        finally:
            eng.stop()
    print("DeepSeek prefix reuse in both directions and independent greedy continuations passed")


if __name__ == "__main__":
    main()
