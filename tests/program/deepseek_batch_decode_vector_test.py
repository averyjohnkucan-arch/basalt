#!/usr/bin/env python3
"""GPU regression for DeepSeek 1214 multi-slot neutral prefill + decode-only steering + rewind.

Pass: ENGINE MODEL.basalt VECTOR.gguf [ENGINE ARGS...]
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from batch_stop_test import Engine


def fixture(name: str) -> list[int]:
    path = Path(__file__).resolve().parents[2] / "data" / "bench" / "deepseek41" / (name + ".ids")
    return [int(t) for t in path.read_text().replace(",", " ").split()]


def bgen_admit(eng: Engine, slot: int, ids: list[int], max_new: int, cvec: int,
               other_toks: dict[int, list[int]] | None = None,
               other_done: set[int] | None = None) -> tuple[int, list[int], bool]:
    eng.send(f"BGEN {slot} {max_new} cvec={cvec} {','.join(map(str, ids))}")
    reused = -1
    toks: list[int] = []
    while True:
        f = eng.read().split()
        if f[0] == "REUSED":
            reused = int(f[1])
        elif f[0] == "T":
            toks.append(int(f[1]))
        elif f[0] == "BT":
            b = int(f[1])
            got = [int(x) for x in f[2:]]
            if b == slot:
                toks.extend(got)
            elif other_toks is not None:
                other_toks.setdefault(b, []).extend(got)
        elif f[0] == "BDONE":
            b = int(f[1])
            if other_done is not None:
                other_done.add(b)
        elif f[0] == "BADM":
            assert int(f[1]) == slot, f
            cont = int(f[2]) != 0
            return reused, toks, cont


def bgen_run(eng: Engine, slot: int, ids: list[int], max_new: int, cvec: int) -> tuple[int, list[int]]:
    reused, toks, cont = bgen_admit(eng, slot, ids, max_new, cvec)
    if not cont:
        return reused, toks
    while True:
        f = eng.read().split()
        if f[0] == "BT" and int(f[1]) == slot:
            toks.extend(int(x) for x in f[2:])
        elif f[0] == "BDONE" and int(f[1]) == slot:
            return reused, toks


def main() -> None:
    engine, model, vector, *extra = sys.argv[1:]
    root = [t for t in fixture("prefill") if t != 9][:2049]
    first = root + [9, 12] + fixture("conv") + [9, 13, 5]
    second = root + [9, 12] + fixture("struct") + [9, 13, 5]
    max_new = 8

    with tempfile.TemporaryDirectory(prefix="basalt_ds_batch_cvec_") as tmp:
        log = Path(tmp) / "engine.log"
        eng = Engine(
            [
                engine,
                "--model", model,
                "--serve",
                "--max-running", "2",
                "--prompt-cache", "4",
                "--prompt-cache-root", "2048",
                "--turn-token", "9",
                "--max-context", "8192",
                "--spec", "0",
                "--no-prompt-skip",
                "--control-vector-scaled", f"{vector}:6.0",
                "--control-vector-layer-range", "14", "32",
                "--cvec-mode", "add",
                *extra,
            ],
            log,
        )
        try:
            # 1. Warm neutral prefill on slot 0 establishes shared root + turn checkpoint,
            #    then capture warm solo reference from the neutral checkpoint.
            r0, _ = bgen_run(eng, 0, first, max_new, cvec=0)
            assert r0 == 0, r0
            r0w, ref_first = bgen_run(eng, 0, first, max_new, cvec=0)
            assert r0w == len(first) - 1 and len(ref_first) == max_new, (r0w, len(first) - 1, len(ref_first))

            # 2. Steered request on slot 1 reuses neutral root from slot 0 (no cold miss!).
            r1, steered_second = bgen_run(eng, 1, second, max_new, cvec=1)
            assert r1 == len(root) and len(steered_second) == max_new, (r1, len(root), len(steered_second))

            # 3. Neutral request on slot 1 reuses slot 1's rewound neutral turn checkpoint.
            r2, ref_second = bgen_run(eng, 1, second, max_new, cvec=0)
            assert r2 == len(second) - 1 and len(ref_second) == max_new, (r2, len(second) - 1, len(ref_second))
            assert steered_second != ref_second, "decode-only steering did not alter batch output on second"

            # 4. Steered request on slot 0 reuses neutral turn checkpoint of first, steers decode, then rewinds.
            r3, steered_first = bgen_run(eng, 0, first, max_new, cvec=1)
            assert r3 >= len(root) and len(steered_first) == max_new, (r3, len(root), len(steered_first))
            assert steered_first != ref_first, "decode-only steering did not alter batch output on first"

            # 5. Neutral replay on slot 0 after steered turn must be byte-identical to ref_first.
            r4, replay_first = bgen_run(eng, 0, first, max_new, cvec=0)
            assert r4 == len(first) - 1 and replay_first == ref_first, (r4, len(first) - 1, replay_first, ref_first)

            # 6. Concurrent mixed batch: slot 0 neutral (cvec=0) + slot 1 steered (cvec=1) in the same rounds.
            toks_by_slot: dict[int, list[int]] = {}
            done_slots: set[int] = set()
            rc0, t0, cont0 = bgen_admit(eng, 0, first, max_new, cvec=0)
            assert rc0 == len(first) - 1 and cont0, (rc0, cont0)
            toks_by_slot[0] = t0
            rc1, t1, cont1 = bgen_admit(eng, 1, second, max_new, cvec=1, other_toks=toks_by_slot, other_done=done_slots)
            assert rc1 == len(second) - 1 and cont1, (rc1, cont1)
            toks_by_slot[1] = t1
            while len(done_slots) < 2:
                f = eng.read().split()
                if f[0] == "BT":
                    toks_by_slot.setdefault(int(f[1]), []).extend(int(x) for x in f[2:])
                elif f[0] == "BDONE":
                    done_slots.add(int(f[1]))
            assert toks_by_slot[0] != steered_first and toks_by_slot[0][:4] == ref_first[:4], (toks_by_slot[0], ref_first)
            assert toks_by_slot[1] != ref_second, (toks_by_slot[1], ref_second)

            # 7. Post-concurrent neutral replay on slot 1 must still be byte-identical to ref_second.
            r5, replay_second = bgen_run(eng, 1, second, max_new, cvec=0)
            assert r5 == len(second) - 1 and replay_second == ref_second, (r5, len(second) - 1, replay_second, ref_second)

            log_text = log.read_text(errors="replace")
            assert "gave back" in log_text, "missing cross-slot checkpoint copy log line"
        finally:
            eng.stop()
    print("DeepSeek multi-slot neutral prefill, decode-only steering, concurrent mixed batch, and neutral rewind passed")


if __name__ == "__main__":
    main()
