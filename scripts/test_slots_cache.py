"""CPU regression for the Tiny smoke protocol. Run with python3 -m unittest scripts.test_slots_cache."""
from collections import deque
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import slots


# Keep the failing prompt's lengths and mismatch, with synthetic payloads.
ROWS = [(key, [i] * cut + [157151, 8469, 7342, 5468, 157152, 198, 156903, 156904])
        for i, (key, cut) in enumerate(zip(("a", "b", "a00867", "d"), (276, 293, 78, 160)))]
RAW = [[i] * 19 + [11344] + [i] * 44 for i in range(4)]


class Protocol(contextlib.AbstractContextManager):
    """Simulate two prefill shapes, live continuation and rewind over GEN and BGEN."""
    returncode = 0

    def __init__(self, cmd, *, stderr, fault=None, **kwargs):
        self.stdin = self.stdout = self
        self.last = "--turn-token" in cmd
        self.fault = fault if Path(stderr.name).name == "cache.stderr" else None
        self.live = {}
        self.pending = []
        n = 4 if "--max-running" in cmd else 1
        self.lines = deque([f"INFO batch_slots={n} context=4096 spec=0 eos_ids=156895 kv=nvfp4 "
                            "host_weight_bytes=0 host_embedding_bytes=0 spill_bytes=0 lookup=0", "READY"])

    def write(self, line):
        args = line.split()
        batch = args.pop(0) == "BGEN"
        slot = int(args.pop(0)) if batch else 0
        limit = int(args[0])
        pre = list(map(int, args[-1].split(",")))
        i = pre[0]
        prompt = ROWS[i][1]
        end = len(prompt) - 1
        turn = end if self.last else len(prompt) - 8
        answer = RAW[i].copy()
        if not self.last and i == 2:
            answer[19] = 259
        offset = len(pre) - len(prompt)
        if offset:
            assert self.live[slot] == pre[:-1]
            reused = len(pre) - 1
            if i == 2 and self.fault == "live":
                answer[19] = 11344
        elif self.live.get(slot, [])[:len(prompt)] == prompt:
            reused = turn
            if i == 2 and self.fault == "replay":
                answer[19] = 11344
            if i == 2 and self.fault == "miss":
                reused = 0
        else:
            reused = 0
        for pos in sorted({turn, end}):
            if pos > reused:
                self.lines.extend([f"PP {pos} {len(pre)}"] * 2)
        ids = answer[offset:offset + limit]
        self.live[slot] = pre + ids[:-1]
        if not batch:
            self.lines.extend(f"T {token}" for token in ids)
        self.lines.append(f"DONE {0 if batch else limit} {len(pre)} 1 1 length 0 0 {reused} "
                          f"0 0 0 0 0 {len(pre) - reused} 0 1 1")
        if batch:
            self.lines.append(f"BADM {slot} 2")
            self.pending.append((slot, ids))
            if "more=1" not in args:
                for b, tokens in reversed(self.pending):
                    self.lines.append(f"BT {b} " + " ".join(map(str, tokens)))
                    self.lines.append(f"BDONE {b} {len(tokens)} length 1 0 0 1 0 0 0 0")
                self.pending.clear()

    def readline(self):
        return self.lines.popleft()

    def close(self):
        pass

    def flush(self):
        pass

    def wait(self, timeout):
        return self.returncode

    def __exit__(self, *args):
        if not args[0]:
            assert not self.lines and not self.pending


class SlotCacheTest(unittest.TestCase):
    def run_cache(self, fault=None):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(slots.subprocess, "Popen", lambda *a, **kw: Protocol(*a, **kw, fault=fault)),
        ):
            out = Path(tmp)
            slots.cache_check(out, ROWS, RAW)
            return json.loads((out / "cache.json").read_text())

    def test_like_for_like(self):
        result = self.run_cache()
        self.assertEqual(result["reused"], [0] * 4 + [291, 308, 93, 175] + [276, 293, 78, 160])
        with self.assertRaisesRegex(RuntimeError, "a00867.*19.*11344.*259"):
            slots.compare(ROWS, RAW, result["ids"], "old comparison")

    def test_real_failures_still_fail(self):
        for fault, error in [("live", "live continuation a00867"), ("replay", "checkpoint replay a00867"),
                             ("miss", "unexpected cache reads")]:
            with self.subTest(fault=fault), self.assertRaisesRegex(RuntimeError, error):
                self.run_cache(fault)

    def test_independent_checks_run_after_mismatch(self):
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(slots, "exercise", lambda _, rows, ref, **kw: ref.update({0: RAW})),
            patch.object(slots, "cache_check", side_effect=RuntimeError("mismatch")),
            patch.object(slots, "batch_check") as batch,
            patch.object(slots, "logged") as logged,
        ):
            with self.assertRaises(ExceptionGroup):
                slots.smoke(None, ROWS)
            batch.assert_called_once()
            self.assertEqual([c.args[1] for c in logged.call_args_list],
                             ["build-slots.log", "kernel-parity.log", "serve-launcher.log"])
