"""Tiny slot gates, launched only by scripts/slots-run.sh inside gpu-run."""
import concurrent.futures
import contextlib
import dataclasses
import hashlib
import json
from pathlib import Path
import random
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "bw10-tinydata"))
from onpolicy import engine

BASE = ROOT.parent / "brackwhale-ling3"
MODEL = engine.PACK
SELF = MODEL.with_name("BrackWhale-Tiny-NVFP4-FP8-Draft.basalt")
FIXTURE = Path.home() / "Projects/ling-linux-port/projects/loopin-llm-research/runs/ling-gap/items.jsonl"
WIDTHS = (1, 4, 8, 16)
SEED = 20261221
CTX = 4096


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prompts(count):
    rows = []
    with FIXTURE.open() as source:
        for line in source:
            item = json.loads(line)
            pre = item["pre"]
            if 0 < len(pre) <= CTX - 256:
                rows.append((item["id"], pre))
            if len(rows) == count:
                break
    if len(set(key for key, _ in rows)) != count:
        raise ValueError("need distinct short fixture prompts")
    return rows


def requests(rows, limit, temp):
    return [engine.Request(pre, limit, i % 2 if temp == "mixed" else temp, SEED + i)
            for i, (_, pre) in enumerate(rows)]


def compare(rows, expected, actual, label):
    for (key, _), ref, got in zip(rows, expected, actual, strict=True):
        delta = engine.difference(ref, got)
        if delta:
            raise RuntimeError(f"{label} {key} first token mismatch {delta}")
    print(label, "exact", len(actual), "answers", sum(map(len, actual)), "tokens")


def smi(fields):
    return subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
        text=True, timeout=10).strip()


@contextlib.contextmanager
def monitor(enabled):
    readings = []
    if not enabled:
        yield readings
        return
    done = threading.Event()

    def record():
        while True:
            readings.append([time.time(), int(smi("memory.used"))])
            if done.wait(0.5):
                return

    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        future = pool.submit(record)
        try:
            yield readings
        finally:
            done.set()
            future.result()


def generate(servers, pool, reqs, slots):
    for server in servers:
        server.max_active = 0
    if len(servers) == 1:
        replies = servers[0].run(reqs, slots)
        if servers[0].max_active != slots:
            raise RuntimeError(f"only {servers[0].max_active}/{slots} concurrent requests")
        return replies
    # Same corpus split between two unmodified engines, both loaded before timing.
    futures = [pool.submit(server.run, reqs[i::2], 1) for i, server in enumerate(servers)]
    result = [None] * len(reqs)
    for i, future in enumerate(futures):
        result[i::2] = future.result(timeout=360)
    return result


def exercise(out, rows, ref, *, slots, temps, limit, stock=False, pair=False,
             speed=False, repeat=False, spec=0, pack=MODEL):
    engine.BINARY = (BASE if stock else ROOT) / "bin/basalt"
    label = ("stock" if stock else "candidate") + ("-pair" if pair else f"-n{slots}")
    if spec:
        label += "-self" if pack == SELF else "-df2"
    print("starting", label)
    result = {}
    with concurrent.futures.ThreadPoolExecutor(2) as pool, contextlib.ExitStack() as contexts:
        servers = [contexts.enter_context(engine.serve(pack, spec, slots, CTX, out / f"{label}-{i}.stderr"))
                   for i in range(2 if pair else 1)]
        if slots > 1 and servers[0].info.get("continuous") != "1":
            raise RuntimeError("expected continuous admission with pooled KV")
        engine.save_json(out / f"{label}-info.json", [s.info for s in servers])
        for temp in temps:
            reqs = requests(rows, limit, temp)
            if speed:
                warm = [dataclasses.replace(r, limit=24) for r in reqs[:max(slots, len(servers))]]
                t0 = time.monotonic()
                warm_replies = generate(servers, pool, warm, slots)
                engine.save_json(out / f"{label}-t{temp}-warmup.json",
                                 dict(wall_s=time.monotonic() - t0, ids=[r.ids for r in warm_replies]))
            for run in range(2 if repeat and temp == 1 else 1):
                order = list(range(len(rows)))
                if run:
                    random.Random(SEED).shuffle(order)
                name = f"{label}-t{temp}-run{run}"
                with monitor(speed) as vram:
                    start = time.monotonic()
                    replies = generate(servers, pool, [reqs[i] for i in order], slots)
                    elapsed = time.monotonic() - start
                restored = [None] * len(rows)
                for index, reply in zip(order, replies, strict=True):
                    restored[index] = reply
                ids = [r.ids for r in restored]
                total = sum(map(len, ids))
                evidence = dict(name=name, order=order, wall_s=elapsed, tokens=total,
                                max_active=[s.max_active for s in servers], vram_mib=vram,
                                replies=[dataclasses.asdict(r) for r in restored])
                engine.save_json(out / f"{name}.json", evidence)
                if bool(sum(r.offered for r in replies)) != bool(spec):
                    raise RuntimeError(f"{name} unexpected draft count")
                if temp in ref:
                    compare(rows, ref[temp], ids, name)
                else:
                    ref[temp] = ids
                if speed:
                    stat = dict(name=name, tokens=total, seconds=elapsed, aggregate_tok_s=total / elapsed,
                                peak_used_mib=max(m for _, m in vram), placement=engine.PLACEMENT,
                                includes="prompt, generation and protocol", power_limit_w=smi("power.limit"))
                    with (out / "rates.jsonl").open("a") as f:
                        print(json.dumps(stat), file=f)
                    print(stat)
                result[temp] = ids
    return result


class Cached(engine.Server):
    def __init__(self, proc):
        super().__init__(proc)
        self.prefill = []
        self.admissions = []

    def read(self):
        p = super().read()
        if p[0] == "PP" and self.prefill[-1:] != [int(p[1])]:
            self.prefill.append(int(p[1]))
        return p

    def done(self, p, ids, req):
        # The shared client expects a cold read. Check reuse per admission here.
        self.admissions.append(dict(reused=int(p[8]), read=int(p[14]), prefill=self.prefill))
        self.prefill = []
        return super().done(p[:8] + ["0"] + p[9:], ids, req)


def cache_run(out, rows, name, slots, *, stock=False, split=0, last_only=False):
    binary = (BASE if stock else ROOT) / "bin/basalt"
    cmd = [str(binary), "--serve", "--model", str(MODEL), "--gpu", "0", "--kv", "nvfp4",
           "--max-context", str(CTX), "--prompt-cache", "2", "--reproducible"]
    cmd += ["--max-running", str(slots), "--spec", "8"] if slots > 1 else ["--spec", "0", "--suffix-draft", "0"]
    if last_only:
        cmd += ["--turn-token", "-1"]
    print("launch", cmd)
    with (out / f"{name}.stderr").open("x") as log, subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1
    ) as proc:
        try:
            server = Cached(proc)
            server.ready(0, slots, CTX)
            ids, replay = [], []
            for start in range(0, len(rows), slots):
                group = rows[start:start + slots]
                first = generate([server], None, requests(group, split or 64, 0), slots)
                if not split:
                    ids.extend(r.ids for r in first)
                    continue
                # The last emitted token has yet to enter the live state.
                follow = [(k, pre + r.ids) for (k, pre), r in zip(group, first, strict=True)]
                tail = generate([server], None, requests(follow, 64 - split, 0), slots)
                ids.extend(r.ids + s.ids for r, s in zip(first, tail, strict=True))
                # The live end now exceeds the prompt. Rewind to its saved
                # checkpoint, with the other slots admitted in the same order.
                again = generate([server], None, requests(group, 64, 0), slots)
                replay.extend(r.ids for r in again)
            evidence = dict(ids=ids, replay=replay, split=split, info=server.info, cmd=cmd,
                            admissions=server.admissions, reused=[a["reused"] for a in server.admissions])
            engine.save_json(out / f"{name}.json", evidence)
        finally:
            signal.alarm(0)
            with contextlib.suppress(BrokenPipeError):
                proc.stdin.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    if proc.returncode:
        raise RuntimeError(f"{name} exited with {proc.returncode}")
    return evidence


def check_cache_reads(rows, result, slots, last_only=False):
    expected = []
    split = result["split"]
    for start in range(0, len(rows), slots):
        group = rows[start:start + slots]
        ends = [len(pre) - 1 for _, pre in group]
        # <role> ASS opens the reply in the pinned Tiny vocabulary.
        cuts = ends if last_only else [
            max(i for i in range(len(pre) - 1) if pre[i:i + 2] == [157151, 8469]) for _, pre in group
        ]
        for cut, end in zip(cuts, ends):
            expected.append(dict(reused=0, read=end + 1, prefill=[end] if last_only else [cut, end]))
        if split:
            expected.extend(dict(reused=end + split, read=1, prefill=[]) for end in ends)
            for cut, end in zip(cuts, ends):
                expected.append(dict(reused=cut, read=end + 1 - cut, prefill=[] if last_only else [end]))
    if result["admissions"] != expected:
        raise RuntimeError(f"unexpected cache reads {result['admissions']}, expected {expected}")


def cache_check(out, rows, uncached):
    # A turn checkpoint splits prefill before the assistant header. Compare
    # the exact same prefill calls, including in the uninterrupted reference.
    stock = cache_run(out, rows, "cache-stock-n1", 1, stock=True)
    full = cache_run(out, rows, "cache-full-n4", 4)
    split = min(8, min(map(len, stock["ids"] + uncached)) - 1)
    if split < 2:
        raise RuntimeError("need at least three tokens for the cache test")
    solo = cache_run(out, rows, "cache-n1", 1, split=split)
    batch = cache_run(out, rows, "cache", 4, split=split)
    # With the checkpoint at the last token, prefill also matches cache off.
    last = cache_run(out, rows, "cache-last-n4", 4, split=split, last_only=True)
    for (key, _), raw, cached in zip(rows, uncached, stock["ids"], strict=True):
        if delta := engine.difference(raw, cached):
            print("stock n1 cache off vs on", key, delta)
    check_cache_reads(rows, stock, 1)
    check_cache_reads(rows, full, 4)
    compare(rows, stock["ids"], full["ids"], "cached uninterrupted n4")
    for result, slots, last_only, ref, label in [
        (solo, 1, False, stock["ids"], "cached n1"),
        (batch, 4, False, stock["ids"], "cached n4"),
        (last, 4, True, uncached, "last-token n4"),
    ]:
        check_cache_reads(rows, result, slots, last_only)
        compare(rows, ref, result["ids"], label + " live continuation")
        compare(rows, ref, result["replay"], label + " checkpoint replay")


def logged(out, name, cmd):
    print("launch", cmd)
    with (out / name).open("x") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=180, check=True)


def batch_check(out, rows):
    cmd = [str(ROOT / "bin/basalt"), "--model", str(MODEL), "--gpu", "0", "--kv", "nvfp4",
           "--max-context", str(CTX), "--max-running", "4", "--spec", "8", "--max-new", "4",
           "--tokens", ",".join(map(str, rows[0][1])), "--diag-batch-check"]
    logged(out, "batch-check.log", cmd)
    log = (out / "batch-check.log").read_text()
    if "PASSED" not in log or "speculative decoding disabled" not in log or "batch check: 0 windows" in log:
        raise RuntimeError("missing bitwise batch check or speculative policy log")
    print("bitwise batch check passed")


def kernel_check(out):
    logged(out, "build-slots.log", ["cmake", "--build", "build-tinyslots", "--parallel", "4",
                                    "--target", "bailing_hybrid_slots_test"])
    logged(out, "kernel-parity.log", ["build-tinyslots/bailing_hybrid_slots_test"])


def smoke(out, rows):
    ref = {}
    exercise(out, rows, ref, stock=True, slots=1, temps=[0], limit=64)
    failures = []
    for label, check in [
        ("solo", lambda: exercise(out, rows, ref, slots=1, temps=[0], limit=64)),
        ("batch", lambda: exercise(out, rows, ref, slots=4, temps=[0], limit=64)),
        ("cache", lambda: cache_check(out, rows, ref[0])),
        ("logits", lambda: batch_check(out, rows)),
        ("kernels", lambda: kernel_check(out)),
        ("launcher", lambda: logged(out, "serve-launcher.log", [
            sys.executable, "-B", "-m", "unittest", "tools.test_serve_launcher"])),
    ]:
        try:
            check()
        except (RuntimeError, subprocess.CalledProcessError) as exc:
            print("FAIL", label, exc)
            failures.append(exc)
    if failures:
        raise ExceptionGroup("Tiny slot smoke failed", failures)


def run(phase, out):
    rows = prompts(4 if phase == "smoke" else 32)
    engine.BINARY = ROOT / "bin/basalt"
    revision = out.parent / "revision.txt"
    meta = dict(phase=phase, candidate=revision.read_text().strip(), **engine.identity(),
                baseline=subprocess.check_output(["git", "-C", BASE, "rev-parse", "HEAD"], text=True).strip(),
                baseline_sha256=sha(BASE / "bin/basalt"), client_sha256=sha(Path(engine.__file__)),
                gpu=smi("name,driver_version,power.limit"), fixture=str(FIXTURE), fixture_sha256=sha(FIXTURE),
                inputs=[dict(id=k, pre=p, seed=SEED + i) for i, (k, p) in enumerate(rows)])
    engine.save_json(out / "manifest.json", meta)
    pinned = (out.parent / "binaries.sha256").read_text().splitlines()
    if ([meta["binary_sha256"], meta["baseline_sha256"]] != [s.split()[0] for s in pinned]
            or meta["baseline"] != (out.parent / "base").read_text().strip()):
        raise RuntimeError("binary or baseline changed since handoff, see manifest.json")
    print(meta["gpu"], engine.PLACEMENT)
    ref = {}
    if phase == "smoke":
        smoke(out, rows)
    elif phase == "parity":
        exercise(out, rows, ref, stock=True, slots=1, temps=[0, 1, "mixed"], limit=256)
        for n in WIDTHS:
            temps = [0, 1, "mixed"] if n == 4 else [0, 1]
            exercise(out, rows, ref, slots=n, temps=temps, limit=256, repeat=True)
        for pack in (MODEL, SELF):
            drafted = {}
            for stock in (True, False):
                exercise(out, rows[:4], drafted, slots=1, temps=[0], limit=64, spec=8, stock=stock, pack=pack)
    elif phase == "speed":
        for n in WIDTHS:
            exercise(out, rows, ref, slots=n, temps=[0, 1], limit=256, speed=True)
        exercise(out, rows, ref, slots=1, temps=[0, 1], limit=256, speed=True, stock=True, pair=True)
    else:
        raise ValueError(phase)
    msg = f"PASS Tiny slots {phase} {out}"
    (out / "PASS").write_text(msg + "\n")
    print(msg)


if __name__ == "__main__":
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGALRM):
        signal.signal(sig, engine.stop)
    engine.check_parent()
    run(sys.argv[1], Path(sys.argv[2]))
