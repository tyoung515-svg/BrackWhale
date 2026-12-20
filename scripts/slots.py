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


def cache_check(out, rows, ref):
    # Continue each of four slots at the last emitted token. The checkpoint
    # contains every preceding token, including the earlier generated ones.
    reused = []

    class Cached(engine.Server):
        def done(self, p, ids, req):
            reused.append(int(p[8]))
            return super().done(p[:8] + ["0"] + p[9:], ids, req)

    cmd = [str(ROOT / "bin/basalt"), "--serve", "--model", str(MODEL), "--gpu", "0", "--kv", "nvfp4",
           "--max-context", str(CTX), "--max-running", "4", "--spec", "8", "--prompt-cache", "2",
           "--reproducible"]
    print("launch", cmd)
    with (out / "cache.stderr").open("x") as log, subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1
    ) as proc:
        try:
            server = Cached(proc)
            server.ready(0, 4, CTX)
            split = min(8, min(map(len, ref)) - 1)
            if split < 2:
                raise RuntimeError("need at least three tokens for the cache test")
            first = server.run(requests(rows, split, 0), 4)
            follow = [(k, pre + r.ids) for (k, pre), r in zip(rows, first, strict=True)]
            tail = server.run(requests(follow, 64 - split, 0), 4)
            ids = [r.ids + s.ids for r, s in zip(first, tail, strict=True)]
            engine.save_json(out / "cache.json", dict(reused=reused, ids=ids, split=split, info=server.info))
            compare(rows, ref, ids, "cached continuation")
            if reused[4:] != [len(pre) - 1 for _, pre in follow]:
                raise RuntimeError(f"expected live slot reuse, got {reused}")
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
        raise RuntimeError(f"cache engine exited with {proc.returncode}")


def logged(out, name, cmd):
    print("launch", cmd)
    with (out / name).open("x") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=180, check=True)


def checks(out, rows):
    cmd = [str(ROOT / "bin/basalt"), "--model", str(MODEL), "--gpu", "0", "--kv", "nvfp4",
           "--max-context", str(CTX), "--max-running", "4", "--spec", "8", "--max-new", "4",
           "--tokens", ",".join(map(str, rows[0][1])), "--diag-batch-check"]
    logged(out, "batch-check.log", cmd)
    log = (out / "batch-check.log").read_text()
    if "PASSED" not in log or "speculative decoding disabled" not in log or "batch check: 0 windows" in log:
        raise RuntimeError("missing bitwise batch check or speculative policy log")
    print("bitwise batch check passed")
    logged(out, "build-slots.log", ["cmake", "--build", "build-tinyslots", "--parallel", "4",
                                    "--target", "bailing_hybrid_slots_test"])
    logged(out, "kernel-parity.log", ["build-tinyslots/bailing_hybrid_slots_test"])
    logged(out, "serve-launcher.log", [sys.executable, "-B", "-m", "unittest", "tools.test_serve_launcher"])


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
        for stock, n in [(True, 1), (False, 1), (False, 4)]:
            exercise(out, rows, ref, stock=stock, slots=n, temps=[0], limit=64)
        cache_check(out, rows, ref[0])
        checks(out, rows)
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
