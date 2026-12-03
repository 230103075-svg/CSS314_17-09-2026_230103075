"""Task 1 — Calibration + GIL (threads) vs process isolation, Karp-Flatt e(p).

Kernel: deterministic modular-exponentiation proof of work + probable-prime gap
search. Candidates n_i = (seed_base + 2 i) | 1 (512-bit odd integers); each is tested
with the Fermat test pow(2, n - 1, n) == 1. The output (prime count, first/last prime,
largest gap) is merged in chunk order, so it is identical for every p and both pools.
Calibration: N such that T1(N) is in [720 s, 900 s]. Sweeps use the sub-workload N/4
(T1 measured again on that workload) to keep the full suite near 120 minutes.
Models: p = 1 baseline (3 trials), ThreadPoolExecutor and ProcessPoolExecutor for
p in {2, 4, 8} (3 trials each) = 21 timed runs.
Run:  python task1_gil.py      Log: logs/task1.jsonl
"""
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import lab_common as lc

TASK = "task1"
TRIALS = 3
T_LOW, T_HIGH, T_TARGET = 720.0, 900.0, 810.0
PROBE_SECONDS = 10.0


def _base():
    return int(lc.seed_hex() * 2, 16) | (1 << 511) | 1


def scan(args):
    """Fermat-scan candidates [lo, hi); returns chunk summary."""
    lo, hi = args
    b = _base()
    first = last = None
    count = max_gap = 0
    for i in range(lo, hi):
        n = b + 2 * i
        if pow(2, n - 1, n) == 1:
            if last is not None and n - last > max_gap:
                max_gap = n - last
            if first is None:
                first = n
            last = n
            count += 1
    return {"lo": lo, "hi": hi, "count": count, "first": first, "last": last,
            "max_gap": max_gap, "pid": os.getpid()}


def merge(chunks):
    chunks = sorted(chunks, key=lambda c: c["lo"])
    count = sum(c["count"] for c in chunks)
    max_gap, prev = 0, None
    for c in chunks:
        max_gap = max(max_gap, c["max_gap"])
        if prev is not None and c["first"] is not None:
            max_gap = max(max_gap, c["first"] - prev)
        if c["last"] is not None:
            prev = c["last"]
    first = next((c["first"] for c in chunks if c["first"] is not None), None)
    out = {"probable_primes": count, "max_gap": max_gap, "first": str(first), "last": str(prev)}
    return out, hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()


def _pid(_):
    time.sleep(0.05)
    return os.getpid()


def run(model, p, n):
    a = lc.snapshot()
    parts = [(w * n // p, (w + 1) * n // p) for w in range(p)]
    if p == 1 and model == "serial":
        res = [scan(parts[0])]
        pids = [os.getpid()]
    else:
        Ex = ThreadPoolExecutor if model == "thread" else ProcessPoolExecutor
        with Ex(max_workers=p) as ex:
            pids = sorted(set(ex.map(_pid, range(p))))
            res = list(ex.map(scan, parts))
    out, digest = merge(res)
    b = lc.snapshot()
    sp = lc.span(a, b)
    return {"parent_pid": os.getpid(), "worker_pids": sorted(set(pids) | {r["pid"] for r in res}),
            "T_p_s": sp["wall_ns"] / 1e9, "t_start_ns": a["perf_counter_ns"],
            "t_end_ns": b["perf_counter_ns"], **sp, "result": out, "final_digest": digest}


def calibrate(path):
    n = 500
    while True:
        t0 = time.perf_counter()
        scan((0, n))
        dt = time.perf_counter() - t0
        if dt >= PROBE_SECONDS:
            break
        n = int(n * max(2.0, PROBE_SECONDS / max(dt, 1e-3) * 1.1))
    big = int(n * T_TARGET / dt)
    for attempt in range(1, 4):
        r = run("serial", 1, big)
        lc.log(path, {"task": TASK, "kind": "calibration", "attempt": attempt, "N": big,
                      "T_p_s": r["T_p_s"], "in_window": T_LOW <= r["T_p_s"] <= T_HIGH,
                      "final_digest": r["final_digest"], "parent_pid": r["parent_pid"]})
        print(f"  calibration {attempt}: N={big:,} -> T1={r['T_p_s']:.3f} s", flush=True)
        if T_LOW <= r["T_p_s"] <= T_HIGH:
            break
        big = int(big * T_TARGET / r["T_p_s"])
    return big


def main():
    lc.banner("TASK 1 — GIL (threads) vs processes, Karp-Flatt e(p)")
    path = lc.open_log(TASK)
    lc.log(path, {"task": TASK, "kind": "host", **lc.host_info(),
                  "seed": lc.seed_hex()})
    n_full = calibrate(path)
    n = n_full // 4
    print(f"Calibrated N = {n_full:,}; sweeps use N/4 = {n:,}\n", flush=True)
    base = [run("serial", 1, n) for _ in range(TRIALS)]
    t1 = lc.mean([r["T_p_s"] for r in base])
    base_digest = base[0]["final_digest"]
    for trial, r in enumerate(base, 1):
        rec = {"task": TASK, "kind": "trial", "model": "serial", "p": 1, "trial": trial,
               "N": n, "baseline_digest": base_digest, **r, **lc.metrics(1, r["T_p_s"], t1)}
        lc.log(path, rec)
        lc.show(rec)
    for model in ("thread", "process"):
        for p in lc.P_MULTI:
            for trial in range(1, TRIALS + 1):
                r = run(model, p, n)
                rec = {"task": TASK, "kind": "trial", "model": model, "p": p, "trial": trial,
                       "N": n, "baseline_digest": base_digest, **r, **lc.metrics(p, r["T_p_s"], t1)}
                lc.log(path, rec)
                lc.show(rec)
    print(f"\nWritten {path}")


if __name__ == "__main__":
    main()
