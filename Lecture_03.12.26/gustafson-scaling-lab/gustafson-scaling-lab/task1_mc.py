"""Task 1 — Calibration + embarrassingly parallel quasi-Monte Carlo weak scaling.

Kernel: randomized quasi-Monte Carlo (Halton points with a Cranley-Patterson shift
seeded from the machine identity) estimate of the Brownian path integral
    E[ exp( -sum_k X_{t_k}^2 * dt ) ],  X = 8-step Brownian path on [0, 1].
Weak scaling: N(p) = p * N1 samples, each worker computes N1 of them.
Calibration: N1 is chosen so that T1(N1) lies in [180 s, 210 s].
Run:  python task1_mc.py      (Windows: py task1_mc.py)
Log:  logs/task1.jsonl
"""
import hashlib
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from statistics import NormalDist

import lab_common as lc

TASK = "task1"
TRIALS = 3
T_LOW, T_HIGH, T_TARGET = 180.0, 210.0, 195.0
PROBE_SECONDS = 8.0
PRIMES = (2, 3, 5, 7, 11, 13, 17, 19)
DIM = len(PRIMES)


def _radical_inverse(k, base):
    inv, f = 0.0, 1.0 / base
    while k:
        k, d = divmod(k, base)
        inv += d * f
        f /= base
    return inv


def mc_kernel(worker_id, n, offset):
    """Returns (sum, sum of squares) of the path functional over n QMC samples."""
    rng = random.Random(int(lc.worker_seed_hex(worker_id), 16))
    shift = [rng.random() for _ in range(DIM)]
    inv = NormalDist().inv_cdf
    dt = 1.0 / DIM
    sq = math.sqrt(dt)
    s = s2 = 0.0
    for k in range(offset + 1, offset + n + 1):
        x = acc = 0.0
        for d in range(DIM):
            u = _radical_inverse(k, PRIMES[d]) + shift[d]
            if u >= 1.0:
                u -= 1.0
            if u <= 0.0:
                u = 1e-16
            x += inv(u) * sq
            acc += x * x
        v = math.exp(-dt * acc)
        s += v
        s2 += v * v
    return s, s2


def _spawn_probe(_):
    time.sleep(0.05)
    return os.getpid()


def mc_worker(task):
    worker_id, n = task
    u0 = lc.usage("self")
    t0 = lc.now_ns()
    s, s2 = mc_kernel(worker_id, n, worker_id * n)
    t1 = lc.now_ns()
    return {"worker_id": worker_id, "pid": os.getpid(), "n": n, "sum": s, "sumsq": s2,
            "compute_s": (t1 - t0) / 1e9, "t_start_ns": t0, "t_end_ns": t1,
            "partial_digest": hashlib.sha256(repr((worker_id, n, s, s2)).encode()).hexdigest(),
            "rusage": lc.usage_delta(u0, lc.usage("self"))}


def run_trial(p, n1):
    u_self0, u_child0 = lc.usage("self"), lc.usage("children")
    t0 = lc.now_ns()
    ex = ProcessPoolExecutor(max_workers=p)
    pids = set()
    while len(pids) < p:                                   # force all p workers to spawn
        pids |= set(ex.map(_spawn_probe, range(p)))
    t1 = lc.now_ns()
    results = list(ex.map(mc_worker, [(w, n1) for w in range(p)]))
    t2 = lc.now_ns()
    results.sort(key=lambda r: r["worker_id"])            # deterministic reduction order
    n_total = sum(r["n"] for r in results)
    total = math.fsum(r["sum"] for r in results)
    total2 = math.fsum(r["sumsq"] for r in results)
    est = total / n_total
    var = max(total2 / n_total - est * est, 0.0)
    stderr = math.sqrt(var / n_total)
    digest = hashlib.sha256(json.dumps(
        {"N": n_total, "estimate": repr(est),
         "partials": [r["partial_digest"] for r in results]}, sort_keys=True).encode()).hexdigest()
    t3 = lc.now_ns()
    ex.shutdown(wait=True)
    t4 = lc.now_ns()
    return {
        "parent_pid": os.getpid(), "worker_pids": sorted({r["pid"] for r in results} | pids),
        "t_start_ns": t0, "t_end_ns": t3,
        "T_setup_s": (t1 - t0) / 1e9, "T_parallel_s": (t2 - t1) / 1e9,
        "T_reduce_s": (t3 - t2) / 1e9, "T_p_s": (t3 - t0) / 1e9, "T_teardown_s": (t4 - t3) / 1e9,
        "N_total": n_total, "estimate": est, "stderr": stderr, "final_digest": digest,
        "workers": results,
        "rusage_parent": lc.usage_delta(u_self0, lc.usage("self")),
        "rusage_children": lc.usage_delta(u_child0, lc.usage("children")),
    }


def calibrate(path):
    """Probe -> extrapolate -> confirm with a full p=1 run in [180, 210] s."""
    n = 2000
    while True:
        t0 = time.perf_counter()
        mc_kernel(0, n, 0)
        dt = time.perf_counter() - t0
        if dt >= PROBE_SECONDS:
            break
        n = int(n * max(2.0, PROBE_SECONDS / max(dt, 1e-3) * 1.1))
    n1 = int(n * T_TARGET / dt)
    print(f"  probe: {n:,} samples in {dt:.3f} s -> N1 estimate {n1:,}", flush=True)
    for attempt in range(1, 5):
        rec = run_trial(1, n1)
        t = rec["T_p_s"]
        lc.log(path, {"task": TASK, "kind": "calibration", "attempt": attempt, "p": 1,
                      "N1": n1, "T_p_s": t, "in_window": T_LOW <= t <= T_HIGH,
                      "t_start_ns": rec["t_start_ns"], "t_end_ns": rec["t_end_ns"],
                      "parent_pid": rec["parent_pid"], "worker_pids": rec["worker_pids"]})
        print(f"  calibration run {attempt}: N1={n1:,} -> T1={t:.3f} s", flush=True)
        if T_LOW <= t <= T_HIGH:
            return n1, t
        n1 = int(n1 * T_TARGET / t)
    return n1, t


def main():
    lc.banner("TASK 1 — Quasi-Monte Carlo path integral, weak scaling W(p) = p * N1")
    path = lc.open_log(TASK)
    lc.log(path, {"task": TASK, "kind": "host", **lc.host_info(),
                  "seed_formula": "sha256(f'{nodename}:{login}:{worker_id}')"})
    n1, t_cal = calibrate(path)
    print(f"Calibrated N1 = {n1:,} samples per worker (T1 = {t_cal:.3f} s)\n", flush=True)
    t1_runs = []
    for p in lc.P_VALUES:
        for trial in range(1, TRIALS + 1):
            r = run_trial(p, n1)
            if p == 1:
                t1_runs.append(r["T_p_s"])
            rec = {"task": TASK, "kind": "trial", "p": p, "trial": trial, "W_ratio": p,
                   "N1": n1, **r,
                   **lc.metrics(p, r["T_p_s"], r["T_setup_s"], r["T_reduce_s"],
                                lc.mean(t1_runs))}
            lc.log(path, rec)
            lc.show(rec)
    print(f"\nWritten {path}")


if __name__ == "__main__":
    main()
