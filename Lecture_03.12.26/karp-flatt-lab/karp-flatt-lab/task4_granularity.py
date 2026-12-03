"""Task 4 — Heavy-tailed Mandelbrot workload: static vs medium vs fine chunking.

M tasks = rows of an escape-time image over the asymmetric region
Re in [-2.0, 0.6], Im in [0.0, 1.2]: rows near Im = 0 cross the set and hit the
iteration cap, rows near Im = 1.2 escape almost immediately -> heavy-tailed costs.
Regimes for p in {2, 4, 8}: static (chunksize = M // p), medium (M // (8 p)),
fine dynamic (chunksize = 1); plus a p = 1 baseline = 10 timed trials.
Calibration: width W such that T1 ~ 240 s.
Run:  python task4_granularity.py      Log: logs/task4.jsonl
"""
import hashlib
import multiprocessing as mp
import os
import time

import lab_common as lc

TASK = "task4"
M = 1024
MAXIT = 600
T_TARGET = 240.0
PROBE_SECONDS = 6.0
W = 1  # set by calibration, read by workers through the initializer


def _init(w):
    global W
    W = w


def row(y):
    ci = 1.2 * y / (M - 1)
    t0 = time.perf_counter_ns()
    out = bytearray(W)
    for x in range(W):
        cr = -2.0 + 2.6 * x / (W - 1)
        zr = zi = 0.0
        k = 0
        while k < MAXIT and zr * zr + zi * zi <= 4.0:
            zr, zi = zr * zr - zi * zi + cr, 2.0 * zr * zi + ci
            k += 1
        out[x] = k & 255
    return y, bytes(out), time.perf_counter_ns() - t0, os.getpid()


def run(p, w, regime):
    a0 = lc.snapshot()
    chunks = {"static": max(1, M // p), "medium": max(1, M // (8 * p)), "fine": 1}
    cs = chunks[regime]
    with mp.Pool(p, initializer=_init, initargs=(w,)) as pool:
        res = list(pool.imap(row, range(M), chunksize=cs))
    h = hashlib.sha256()
    busy = {}
    for y, data, ns, pid in res:
        h.update(data)
        busy[pid] = busy.get(pid, 0) + ns
    a1 = lc.snapshot()
    sp = lc.span(a0, a1)
    loads = sorted(busy.values())
    return {"parent_pid": os.getpid(), "worker_pids": sorted(busy), "chunksize": cs,
            "T_p_s": sp["wall_ns"] / 1e9, "t_start_ns": a0["perf_counter_ns"],
            "t_end_ns": a1["perf_counter_ns"], **sp, "final_digest": h.hexdigest(),
            "worker_busy_s": [b / 1e9 for b in loads],
            "load_imbalance_max_over_mean": (max(loads) / (sum(loads) / len(loads))) if loads else None,
            }


def calibrate(path):
    global W
    w = 16
    while True:
        _init(w)
        t0 = time.perf_counter()
        for y in range(0, M, 8):
            row(y)
        dt = (time.perf_counter() - t0) * 8
        if dt >= PROBE_SECONDS:
            break
        w = int(w * max(2.0, PROBE_SECONDS / max(dt, 1e-3) * 1.1))
    w1 = max(2, int(w * T_TARGET / dt))
    lc.log(path, {"task": TASK, "kind": "calibration", "probe_W": w, "probe_est_s": dt,
                  "W": w1, "M": M, "maxit": MAXIT})
    print(f"  probe: W={w} -> est {dt:.3f} s -> W = {w1:,}", flush=True)
    return w1


def main():
    lc.banner("TASK 4 — Skewed Mandelbrot rows: static vs medium vs fine chunks")
    path = lc.open_log(TASK)
    lc.log(path, {"task": TASK, "kind": "host", **lc.host_info()})
    w = calibrate(path)
    base = run(1, w, "static")
    t1 = base["T_p_s"]
    rec = {"task": TASK, "kind": "trial", "model": "baseline", "p": 1, "trial": 1, "W": w,
           "M": M, **base, **lc.metrics(1, t1, t1)}
    lc.log(path, rec)
    lc.show(rec)
    for p in lc.P_MULTI:
        for regime in ("static", "medium", "fine"):
            r = run(p, w, regime)
            rec = {"task": TASK, "kind": "trial", "model": regime, "p": p, "trial": 1, "W": w,
                   "M": M, "baseline_digest": base["final_digest"], **r,
                   **lc.metrics(p, r["T_p_s"], t1)}
            lc.log(path, rec)
            lc.show(rec)
    print(f"\nWritten {path}")


if __name__ == "__main__":
    main()
