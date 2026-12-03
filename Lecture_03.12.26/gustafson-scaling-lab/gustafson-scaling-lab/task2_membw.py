"""Task 2 — Memory bandwidth & cache contention under weak scaling.

Each worker allocates a private array('Q') of M1 64-bit integers (working set far
larger than L2, sized to stress the shared L3 and DRAM) and performs 40
pseudo-random-stride read-modify-write sweeps over it. Total footprint = p * M1.
There is no algorithmic serial work, so any growth of Tp(p * M1) comes from shared
cache / memory-bus contention and OS scheduling.
Calibration: M1 such that T1(M1) ~ 150 s (capped so 8 workers use < 50 % of RAM).
Run:  python task2_membw.py
Log:  logs/task2.jsonl
"""
import hashlib
import math
import os
import random
import time
from array import array
from concurrent.futures import ProcessPoolExecutor

import lab_common as lc

TASK = "task2"
TRIALS = 2
PASSES = 40
T_TARGET = 150.0
MASK = (1 << 64) - 1
PROBE_M = 4_000_000          # 32 MiB probe: already outside L2 and most L3 caches
PROBE_PASSES = 2


def _strides(worker_id, m, passes):
    rng = random.Random(int(hashlib.sha256(
        f"task2:{lc.worker_seed_hex(worker_id)}".encode()).hexdigest(), 16))
    out = []
    for _ in range(passes):
        s = rng.randrange(m // 4, m // 2) | 1
        while math.gcd(s, m) != 1:
            s += 2
        out.append((s, rng.randrange(m), rng.getrandbits(64)))
    return out


def sweep_kernel(worker_id, m, passes):
    a = array("Q")
    a.frombytes(bytes(8 * m))                              # private, zero-filled buffer
    for k, (stride, j, key) in enumerate(_strides(worker_id, m, passes)):
        key ^= k
        for _ in range(m):                                 # full permutation of indices
            v = a[j]
            a[j] = ((v << 1) ^ (v >> 7) ^ key ^ j) & MASK
            j += stride
            if j >= m:
                j -= m
    return a


def _spawn_probe(_):
    time.sleep(0.05)
    return os.getpid()


def mem_worker(task):
    worker_id, m = task
    u0 = lc.usage("self")
    t0 = lc.now_ns()
    a = sweep_kernel(worker_id, m, PASSES)
    t1 = lc.now_ns()
    digest = hashlib.sha256(a.tobytes()).hexdigest()
    t2 = lc.now_ns()
    return {"worker_id": worker_id, "pid": os.getpid(), "M": m, "bytes": 8 * m,
            "compute_s": (t1 - t0) / 1e9, "hash_s": (t2 - t1) / 1e9,
            "t_start_ns": t0, "t_end_ns": t2, "array_digest": digest,
            "rusage": lc.usage_delta(u0, lc.usage("self"))}


def run_trial(p, m1):
    u_self0, u_child0 = lc.usage("self"), lc.usage("children")
    t0 = lc.now_ns()
    ex = ProcessPoolExecutor(max_workers=p)
    pids = set()
    while len(pids) < p:
        pids |= set(ex.map(_spawn_probe, range(p)))
    t1 = lc.now_ns()
    results = list(ex.map(mem_worker, [(w, m1) for w in range(p)]))
    t2 = lc.now_ns()
    results.sort(key=lambda r: r["worker_id"])
    h = hashlib.sha256()
    for r in results:
        h.update(r["array_digest"].encode())
    digest = h.hexdigest()
    t3 = lc.now_ns()
    ex.shutdown(wait=True)
    t4 = lc.now_ns()
    total_bytes = sum(r["bytes"] for r in results)
    accesses = p * m1 * PASSES
    par = (t2 - t1) / 1e9
    return {
        "parent_pid": os.getpid(), "worker_pids": sorted({r["pid"] for r in results} | pids),
        "t_start_ns": t0, "t_end_ns": t3,
        "T_setup_s": (t1 - t0) / 1e9, "T_parallel_s": par,
        "T_reduce_s": (t3 - t2) / 1e9, "T_p_s": (t3 - t0) / 1e9, "T_teardown_s": (t4 - t3) / 1e9,
        "footprint_bytes": total_bytes, "rmw_accesses": accesses,
        "effective_rmw_bandwidth_GBps": accesses * 16 / par / 1e9,
        "peak_rss_kib_workers": [r["rusage"].get("maxrss_kib") for r in results],
        "final_digest": digest, "workers": results,
        "rusage_parent": lc.usage_delta(u_self0, lc.usage("self")),
        "rusage_children": lc.usage_delta(u_child0, lc.usage("children")),
    }


def calibrate(path):
    t0 = time.perf_counter()
    sweep_kernel(0, PROBE_M, PROBE_PASSES)
    dt = time.perf_counter() - t0
    per_access = dt / (PROBE_M * PROBE_PASSES)
    m1 = int(T_TARGET / (PASSES * per_access))
    ram = lc.total_ram_bytes()
    cap = int(0.5 * ram / (8 * 8 * 1.15)) if ram else None   # 8 workers, 8 B, 15 % slack
    capped = bool(cap and m1 > cap)
    if capped:
        m1 = cap
    lc.log(path, {"task": TASK, "kind": "calibration", "probe_M": PROBE_M,
                  "probe_passes": PROBE_PASSES, "probe_s": dt, "ns_per_access": per_access * 1e9,
                  "M1": m1, "M1_bytes": 8 * m1, "capped_by_ram": capped,
                  "predicted_T1_s": m1 * PASSES * per_access})
    print(f"  probe: {PROBE_M:,} elems x {PROBE_PASSES} passes in {dt:.3f} s "
          f"({per_access * 1e9:.3f} ns/access) -> M1 = {m1:,} "
          f"({8 * m1 / 2**20:.3f} MiB per worker){' [RAM cap]' if capped else ''}", flush=True)
    return m1


def main():
    lc.banner("TASK 2 — Memory-bound array('Q') RMW sweeps, weak scaling W(p) = p * M1")
    path = lc.open_log(TASK)
    lc.log(path, {"task": TASK, "kind": "host", **lc.host_info()})
    m1 = calibrate(path)
    t1_runs = []
    for p in lc.P_VALUES:
        for trial in range(1, TRIALS + 1):
            r = run_trial(p, m1)
            if p == 1:
                t1_runs.append(r["T_p_s"])
            rec = {"task": TASK, "kind": "trial", "p": p, "trial": trial, "W_ratio": p,
                   "M1": m1, "passes": PASSES, **r,
                   **lc.metrics(p, r["T_p_s"], r["T_setup_s"], r["T_reduce_s"],
                                lc.mean(t1_runs))}
            lc.log(path, rec)
            lc.show(rec)
    print(f"\nWritten {path}")


if __name__ == "__main__":
    main()
