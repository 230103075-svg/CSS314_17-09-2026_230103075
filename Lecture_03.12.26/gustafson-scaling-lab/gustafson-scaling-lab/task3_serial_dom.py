"""Task 3 — Parallel extraction + centralized serial merge: expanding alpha_p.

Parallel phase: each of p workers derives K1 candidate tuples by iterated SHA-256
(key stretching, HASH_ROUNDS rounds each), keeps the ~50 % whose 4th digest byte is
< 128, and sorts them locally. Candidate = (24-bit prefix, worker, index, tag).
Serial phase (parent, single thread) over all p * K1 / 2 candidates:
  1. deterministic k-way merge-sort pass (heapq.merge of the sorted worker lists)
  2. deduplication on the 24-bit prefix
  3. cross-correlation: prefix collisions within / across workers
  4. per-candidate verification signature (VERIFY_ROUNDS SHA-256 rounds)
T_reduce grows linearly with p while T_parallel stays ~constant, so
alpha_p = (T_setup + T_reduce) / T_p grows with p and S_scaled bends below p.
Calibration: K1 such that T1(K1) ~ 150 s.
Run:  python task3_serial_dom.py
Log:  logs/task3.jsonl
"""
import hashlib
import heapq
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import lab_common as lc

TASK = "task3"
TRIALS = 2
T_TARGET = 150.0
HASH_ROUNDS = 2000
VERIFY_ROUNDS = 200
PROBE_SECONDS = 6.0


def extract(worker_id, k):
    seed = hashlib.sha256(f"task3:{lc.worker_seed_hex(worker_id)}".encode()).digest()
    sha = hashlib.sha256
    out = []
    for i in range(k):
        h = sha(seed + i.to_bytes(8, "little")).digest()
        for _ in range(HASH_ROUNDS):
            h = sha(h).digest()
        if h[3] < 128:                                     # local filter (~50 %)
            out.append((int.from_bytes(h[:3], "big"), worker_id, i, h[4:12].hex()))
    out.sort()
    return out


def _spawn_probe(_):
    time.sleep(0.05)
    return os.getpid()


def extract_worker(task):
    worker_id, k = task
    u0 = lc.usage("self")
    t0 = lc.now_ns()
    cands = extract(worker_id, k)
    t1 = lc.now_ns()
    return {"worker_id": worker_id, "pid": os.getpid(), "K": k, "kept": len(cands),
            "compute_s": (t1 - t0) / 1e9, "t_start_ns": t0, "t_end_ns": t1,
            "candidates": cands, "rusage": lc.usage_delta(u0, lc.usage("self"))}


def serial_reduce(lists):
    sha = hashlib.sha256
    merged = list(heapq.merge(*lists))                     # 1. k-way merge-sort pass
    seen = {}
    buckets = defaultdict(list)
    for c in merged:                                       # 2. dedup  3. correlation
        buckets[c[0]].append(c[1])
        if c[0] not in seen:
            seen[c[0]] = c
    pairs_same = pairs_cross = 0
    for ws in buckets.values():
        n = len(ws)
        if n > 1:
            for a in range(n):
                for b in range(a + 1, n):
                    if ws[a] == ws[b]:
                        pairs_same += 1
                    else:
                        pairs_cross += 1
    final = hashlib.sha256()
    for c in merged:                                       # 4. verification signatures
        h = sha(f"{c[0]}:{c[1]}:{c[2]}:{c[3]}".encode()).digest()
        for _ in range(VERIFY_ROUNDS):
            h = sha(h).digest()
        final.update(h)
    return {"merged": len(merged), "unique_prefixes": len(seen),
            "duplicates_removed": len(merged) - len(seen),
            "collision_pairs_same_worker": pairs_same,
            "collision_pairs_cross_worker": pairs_cross,
            "final_digest": final.hexdigest()}


def run_trial(p, k1):
    u_self0, u_child0 = lc.usage("self"), lc.usage("children")
    t0 = lc.now_ns()
    ex = ProcessPoolExecutor(max_workers=p)
    pids = set()
    while len(pids) < p:
        pids |= set(ex.map(_spawn_probe, range(p)))
    t1 = lc.now_ns()
    results = list(ex.map(extract_worker, [(w, k1) for w in range(p)]))
    t2 = lc.now_ns()
    results.sort(key=lambda r: r["worker_id"])
    red = serial_reduce([r.pop("candidates") for r in results])
    t3 = lc.now_ns()
    ex.shutdown(wait=True)
    t4 = lc.now_ns()
    return {
        "parent_pid": os.getpid(), "worker_pids": sorted({r["pid"] for r in results} | pids),
        "t_start_ns": t0, "t_end_ns": t3,
        "T_setup_s": (t1 - t0) / 1e9, "T_parallel_s": (t2 - t1) / 1e9,
        "T_reduce_s": (t3 - t2) / 1e9, "T_p_s": (t3 - t0) / 1e9, "T_teardown_s": (t4 - t3) / 1e9,
        **red, "workers": results,
        "rusage_parent": lc.usage_delta(u_self0, lc.usage("self")),
        "rusage_children": lc.usage_delta(u_child0, lc.usage("children")),
    }


def calibrate(path):
    k = 200
    while True:
        t0 = time.perf_counter()
        extract(0, k)
        dt = time.perf_counter() - t0
        if dt >= PROBE_SECONDS:
            break
        k = int(k * max(2.0, PROBE_SECONDS / max(dt, 1e-3) * 1.1))
    k1 = int(k * T_TARGET / dt)
    lc.log(path, {"task": TASK, "kind": "calibration", "probe_K": k, "probe_s": dt,
                  "K1": k1, "hash_rounds": HASH_ROUNDS, "verify_rounds": VERIFY_ROUNDS,
                  "predicted_T1_parallel_s": k1 * dt / k})
    print(f"  probe: {k:,} candidates in {dt:.3f} s -> K1 = {k1:,}", flush=True)
    return k1


def main():
    lc.banner("TASK 3 — Parallel extraction + serial merge, alpha_p = (Tsetup+Treduce)/Tp")
    path = lc.open_log(TASK)
    lc.log(path, {"task": TASK, "kind": "host", **lc.host_info()})
    k1 = calibrate(path)
    t1_runs = []
    for p in lc.P_VALUES:
        for trial in range(1, TRIALS + 1):
            r = run_trial(p, k1)
            if p == 1:
                t1_runs.append(r["T_p_s"])
            rec = {"task": TASK, "kind": "trial", "p": p, "trial": trial, "W_ratio": p,
                   "K1": k1, **r,
                   **lc.metrics(p, r["T_p_s"], r["T_setup_s"], r["T_reduce_s"],
                                lc.mean(t1_runs))}
            lc.log(path, rec)
            lc.show(rec)
    print(f"\nWritten {path}")


if __name__ == "__main__":
    main()
