"""Task 3 — Task 2 re-architected with zero-copy SharedMemory + Barrier(p).

Two shared byte buffers A and B (double buffering). p persistent workers each update
their slice: read A (neighbours included, directly from shared memory), write B,
Barrier(p), swap roles. No per-step pickling or pipe copies. The final grid hash must
match Task 2 bit for bit (same L, same seed, same 500 steps).
Run:  python task3_shm.py      Log: logs/task3.jsonl  (reads L from logs/task2.jsonl)
"""
import hashlib
import json
import multiprocessing as mp
import os
from multiprocessing import shared_memory

import lab_common as lc
from task2_ipc import STEPS, TRIALS, initial

TASK = "task3"


def worker(name_a, name_b, L, lo, hi, barrier, gate, q):
    ua = lc.snapshot()
    sa = shared_memory.SharedMemory(name=name_a)
    sb = shared_memory.SharedMemory(name=name_b)
    try:
        bufs = (sa.buf, sb.buf)
        waits = 0
        gate.wait()
        for s in range(STEPS):
            src, dst = bufs[s % 2], bufs[(s + 1) % 2]
            left = src[lo - 1] if lo > 0 else 0
            right = src[hi] if hi < L else 0
            seg = bytes([left]) + bytes(src[lo:hi]) + bytes([right])
            dst[lo:hi] = bytes([(seg[i - 1] + 2 * seg[i] + seg[i + 1] + s) & 255
                                for i in range(1, len(seg) - 1)])
            barrier.wait()
            waits += 1
        q.put({"pid": os.getpid(), "lo": lo, "hi": hi, "barrier_waits": waits,
               **lc.span(ua, lc.snapshot())})
        del bufs, src, dst
        gate.wait()
    finally:
        sa.close()
        sb.close()


def run(p, L):
    a0 = lc.snapshot()
    sa = shared_memory.SharedMemory(create=True, size=L)
    sb = shared_memory.SharedMemory(create=True, size=L)
    try:
        sa.buf[:L] = initial(L)
        barrier, gate, q = mp.Barrier(p), mp.Barrier(p + 1), mp.Queue()
        procs = [mp.Process(target=worker, args=(sa.name, sb.name, L, w * L // p,
                                                 (w + 1) * L // p, barrier, gate, q))
                 for w in range(p)]
        for pr in procs:
            pr.start()
        gate.wait()
        winfo = [q.get() for _ in procs]
        gate.wait()
        final = bytes((sa if STEPS % 2 == 0 else sb).buf[:L])
        digest = hashlib.sha256(final).hexdigest()
        a1 = lc.snapshot()
        for pr in procs:
            pr.join()
    finally:
        for s in (sa, sb):
            s.close()
            s.unlink()
    sp = lc.span(a0, a1)
    return {"parent_pid": os.getpid(), "worker_pids": sorted(pr.pid for pr in procs),
            "T_p_s": sp["wall_ns"] / 1e9, "t_start_ns": a0["perf_counter_ns"],
            "t_end_ns": a1["perf_counter_ns"], **sp, "final_digest": digest,
            "workers": sorted(winfo, key=lambda w: w["lo"])}


def main():
    lc.banner("TASK 3 — Zero-copy SharedMemory double buffering + Barrier(p)")
    t2 = [json.loads(l) for l in open(os.path.join(lc.LOG_DIR, "task2.jsonl"), encoding="utf-8")]
    L = next(r["L"] for r in t2 if r.get("kind") == "calibration")
    t2_digest = next(r["final_digest"] for r in t2 if r.get("kind") == "trial")
    t2_e = {r["p"]: r["e_karp_flatt"] for r in t2 if r.get("kind") == "trial"}
    path = lc.open_log(TASK)
    lc.log(path, {"task": TASK, "kind": "host", **lc.host_info(), "L": L})
    t1s = []
    for p in lc.P_VALUES:
        for trial in range(1, TRIALS + 1):
            r = run(p, L)
            if p == 1:
                t1s.append(r["T_p_s"])
            rec = {"task": TASK, "kind": "trial", "model": "shm", "p": p, "trial": trial,
                   "L": L, "steps": STEPS, "task2_digest": t2_digest,
                   "parity_with_task2": r["final_digest"] == t2_digest, **r,
                   **lc.metrics(p, r["T_p_s"], lc.mean(t1s))}
            lc.log(path, rec)
            lc.show(rec)
    print("\n  p | e(p) Task 2 (pickle IPC) | e(p) Task 3 (SharedMemory)")
    t3 = [json.loads(l) for l in open(path, encoding="utf-8")]
    for p in lc.P_MULTI:
        e3 = [r["e_karp_flatt"] for r in t3 if r.get("kind") == "trial" and r["p"] == p]
        print(f"  {p} | {t2_e.get(p)} | {lc.mean(e3)}")
    print(f"\nWritten {path}")


if __name__ == "__main__":
    main()
