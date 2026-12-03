"""Task 2 — 500-step 1D stencil with Pool.map ghost-cell exchange (pickle / pipe IPC).

Cellular-automaton relaxation on a flat byte domain of L cells:
    new[i] = (a[i-1] + 2 a[i] + a[i+1] + step) & 255,   a[-1] = a[L] = 0
Every step the parent sends each of the p workers its contiguous slice plus one ghost
cell per side through Pool.map (pickled, copied through a pipe) and concatenates the
returned slices. Final SHA-256 of the byte grid must equal Task 3's.
Calibration: L such that T1 ~ 300 s. p in {1, 2, 4, 8} x 3 trials = 12 timed trials.
Run:  python task2_ipc.py      Log: logs/task2.jsonl
"""
import hashlib
import multiprocessing as mp
import os
import random
import time

import lab_common as lc

TASK = "task2"
STEPS = 500
TRIALS = 3
T_TARGET = 300.0
PROBE_SECONDS = 5.0


def initial(L):
    rng = random.Random(int(lc.seed_hex(), 16))
    return bytes(rng.getrandbits(8) for _ in range(L))


def stencil(seg, step):
    """seg = ghost + slice + ghost; returns the updated slice as bytes."""
    return bytes([(seg[i - 1] + 2 * seg[i] + seg[i + 1] + step) & 255
                  for i in range(1, len(seg) - 1)])


def work(args):
    seg, step = args
    return stencil(seg, step)


def _pid(_):
    time.sleep(0.05)
    return os.getpid()


def simulate_serial(L, steps):
    a = initial(L)
    for s in range(steps):
        a = stencil(b"\x00" + a + b"\x00", s)
    return a


def run(p, L):
    a0 = lc.snapshot()
    pool = mp.Pool(p)
    pids = set()
    while len(pids) < p:
        pids |= set(pool.map(_pid, range(p), chunksize=1))
    a = initial(L)
    sl = [(w * L // p, (w + 1) * L // p) for w in range(p)]
    ipc_bytes = 0
    for s in range(STEPS):
        padded = b"\x00" + a + b"\x00"
        tasks = [(padded[lo:hi + 2], s) for lo, hi in sl]
        ipc_bytes += sum(len(t[0]) for t in tasks) * 2
        a = b"".join(pool.map(work, tasks, chunksize=1))
    digest = hashlib.sha256(a).hexdigest()
    a1 = lc.snapshot()
    pool.close()
    pool.join()
    sp = lc.span(a0, a1)
    return {"parent_pid": os.getpid(), "worker_pids": sorted(pids), "T_p_s": sp["wall_ns"] / 1e9,
            "t_start_ns": a0["perf_counter_ns"], "t_end_ns": a1["perf_counter_ns"], **sp,
            "ipc_payload_bytes": ipc_bytes, "final_digest": digest}


def calibrate(path):
    L, steps = 20_000, 20
    while True:
        t0 = time.perf_counter()
        simulate_serial(L, steps)
        dt = time.perf_counter() - t0
        if dt >= PROBE_SECONDS:
            break
        L = int(L * max(2.0, PROBE_SECONDS / max(dt, 1e-3) * 1.1))
    L1 = int(L * (T_TARGET / (dt * STEPS / steps)))
    lc.log(path, {"task": TASK, "kind": "calibration", "probe_L": L, "probe_steps": steps,
                  "probe_s": dt, "L": L1, "steps": STEPS})
    print(f"  probe: L={L:,} x {steps} steps in {dt:.3f} s -> L = {L1:,}", flush=True)
    return L1


def main():
    lc.banner("TASK 2 — Stencil with Pool.map pickle/pipe ghost exchange")
    path = lc.open_log(TASK)
    lc.log(path, {"task": TASK, "kind": "host", **lc.host_info()})
    L = calibrate(path)
    t1s = []
    for p in lc.P_VALUES:
        for trial in range(1, TRIALS + 1):
            r = run(p, L)
            if p == 1:
                t1s.append(r["T_p_s"])
            rec = {"task": TASK, "kind": "trial", "model": "pool_ipc", "p": p, "trial": trial,
                   "L": L, "steps": STEPS, **r, **lc.metrics(p, r["T_p_s"], lc.mean(t1s))}
            lc.log(path, rec)
            lc.show(rec)
    print(f"\nWritten {path}")


if __name__ == "__main__":
    main()
