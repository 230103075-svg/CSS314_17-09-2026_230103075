"""Task 4 — Iso-work all-pairs N-body weak scaling, N(p) = round(sqrt(p) * N1).

All-pairs softened gravity costs O(N^2) per step, so N(p) = sqrt(p) * N1 keeps the
pairwise work per worker constant (N(p)^2 / p = N1^2). 25 timesteps, semi-implicit
Euler. Two state-exchange mechanisms:
  (a) ipc  : full coordinate arrays pickled to every worker through Pool.map each step,
             parent integrates;
  (b) shm  : positions/velocities/masses live in one multiprocessing.shared_memory
             block; p persistent workers synchronise with multiprocessing.Barrier(p)
             and integrate their own slice.
Both modes perform identical floating-point operations in identical order, so the
final state hash must match bit for bit.
Calibration: N1 such that T1(N1) ~ 160 s for 25 steps.
Run:  python task4_nbody_weak.py
Log:  logs/task4.jsonl
"""
import hashlib
import math
import multiprocessing as mp
import os
import random
import struct
import time
from multiprocessing import shared_memory

import lab_common as lc

TASK = "task4"
STEPS = 25
DT = 1e-3
EPS2 = 1e-3
T_TARGET = 160.0
PROBE_SECONDS = 4.0


def initial_state(n):
    rng = random.Random(int(hashlib.sha256(
        f"task4:{lc.worker_seed_hex(0)}".encode()).hexdigest(), 16))
    xs = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    ys = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    zs = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    vx = [rng.uniform(-0.1, 0.1) for _ in range(n)]
    vy = [rng.uniform(-0.1, 0.1) for _ in range(n)]
    vz = [rng.uniform(-0.1, 0.1) for _ in range(n)]
    ms = [rng.uniform(0.5, 1.5) / n for _ in range(n)]
    return xs, ys, zs, vx, vy, vz, ms


def accel(xs, ys, zs, ms, lo, hi):
    """Accelerations of particles lo..hi-1 from all particles (self term is exactly 0)."""
    ax, ay, az = [], [], []
    pts = list(zip(xs, ys, zs, ms))
    for i in range(lo, hi):
        xi, yi, zi = xs[i], ys[i], zs[i]
        sx = sy = sz = 0.0
        for xj, yj, zj, mj in pts:
            dx = xj - xi
            dy = yj - yi
            dz = zj - zi
            r2 = dx * dx + dy * dy + dz * dz + EPS2
            f = mj / (r2 * math.sqrt(r2))
            sx += dx * f
            sy += dy * f
            sz += dz * f
        ax.append(sx)
        ay.append(sy)
        az.append(sz)
    return ax, ay, az


def integrate(i, a, xs, ys, zs, vx, vy, vz):
    vx[i] += a[0] * DT
    vy[i] += a[1] * DT
    vz[i] += a[2] * DT
    xs[i] += vx[i] * DT
    ys[i] += vy[i] * DT
    zs[i] += vz[i] * DT


def state_hash(xs, ys, zs, vx, vy, vz):
    h = hashlib.sha256()
    for arr in (xs, ys, zs, vx, vy, vz):
        h.update(struct.pack(f"<{len(arr)}d", *arr))
    return h.hexdigest()


def slices(n, p):
    return [(w * n // p, (w + 1) * n // p) for w in range(p)]


# ------------------------------------------------------------------ mode (a): Pool.map IPC
def _spawn_probe(_):
    time.sleep(0.05)
    return os.getpid()


def _report_usage(_):
    time.sleep(0.05)
    return os.getpid(), lc.usage("self")


def ipc_task(args):
    xs, ys, zs, ms, lo, hi = args
    return accel(xs, ys, zs, ms, lo, hi)


def run_ipc(p, n):
    u_self0, u_child0 = lc.usage("self"), lc.usage("children")
    t0 = lc.now_ns()
    pool = mp.Pool(processes=p)
    pids = set()
    while len(pids) < p:
        pids |= set(pool.map(_spawn_probe, range(p), chunksize=1))
    xs, ys, zs, vx, vy, vz, ms = initial_state(n)
    sl = slices(n, p)
    t1 = lc.now_ns()
    serial_ns = 0
    for _ in range(STEPS):
        parts = pool.map(ipc_task, [(xs, ys, zs, ms, lo, hi) for lo, hi in sl], chunksize=1)
        s0 = lc.now_ns()
        for (lo, hi), (ax, ay, az) in zip(sl, parts):          # parent-side integration
            for k, i in enumerate(range(lo, hi)):
                integrate(i, (ax[k], ay[k], az[k]), xs, ys, zs, vx, vy, vz)
        serial_ns += lc.now_ns() - s0
    t2 = lc.now_ns()
    digest = state_hash(xs, ys, zs, vx, vy, vz)
    t3 = lc.now_ns()
    wus = dict(pool.map(_report_usage, range(p), chunksize=1))
    pool.close()
    pool.join()
    t4 = lc.now_ns()
    reduce_ns = serial_ns + (t3 - t2)
    return {
        "parent_pid": os.getpid(), "worker_pids": sorted(pids | set(wus)),
        "t_start_ns": t0, "t_end_ns": t3,
        "T_setup_s": (t1 - t0) / 1e9, "T_parallel_s": (t2 - t1 - serial_ns) / 1e9,
        "T_reduce_s": reduce_ns / 1e9, "T_p_s": (t3 - t0) / 1e9, "T_teardown_s": (t4 - t3) / 1e9,
        "T_parent_integration_s": serial_ns / 1e9,
        "bytes_pickled_per_step_estimate": p * 4 * n * 9,
        "final_digest": digest,
        "worker_rusage": {str(k): v for k, v in wus.items()},
        "rusage_parent": lc.usage_delta(u_self0, lc.usage("self")),
        "rusage_children": lc.usage_delta(u_child0, lc.usage("children")),
    }


# ------------------------------------------------------------------ mode (b): SharedMemory
def shm_worker(name, n, lo, hi, barrier, gate, q):
    u0 = lc.usage("self")
    shm = shared_memory.SharedMemory(name=name)
    try:
        v = shm.buf.cast("d")                    # [x | y | z | vx | vy | vz | m], each n
        ms = v[6 * n:7 * n].tolist()
        gate.wait()                              # setup done
        t0 = lc.now_ns()
        for _ in range(STEPS):
            xs = v[0:n].tolist()
            ys = v[n:2 * n].tolist()
            zs = v[2 * n:3 * n].tolist()
            ax, ay, az = accel(xs, ys, zs, ms, lo, hi)
            barrier.wait()                       # everybody has read the positions
            for k, i in enumerate(range(lo, hi)):
                vxi = v[3 * n + i] + ax[k] * DT
                vyi = v[4 * n + i] + ay[k] * DT
                vzi = v[5 * n + i] + az[k] * DT
                v[3 * n + i] = vxi
                v[4 * n + i] = vyi
                v[5 * n + i] = vzi
                v[i] = xs[i] + vxi * DT
                v[n + i] = ys[i] + vyi * DT
                v[2 * n + i] = zs[i] + vzi * DT
            barrier.wait()                       # everybody has written its slice
        t1 = lc.now_ns()
        v.release()
        q.put({"pid": os.getpid(), "lo": lo, "hi": hi, "compute_s": (t1 - t0) / 1e9,
               "rusage": lc.usage_delta(u0, lc.usage("self"))})
        gate.wait()                              # all steps done
    finally:
        shm.close()


def run_shm(p, n):
    u_self0, u_child0 = lc.usage("self"), lc.usage("children")
    t0 = lc.now_ns()
    state = initial_state(n)
    shm = shared_memory.SharedMemory(create=True, size=7 * n * 8)
    try:
        v = shm.buf.cast("d")
        for k, arr in enumerate(state):
            v[k * n:(k + 1) * n] = memoryview(struct.pack(f"{n}d", *arr)).cast("d")
        barrier = mp.Barrier(p)
        gate = mp.Barrier(p + 1)
        q = mp.Queue()
        procs = [mp.Process(target=shm_worker, args=(shm.name, n, lo, hi, barrier, gate, q))
                 for lo, hi in slices(n, p)]
        for pr in procs:
            pr.start()
        gate.wait()
        t1 = lc.now_ns()
        gate.wait()
        t2 = lc.now_ns()
        cols = [v[k * n:(k + 1) * n].tolist() for k in range(6)]
        digest = state_hash(*cols)
        t3 = lc.now_ns()
        winfo = [q.get() for _ in procs]
        for pr in procs:
            pr.join()
        t4 = lc.now_ns()
        v.release()
    finally:
        shm.close()
        shm.unlink()
    return {
        "parent_pid": os.getpid(), "worker_pids": sorted(pr.pid for pr in procs),
        "t_start_ns": t0, "t_end_ns": t3,
        "T_setup_s": (t1 - t0) / 1e9, "T_parallel_s": (t2 - t1) / 1e9,
        "T_reduce_s": (t3 - t2) / 1e9, "T_p_s": (t3 - t0) / 1e9, "T_teardown_s": (t4 - t3) / 1e9,
        "shm_bytes": 7 * n * 8, "barrier_waits_per_worker": 2 * STEPS,
        "final_digest": digest, "workers": sorted(winfo, key=lambda w: w["lo"]),
        "rusage_parent": lc.usage_delta(u_self0, lc.usage("self")),
        "rusage_children": lc.usage_delta(u_child0, lc.usage("children")),
    }


def calibrate(path):
    n = 200
    while True:
        xs, ys, zs, _, _, _, ms = initial_state(n)
        t0 = time.perf_counter()
        accel(xs, ys, zs, ms, 0, n)
        dt = time.perf_counter() - t0
        if dt >= PROBE_SECONDS:
            break
        n = int(n * max(1.4, math.sqrt(PROBE_SECONDS / max(dt, 1e-3)) * 1.05))
    per_step_target = T_TARGET / STEPS
    n1 = int(round(n * math.sqrt(per_step_target / dt)))
    lc.log(path, {"task": TASK, "kind": "calibration", "probe_N": n, "probe_step_s": dt,
                  "N1": n1, "steps": STEPS, "predicted_T1_s": STEPS * dt * (n1 / n) ** 2})
    print(f"  probe: N={n:,} one step in {dt:.3f} s -> N1 = {n1:,}", flush=True)
    return n1


def main():
    lc.banner("TASK 4 — Iso-work N-body, N(p) = round(sqrt(p) * N1), IPC vs SharedMemory")
    path = lc.open_log(TASK)
    lc.log(path, {"task": TASK, "kind": "host", **lc.host_info()})
    n1 = calibrate(path)
    t1_ref = {}
    for mode, fn in (("ipc", run_ipc), ("shm", run_shm)):
        for p in lc.P_VALUES:
            n = int(round(math.sqrt(p) * n1))
            r = fn(p, n)
            if p == 1:
                t1_ref[mode] = r["T_p_s"]
            rec = {"task": TASK, "kind": "trial", "mode": mode, "p": p, "trial": 1,
                   "W_ratio": p, "N1": n1, "N_p": n, "pair_interactions_per_step": n * n,
                   "steps": STEPS, **r,
                   **lc.metrics(p, r["T_p_s"], r["T_setup_s"], r["T_reduce_s"],
                                t1_ref.get(mode))}
            lc.log(path, rec)
            lc.show(rec)
    print(f"\nWritten {path}")


if __name__ == "__main__":
    main()
