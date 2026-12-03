# gustafson-scaling-lab

Gustafson's law & weak-scaling empirical analysis in pure Python (standard library only).
Instructor: Sufyan Mustafa · Ungraded practice · Individual.

| File | Purpose |
|---|---|
| `task1_mc.py` | Calibration (T1 in [180, 210] s) + quasi-Monte Carlo path integral, p ∈ {1,2,4,8} × 3 trials |
| `task2_membw.py` | Private `array('Q')` buffers, 40 random-stride RMW sweeps, L3/DRAM contention, 2 trials |
| `task3_serial_dom.py` | Parallel SHA-256 candidate extraction + single-process merge/dedup/correlation, growing αp |
| `task4_nbody_weak.py` | All-pairs N-body, N(p) = √p·N1, Pool.map IPC vs SharedMemory + Barrier(p), identical hashes |
| `lab_common.py` | Telemetry: PIDs, `perf_counter_ns`, CPU user/sys, peak RSS, context switches, JSONL logging |
| `verify_gustafson.py` | Log validation, task-4 hash audit, ≥ 5,700 s gate, ASCII table |
| `run_lab.py` | Runs tasks 1→4, commits each `logs/taskN.jsonl` right after the task, writes `RESULTS.txt` |
| `RESULTS.txt` | Exact stdout of `verify_gustafson.py` |
| `logs/` | Raw per-trial telemetry |

Definitions: αp = (T_setup + T_reduce) / T_p, E_weak(p) = T1(W1) / Tp(p·W1), S_scaled(p) = p − αp(p − 1).

Run: `python run_lab.py` (Windows: `py run_lab.py`), then `git push -u origin main`.
On Windows, `resource` and `os.uname` do not exist: CPU times come from `os.times()`, peak RSS
from `GetProcessMemoryInfo` (ctypes), the node name from `platform.uname().node`, and the
voluntary/involuntary context-switch counters are recorded as `null`.
