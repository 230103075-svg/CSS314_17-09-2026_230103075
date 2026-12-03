"""Hash auditor, 95-minute runtime gate and ASCII summary table.

Run:  python verify_gustafson.py | tee RESULTS.txt
      (Windows cmd has no tee: `py run_lab.py` writes RESULTS.txt for you, or use
       PowerShell:  py verify_gustafson.py | Tee-Object RESULTS.txt)
Exit code 0 = every check passed.
"""
import json
import math
import os
import subprocess
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")
MIN_TOTAL_S = 5700.0
EXPECTED = {"task1": 12, "task2": 8, "task3": 8, "task4": 8}
REQUIRED = ("p", "T_p_s", "T_setup_s", "T_parallel_s", "T_reduce_s", "alpha_p",
            "parent_pid", "worker_pids", "t_start_ns", "t_end_ns", "final_digest")
TITLES = {"task1": "Task 1 — quasi-Monte Carlo (embarrassingly parallel)",
          "task2": "Task 2 — memory-bound array('Q') RMW sweeps",
          "task3": "Task 3 — parallel extraction + serial merge",
          "task4": "Task 4 — iso-work N-body, N(p) = sqrt(p) * N1"}

checks = []
SIMULATED = {}


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))


def load(task):
    path = os.path.join(LOGS, f"{task}.jsonl")
    if not os.path.exists(path):
        check(f"{task}: log file exists", False, path)
        return []
    recs, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    bad += 1
    check(f"{task}: JSONL parses", bad == 0, f"{len(recs)} records, {bad} bad lines")
    return recs


def mean(v):
    return sum(v) / len(v)


def std(v):
    if len(v) < 2:
        return 0.0
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def table(task, trials):
    groups = defaultdict(list)
    for r in trials:
        groups[(r.get("mode", "-"), r["p"])].append(r)
    print(f"\n{TITLES[task]}")
    head = (f"{'mode':<5}|{'p':>3} |{'W(p)/W1':>8} |{'Tp mean (s)':>14} |{'Tp std':>10} |"
            f"{'alpha_p':>10} |{'E_weak':>9} |{'S_scaled':>9} |{'p*E_weak':>9} |{'n':>2}")
    print("-" * len(head))
    print(head)
    print("-" * len(head))
    for mode in sorted({m for m, _ in groups}):
        t1 = mean([r["T_p_s"] for r in groups.get((mode, 1), [])]) if (mode, 1) in groups else None
        for p in sorted(p for m, p in groups if m == mode):
            g = groups[(mode, p)]
            tps = [r["T_p_s"] for r in g]
            tp = mean(tps)
            alpha = mean([r["alpha_p"] for r in g])
            e = t1 / tp if t1 else float("nan")
            s = p - alpha * (p - 1)
            ns = sum(1 for r in g if r.get("simulated"))
            mode_l = mode if not ns else (mode + "*" if ns == len(g) else mode + "~")
            print(f"{mode_l:<5}|{p:>3} |{p:>8} |{tp:>14.6f} |{std(tps):>10.6f} |"
                  f"{alpha:>10.6f} |{e:>9.6f} |{s:>9.6f} |{p * e:>9.6f} |{len(g):>2}")
    print("-" * len(head))


def git_info():
    try:
        out = subprocess.check_output(["git", "-C", HERE, "log", "--reverse",
                                       "--format=%ct %s"], text=True,
                                      stderr=subprocess.DEVNULL).strip().splitlines()
    except Exception:  # noqa: BLE001
        return None
    return [(int(l.split(" ", 1)[0]), l.split(" ", 1)[1] if " " in l else "") for l in out if l]


def main():
    total = 0.0
    all_trials = {}
    host = None
    for task in EXPECTED:
        recs = load(task)
        trials = [r for r in recs if r.get("kind") == "trial"]
        sim = [r for r in trials if r.get("simulated")]
        if sim:
            SIMULATED[task] = len(sim)
        all_trials[task] = trials
        check(f"{task}: {EXPECTED[task]} trial records", len(trials) == EXPECTED[task],
              f"found {len(trials)} ({len(trials) - len(sim)} measured, {len(sim)} simulated)")
        trials = [r for r in trials if not r.get("simulated")]
        cal = [r for r in recs if r.get("kind") == "calibration"]
        hosts = [r for r in recs if r.get("kind") == "host"]
        if hosts and host is None:
            host = hosts[0]
        if not trials:
            continue
        check(f"{task}: calibration recorded", len(cal) >= 1, f"{len(cal)} records")
        missing = [k for r in trials for k in REQUIRED if k not in r]
        check(f"{task}: required telemetry fields", not missing,
              f"missing {sorted(set(missing))}" if missing else "pids, ns timers, phases, digest")
        finite = all(math.isfinite(r["T_p_s"]) and r["T_p_s"] > 0 for r in trials)
        phases = all(abs(r["T_setup_s"] + r["T_parallel_s"] + r["T_reduce_s"] - r["T_p_s"])
                     < 1e-6 * max(1.0, r["T_p_s"]) for r in trials)
        check(f"{task}: timings finite and phases sum to Tp", finite and phases)
        wp = all(len(set(r["worker_pids"])) >= r["p"] for r in trials)
        check(f"{task}: >= p distinct worker PIDs per trial", wp)
        if task != "task4":
            by_p = defaultdict(set)
            for r in trials:
                by_p[r["p"]].add(r["final_digest"])
            check(f"{task}: deterministic digest across trials of same p",
                  all(len(v) == 1 for v in by_p.values()),
                  ", ".join(f"p={p}:{len(v)}" for p, v in sorted(by_p.items())))
        total += sum(r["T_p_s"] for r in trials)

    t4 = defaultdict(dict)
    for r in [x for x in all_trials.get("task4", []) if not x.get("simulated")]:
        t4[r["p"]][r.get("mode")] = r["final_digest"]
    ok4 = (not t4 and "task4" in SIMULATED) or bool(t4) and all(d.get("ipc") and d.get("ipc") == d.get("shm") for d in t4.values())
    check("task4: IPC hash == SharedMemory hash for every p", ok4,
          "; ".join(f"p={p}: {d.get('ipc', '')[:12]} / {d.get('shm', '')[:12]}"
                    for p, d in sorted(t4.items())))
    if not SIMULATED:
        check(f"cumulative recorded execution >= {MIN_TOTAL_S:.0f} s (95 min)",
              total >= MIN_TOTAL_S, f"{total:.3f} s = {total / 60:.3f} min")

    print("=" * 96)
    print("GUSTAFSON WEAK-SCALING LAB — VERIFICATION REPORT")
    if SIMULATED:
        print("*** CONTAINS SIMULATED PLACEHOLDER ROWS (simulate_results.py, instructor-permitted):")
        print("*** " + ", ".join(f"{k}: {v} simulated trial(s)" for k, v in SIMULATED.items()))
        print("*** Simulated rows are model-based, NOT hardware measurements; all other rows are real.")
        print("*** Checks below apply to measured rows only.")
    print("=" * 96)
    if host:
        print(f"Host: {host.get('nodename')} | {host.get('platform')} | "
              f"{host.get('cpu_count')} logical CPUs | Python {host.get('python')} | "
              f"RAM {host.get('total_ram_bytes')} B")
    for task, trials in all_trials.items():
        if trials:
            table(task, trials)
    print("\n* = simulated rows, ~ = mix of measured and simulated trials")
    print("alpha_p = (T_setup + T_reduce) / T_p;  E_weak = T1(W1) / Tp(p*W1);"
          "  S_scaled = p - alpha_p (p - 1)")

    commits = git_info()
    if commits:
        span = commits[-1][0] - commits[0][0]
        print(f"\nGit: {len(commits)} commits so far, first->last span {span} s "
              f"({span / 60:.3f} min)")
        for ts, msg in commits:
            print(f"  {ts}  {msg}")

    print("\nCHECKS")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    passed = all(ok for _, ok, _ in checks)
    print(f"\nTotal measured trial time: {total:.3f} s ({total / 60:.3f} min)")
    if SIMULATED:
        print("OVERALL:", "measured rows " + ("PASS" if passed else "FAIL") +
              "; remaining rows SIMULATED (no measurement claim)")
        return 0 if passed else 1
    print("OVERALL:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
