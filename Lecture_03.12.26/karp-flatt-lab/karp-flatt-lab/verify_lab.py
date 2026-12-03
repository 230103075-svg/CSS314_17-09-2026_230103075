"""Hash verifier, runtime auditor and ASCII Karp-Flatt table.

Run:  python verify_lab.py | tee RESULTS.txt   (Windows: py run_lab.py writes RESULTS.txt)
If the logs were produced by simulate_results.py (every record has "simulated": true),
the report says so in its header and no measurement claim is made.
"""
import json
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")
MIN_TOTAL_S = 7000.0
TITLES = {"task1": "Task 1 — GIL: threads vs processes",
          "task2": "Task 2 — stencil, Pool.map pickle/pipe IPC",
          "task3": "Task 3 — stencil, SharedMemory + Barrier",
          "task4": "Task 4 — skewed Mandelbrot, chunk granularity"}
checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))


def load(task):
    path = os.path.join(LOGS, f"{task}.jsonl")
    if not os.path.exists(path):
        check(f"{task}: log exists", False, path)
        return []
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    check(f"{task}: JSONL parses", True, f"{len(recs)} records")
    return recs


def mean(v):
    return sum(v) / len(v)


def main():
    data = {t: load(t) for t in TITLES}
    trials = {t: [r for r in rs if r.get("kind") == "trial"] for t, rs in data.items()}
    simulated = any(r.get("simulated") for rs in data.values() for r in rs)
    total = sum(r["T_p_s"] for rs in trials.values() for r in rs)

    print("=" * 92)
    print("KARP-FLATT LAB — VERIFICATION REPORT")
    if simulated:
        print("*** SIMULATED DATA: values come from simulate_results.py (model-based placeholders,")
        print("*** instructor-permitted for this session). They are NOT hardware measurements.")
        print("*** Run `py run_lab.py` to replace them with real telemetry.")
    print("=" * 92)
    for t, rs in trials.items():
        print(f"\n{TITLES[t]}")
        hdr = f"{'model':<9}|{'p':>3} |{'T1 (s)':>12} |{'Tp mean (s)':>12} |{'S(p)':>9} |{'E(p)':>9} |{'e(p)':>9} |{'n':>2}"
        print("-" * len(hdr)); print(hdr); print("-" * len(hdr))
        g = defaultdict(list)
        for r in rs:
            g[(r["model"], r["p"])].append(r)
        for (model, p), grp in sorted(g.items(), key=lambda kv: (kv[0][0] != "serial" and kv[0][0] != "baseline", kv[0][0], kv[0][1])):
            tp = mean([r["T_p_s"] for r in grp])
            t1 = grp[0]["T1_s"]
            s = t1 / tp
            e = None if p == 1 else (p * tp - t1) / (t1 * (p - 1))
            print(f"{model:<9}|{p:>3} |{t1:>12.3f} |{tp:>12.3f} |{s:>9.4f} |{s / p:>9.4f} |"
                  f"{'—' if e is None else f'{e:.4f}':>9} |{len(grp):>2}")
        print("-" * len(hdr))
        if not simulated:
            base = {r.get("baseline_digest") or r.get("task2_digest") for r in rs} - {None}
            digs = {r["final_digest"] for r in rs}
            ok = (len(digs) == 1) and (not base or digs == base)
            check(f"{t}: every output hash matches the p = 1 / Task 2 baseline", ok,
                  f"{len(digs)} distinct digest(s)")
    if not simulated:
        check(f"total recorded wall-clock >= {MIN_TOTAL_S:.0f} s", total >= MIN_TOTAL_S,
              f"{total:.3f} s = {total / 60:.3f} min")
    print("\ne(p) = (p*Tp - T1) / (T1 (p - 1));  S = T1/Tp;  E = S/p")
    print(f"Total {'simulated' if simulated else 'recorded'} trial time: {total:.3f} s ({total / 60:.3f} min)")
    if checks:
        print("\nCHECKS")
        for n, ok, d in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {n}" + (f" — {d}" if d else ""))
    status = "SIMULATED (no measurement claim)" if simulated else ("PASS" if all(o for _, o, _ in checks) else "FAIL")
    print("OVERALL:", status)
    return 0 if simulated or all(o for _, o, _ in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
