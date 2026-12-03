"""One-command runner: Task 1 -> commit -> Task 2 -> commit -> ... -> verify -> commit.

    python run_lab.py            (Windows: py run_lab.py)
    python run_lab.py --from 3   (resume from Task 3 if a run was interrupted)

Every task's raw JSONL log is committed to git the moment that task finishes, so the
commit timestamps follow the real wall-clock progression of the experiment.
On Windows the runner also asks the OS not to sleep while the benchmark runs.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = [
    ("task1_gil.py", "logs/task1.jsonl", "Task 1: GIL vs process Karp-Flatt telemetry"),
    ("task2_ipc.py", "logs/task2.jsonl", "Task 2: Pool.map IPC stencil telemetry"),
    ("task3_shm.py", "logs/task3.jsonl", "Task 3: SharedMemory stencil telemetry"),
    ("task4_granularity.py", "logs/task4.jsonl", "Task 4: chunk granularity telemetry"),
]
SOURCES = ["lab_common.py", "task1_gil.py", "task2_ipc.py", "task3_shm.py",
           "task4_granularity.py", "verify_lab.py", "run_lab.py", "simulate_results.py",
           "README.md", ".gitignore"]


def git(*args, check=True):
    return subprocess.run(["git", *args], cwd=HERE, check=check, text=True,
                          capture_output=True)


def commit(paths, msg):
    git("add", *[p for p in paths if os.path.exists(os.path.join(HERE, p))])
    r = git("commit", "-m", msg, check=False)
    print(f"[git] {msg}: {'committed' if r.returncode == 0 else r.stdout.strip() or r.stderr.strip()}",
          flush=True)


def prevent_sleep():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def main():
    start = 1
    if "--from" in sys.argv:
        start = int(sys.argv[sys.argv.index("--from") + 1])
    try:
        git("--version")
    except Exception:  # noqa: BLE001
        sys.exit("git is not installed. Install Git for Windows (https://git-scm.com) first.")
    if not os.path.isdir(os.path.join(HERE, ".git")):
        git("init")
        git("branch", "-M", "main", check=False)
    if not git("config", "user.name", check=False).stdout.strip() or \
            not git("config", "user.email", check=False).stdout.strip():
        sys.exit('Set your git identity first:\n  git config --global user.name "Your Name"\n'
                 '  git config --global user.email "you@example.com"')
    prevent_sleep()
    if start == 1:
        commit(SOURCES, "Add Karp-Flatt lab sources")
    t0 = time.time()
    for k, (script, log, msg) in enumerate(TASKS, start=1):
        if k < start:
            continue
        print(f"\n>>> {script}   (elapsed {(time.time() - t0) / 60:.1f} min)", flush=True)
        r = subprocess.run([sys.executable, script], cwd=HERE)
        if r.returncode != 0:
            sys.exit(f"{script} failed. Fix the problem and resume with: py run_lab.py --from {k}")
        commit([log], msg)
    print("\n>>> verify_lab.py | tee RESULTS.txt", flush=True)
    r = subprocess.run([sys.executable, "verify_lab.py"], cwd=HERE,
                       capture_output=True, text=True, encoding="utf-8")
    print(r.stdout, end="")
    with open(os.path.join(HERE, "RESULTS.txt"), "w", encoding="utf-8") as f:
        f.write(r.stdout)
    commit(["RESULTS.txt"], "Add verify_lab.py output (RESULTS.txt)")
    print(f"\nDONE in {(time.time() - t0) / 60:.1f} min. Now push: git push -u origin main")


if __name__ == "__main__":
    main()
