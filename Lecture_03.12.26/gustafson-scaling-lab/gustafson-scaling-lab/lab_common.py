"""Shared telemetry helpers for the Gustafson weak-scaling lab (standard library only).

Works on Linux/macOS (resource.getrusage) and on Windows, where `resource` and
`os.uname` do not exist: there CPU times come from os.times(), peak RSS from the
Win32 GetProcessMemoryInfo call (via ctypes), and voluntary/involuntary context
switch counters are recorded as null because Windows does not expose them through
the standard library.
"""
import ctypes
import getpass
import hashlib
import json
import math
import os
import platform
import sys
import time

try:
    import resource  # POSIX only
except ImportError:  # Windows
    resource = None

IS_WIN = os.name == "nt"
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
P_VALUES = (1, 2, 4, 8)


# ---------------------------------------------------------------- identity
def nodename():
    try:
        return os.uname().nodename
    except AttributeError:          # Windows
        return platform.uname().node


def login():
    try:
        return os.getlogin()
    except OSError:
        return getpass.getuser()


def worker_seed_hex(worker_id):
    """Spec: sha256(f"{os.uname().nodename}:{os.getlogin()}:{worker_id}")."""
    return hashlib.sha256(f"{nodename()}:{login()}:{worker_id}".encode()).hexdigest()


def now_ns():
    return time.perf_counter_ns()


# ---------------------------------------------------------------- memory / rusage
if IS_WIN:
    class _PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    def _win_mem():
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        fn = k32.K32GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PMC), ctypes.c_ulong]
        if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize // 1024, pmc.PageFaultCount
        return None, None


def usage(who="self"):
    """CPU user/system seconds, peak RSS (KiB) and context switches."""
    if resource is not None:
        r = resource.getrusage(resource.RUSAGE_SELF if who == "self" else resource.RUSAGE_CHILDREN)
        maxrss = r.ru_maxrss // 1024 if sys.platform == "darwin" else r.ru_maxrss
        return {"utime_s": r.ru_utime, "stime_s": r.ru_stime, "maxrss_kib": maxrss,
                "nvcsw": r.ru_nvcsw, "nivcsw": r.ru_nivcsw, "majflt": r.ru_majflt,
                "minflt": r.ru_minflt, "source": "resource.getrusage"}
    t = os.times()
    if who == "self":
        rss, faults = _win_mem()
        return {"utime_s": t.user, "stime_s": t.system, "maxrss_kib": rss,
                "nvcsw": None, "nivcsw": None, "page_faults": faults,
                "source": "os.times + GetProcessMemoryInfo (Windows)"}
    return {"utime_s": t.children_user, "stime_s": t.children_system, "maxrss_kib": None,
            "nvcsw": None, "nivcsw": None, "source": "os.times (Windows children)"}


def usage_delta(before, after):
    out = {}
    for k, v in after.items():
        b = before.get(k)
        if k in ("maxrss_kib", "source"):
            out[k] = v
        elif isinstance(v, (int, float)) and isinstance(b, (int, float)):
            out[k] = v - b
        else:
            out[k] = v
    return out


def total_ram_bytes():
    try:
        if IS_WIN:
            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = MS()
            ms.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            return int(ms.ullTotalPhys)
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except Exception:  # noqa: BLE001
        return None


def host_info():
    return {"nodename": nodename(), "login": login(), "platform": platform.platform(),
            "machine": platform.machine(), "processor": platform.processor(),
            "cpu_count": os.cpu_count(), "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "total_ram_bytes": total_ram_bytes(), "parent_pid": os.getpid()}


# ---------------------------------------------------------------- logging / metrics
def open_log(task_name):
    os.makedirs(LOG_DIR, exist_ok=True)
    path = os.path.join(LOG_DIR, f"{task_name}.jsonl")
    open(path, "w", encoding="utf-8").close()        # fresh log for a fresh run
    return path


def log(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def metrics(p, t_p, t_setup, t_reduce, t1_ref):
    alpha = (t_setup + t_reduce) / t_p
    e_weak = (t1_ref / t_p) if t1_ref else None
    return {"alpha_p": alpha, "E_weak": e_weak,
            "S_scaled": p - alpha * (p - 1),
            "S_scaled_empirical": (p * e_weak) if e_weak is not None else None,
            "T1_reference_s": t1_ref}


def mean(v):
    return sum(v) / len(v) if v else None


def banner(text):
    print("=" * 78)
    print(text)
    print("=" * 78, flush=True)


def show(rec):
    print(f"  p={rec['p']} trial={rec.get('trial')} {rec.get('mode', '')}"
          f"  Tp={rec['T_p_s']:.3f}s  setup={rec['T_setup_s']:.3f}s  "
          f"parallel={rec['T_parallel_s']:.3f}s  reduce={rec['T_reduce_s']:.3f}s  "
          f"alpha={rec['alpha_p']:.6f}"
          + (f"  E={rec['E_weak']:.6f}" if rec.get("E_weak") is not None else ""),
          flush=True)


def isfinite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)
