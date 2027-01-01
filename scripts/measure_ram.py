"""Measure how much RAM ask() really needs, stage by stage (Windows). Uses no API calls (cache-only).

  python scripts/measure_ram.py                  # tree-tuned, with the citation check
  python scripts/measure_ram.py --no-check       # without the NLI model
  python scripts/measure_ram.py --method flat

Why: a free web host gives a fixed amount of RAM. Before choosing one we need the real number, not a guess.
"working set" = RAM the process holds right now; "peak" = the highest it reached; "private" = memory only this
process owns (what a host's limit usually counts). Reads the numbers from Windows (psapi), no extra package.
"""
import argparse
import ctypes
import ctypes.wintypes as wt
import sys
import time

sys.path.insert(0, "src")
sys.stdout.reconfigure(encoding="utf-8")


class COUNTERS(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


def mem():
    """Return (working set, peak working set, private bytes), all in MB, for this process."""
    c = COUNTERS()
    c.cb = ctypes.sizeof(c)
    h = ctypes.windll.kernel32.GetCurrentProcess()
    ctypes.windll.kernel32.GetCurrentProcess.restype = wt.HANDLE
    ctypes.windll.psapi.GetProcessMemoryInfo(wt.HANDLE(h), ctypes.byref(c), c.cb)
    mb = lambda b: round(b / 1024 / 1024)
    return mb(c.WorkingSetSize), mb(c.PeakWorkingSetSize), mb(c.PagefileUsage)


rows = []


def mark(stage, t0):
    ws, peak, priv = mem()
    rows.append((stage, ws, peak, priv, round(time.time() - t0, 1)))


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--method", default="tree-tuned", choices=["flat", "tree-tuned", "tree-faithful"])
ap.add_argument("--no-check", action="store_true")
ap.add_argument("--eval", type=int, default=3, help="a cached evaluation question (default 3)")
args = ap.parse_args()

t0 = time.time()
mark("python started", t0)

import numpy  # noqa: E402,F401
import torch  # noqa: E402,F401
mark("after import numpy + torch", t0)

from medrag.data import load_questions  # noqa: E402
from medrag.pipeline import MedRAG  # noqa: E402
mark("after import medrag", t0)

q = load_questions()[args.eval]["question"]
rag = MedRAG.build(args.method, cache_only=True)
mark(f"after build ({args.method}: pool, embedder, embeddings" + (", tree)" if args.method != "flat" else ")"), t0)

r = rag.ask(q, check=False)
mark("after first ask, check skipped", t0)
if not args.no_check:
    r = rag.ask(q, check=True)
    mark("after first ask WITH NLI citation check", t0)
    for _ in range(3):
        rag.ask(q, check=True)
    mark("after 3 more asks (steady state)", t0)

print(f"\nmethod={args.method}  check={'off' if args.no_check else 'on'}  (MB; process-wide, Windows)")
print(f"{'stage':<62}{'now':>7}{'peak':>7}{'private':>9}{'secs':>7}")
for s, ws, peak, priv, secs in rows:
    print(f"{s:<62}{ws:>7}{peak:>7}{priv:>9}{secs:>7}")
