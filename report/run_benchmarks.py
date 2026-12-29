"""Run `pscan bench` several times and keep the per-cell median in results/.

Usage: python report/run_benchmarks.py [runs]
"""
import csv
import ctypes
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TIMED = ("scan_benchmark.csv", "block_size.csv", "bank_stress.csv", "applications.csv")


def power_source():
    """'mains power' or 'battery power' (Windows), otherwise 'unknown power source'."""
    class Status(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("rest", ctypes.c_ubyte * 11)]

    status = Status()
    if sys.platform == "win32" and ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return {0: "battery power", 1: "mains power"}.get(status.ACLineStatus, "unknown power source")
    return "unknown power source"


def read(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.reader(f))


def main():
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    exe = ROOT / "build" / ("pscan.exe" if sys.platform == "win32" else "pscan")
    power = {power_source()}
    tables = {name: [] for name in TIMED}
    for i in range(runs):
        print(f"benchmark run {i + 1} of {runs} ...", flush=True)
        subprocess.run([str(exe), "bench"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        for name in TIMED:
            tables[name].append(read(name))
        power.add(power_source())

    spreads = {"cpu": [], "gpu": []}
    for name, copies in tables.items():
        header, merged = copies[0][0], []
        for r in range(1, len(copies[0])):
            row = [copies[0][r][0]]  # first column is n or block size
            for c in range(1, len(header)):
                values = [float(t[r][c]) for t in copies]
                mid = statistics.median(values)
                row.append(f"{mid:.6g}")
                if mid > 0.1:  # ignore timer noise on tiny measurements
                    kind = "cpu" if header[c].split("_")[-1] == "cpu" else "gpu"
                    spreads[kind].append((max(values) - min(values)) / mid)
            merged.append(row)
        with open(RESULTS / name, "w", newline="") as f:
            csv.writer(f).writerows([header] + merged)

    info = {
        "runs": runs,
        "power": " and ".join(sorted(power)),
        "gpu_spread_percent": round(100 * statistics.median(spreads["gpu"]), 1),
        "cpu_spread_percent": round(100 * statistics.median(spreads["cpu"]), 1),
    }
    (RESULTS / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
