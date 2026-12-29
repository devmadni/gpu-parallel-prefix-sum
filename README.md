# GPU Parallel Prefix Sum (Thrust-Style)

CUDA/C++ project by **Madni Sagheer (SP24-BSCS-0056)**.

A work-efficient Blelloch scan with a bank-conflict-free shared-memory layout and
multi-block handling, used to build stream compaction and radix sort.

## Requirements

- Windows 10/11 with an NVIDIA GPU
- CUDA Toolkit 12.6 (compiler, runtime, Thrust)
- Visual Studio 2022 Build Tools with the C++ workload

## Build and run

Run these in PowerShell from the project folder.

```powershell
.\build.bat
```

```powershell
.\build\pscan.exe demo
```

```powershell
.\build\pscan.exe test
```

```powershell
.\build\pscan.exe bench
```

| Mode    | What it does                                                        |
|---------|---------------------------------------------------------------------|
| `demo`  | Step-by-step 8-element scan, multi-block scan, compaction, sorting  |
| `test`  | Checks every layout, block size and many input sizes against the CPU |
| `bench` | Times everything and writes CSV files to `results/`                 |
| `all`   | All three                                                           |

To reproduce the report (needs Python with `pillow` and `python-docx`), plug in
the charger, then take the median of five benchmark runs, redraw the figures and
rebuild the document:

```powershell
python report\run_benchmarks.py 5
```

```powershell
python report\make_figures.py
```

```powershell
python report\make_report.py
```

## Files

| Path                  | Contents                                             |
|-----------------------|------------------------------------------------------|
| `include/scan.hpp`    | Public API: `ScanPlan`, `BaselinePlan`, `Applications` |
| `include/layout.cuh`  | Shared-memory layouts (linear, padded, skewed)       |
| `src/scan.cu`         | Scan kernels, multi-level driver, conflict analysis  |
| `src/apps.cu`         | Stream compaction and radix sort                     |
| `src/main.cu`         | Demo, tests and benchmarks                           |
| `results/`            | Benchmark output                                     |
| `report/`             | IEEE-format report and its generator                 |
| `VIVA_NOTES.md`       | Questions and answers for the viva                   |

## Using the library

```cpp
pscan::ScanPlan plan(n);                 // allocates the block-total buffers once
plan.exclusiveScan(d_in, d_out, n);      // d_in and d_out are device pointers
plan.inclusiveScan(d_in, d_out, n);
```
