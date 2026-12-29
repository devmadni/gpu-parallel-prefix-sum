"""Build the IEEE-format report (DOCX) from the benchmark results.

Every measured number in the report is read from results/, so rerun
run_benchmarks.py and make_figures.py first if the hardware or code changes.
"""
import csv
import json
import math
import re
import statistics
from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "report" / "figures"
OUT = ROOT / "report" / "IEEE_Report_SP24-BSCS-0056.docx"
FONT = "Times New Roman"
COLUMN = 3.5  # inches


def read(name):
    with open(RESULTS / name, newline="") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


scan = read("scan_benchmark.csv")
blocks = read("block_size.csv")
stress = read("bank_stress.csv")
apps = read("applications.csv")
banks = read("bank_conflicts.csv")
summary = read("bank_summary.csv")
info = json.loads((RESULTS / "run_info.json").read_text())
gpu = (RESULTS / "device.txt").read_text().strip()


def power_of_two(n):
    return f"2^{int(math.log2(n))}"


def row_at(rows, key, value):
    return next(r for r in rows if r[key] == value)


big = scan[-1]
big_n = int(big["n"])
cpu_speedup = big["cpu"] / big["skewed"]
global_speedup = big["blelloch_global"] / big["skewed"]
hillis_speedup = big["hillis_steele"] / big["skewed"]
thrust_ratio = big["skewed"] / big["thrust"]
app = apps[-1]
compact_speedup = app["compact_cpu"] / app["compact_gpu"]
sort_speedup = app["sort_cpu"] / app["sort_gpu"]
# Time saved by the skewed layout over the linear one in the stress test.
saved = [100 * (1 - r["skewed"] / r["linear"]) for r in stress]
full_diff = max(100 * (max(r[k] for k in ("linear", "padded", "skewed")) /
                       min(r[k] for k in ("linear", "padded", "skewed")) - 1) for r in blocks)
faster = sum(x > 0 for x in saved)
if faster == len(saved):
    stress_claim = f"needs {min(saved):.0f}% to {max(saved):.0f}% less time than the linear layout"
else:
    stress_claim = (f"needs less time than the linear layout at {faster} of {len(saved)} block sizes "
                    f"(median saving {statistics.median(saved):.0f}%)")
padded_diff = max(100 * abs(r["skewed"] - r["padded"]) / r["padded"] for r in stress)
default = row_at(blocks, "block", 256)
largest = row_at(blocks, "block", 2048)
cross = next((r for r in scan if r["skewed"] < r["cpu"]), None)

doc = Document()

normal = doc.styles["Normal"]
normal.font.name = FONT
normal.font.size = Pt(10)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
normal.paragraph_format.space_after = Pt(0)
normal.paragraph_format.space_before = Pt(0)
normal.paragraph_format.line_spacing = 1.0


def page_setup(section):
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin, section.bottom_margin = Inches(0.75), Inches(1)
    section.left_margin = section.right_margin = Inches(0.625)


def set_columns(section, count):
    cols = section._sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        section._sectPr.append(cols)
    cols.set(qn("w:num"), str(count))
    cols.set(qn("w:space"), "360")


def superscripts(p):
    """Turn every 2^x in a paragraph into 2 with a superscript x."""
    for run in list(p.runs):
        parts = re.split(r"(?<=2)\^(\d+|k)", run.text)
        if len(parts) == 1:
            continue
        run.text = parts[0]
        last = run
        for i, part in enumerate(parts[1:], 1):
            new = p.add_run(part)
            if run._r.rPr is not None:  # keep size, small caps and so on
                new._r.insert(0, deepcopy(run._r.rPr))
            new.font.superscript = i % 2 == 1
            last._r.addnext(new._r)
            last = new


def para(text="", size=10, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
         indent=0.14, before=0, after=0, keep=False, mono=False, caps=False):
    p = doc.add_paragraph()
    f = p.paragraph_format
    p.alignment = align
    f.first_line_indent = Inches(indent)
    f.space_before, f.space_after = Pt(before), Pt(after)
    f.keep_with_next = keep
    run = p.add_run(text)
    run.font.size, run.bold, run.italic = Pt(size), bold, italic
    run.font.small_caps = caps
    if mono:
        run.font.name = "Consolas"
    return p


def centre(text, size=10, **kw):
    return para(text, size, align=WD_ALIGN_PARAGRAPH.CENTER, indent=0, **kw)


ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
section_no = 0
sub_no = 0


def h1(title, numbered=True):
    global section_no, sub_no
    if numbered:
        title = f"{ROMAN[section_no]}.  {title}"
        section_no += 1
        sub_no = 0
    centre(title, 10, before=8, after=4, keep=True, caps=True)


def h2(title):
    global sub_no
    para(f"{chr(65 + sub_no)}. {title}", italic=True, indent=0, before=5, after=2, keep=True,
         align=WD_ALIGN_PARAGRAPH.LEFT)
    sub_no += 1


def bullet(text):
    p = para("\u2022  " + text, indent=-0.12)
    p.paragraph_format.left_indent = Inches(0.26)


def code(lines):
    for i, line in enumerate(lines):
        para(line, 8, indent=0, mono=True, align=WD_ALIGN_PARAGRAPH.LEFT,
             before=3 if i == 0 else 0, after=3 if i == len(lines) - 1 else 0,
             keep=i < len(lines) - 1)


def equation(text, number):
    centre(f"{text}        ({number})", 9.5, before=3, after=3, italic=True)


figure_no = 0


def figure(name, caption):
    global figure_no
    figure_no += 1
    p = centre("", before=4, keep=True)
    p.add_run().add_picture(str(FIGURES / name), width=Inches(COLUMN - 0.1))
    centre(f"Fig. {figure_no}.  {caption}", 8, before=2, after=6)


table_no = 0


def border(cell, **edges):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single" if edges.get(edge) else "nil")
        el.set(qn("w:sz"), "6")
        borders.append(el)
    tc_pr.append(borders)


def table(caption, header, rows, widths=None):
    global table_no
    table_no += 1
    centre(f"TABLE {ROMAN[table_no - 1]}", 8, before=6, keep=True)
    centre(caption, 8, caps=True, after=3, keep=True)
    t = doc.add_table(rows=len(rows) + 1, cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths = widths or [COLUMN / len(header)] * len(header)
    margins = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), "30")
        el.set(qn("w:type"), "dxa")
        margins.append(el)
    t._tbl.tblPr.append(margins)
    for r, values in enumerate([header] + rows):
        for c, value in enumerate(values):
            cell = t.cell(r, c)
            cell.width = Inches(widths[c])
            border(cell, top=r == 0, bottom=r == 0 or r == len(rows))
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = r < len(rows)
            run = p.add_run(str(value))
            run.font.size = Pt(7.5)
            run.bold = r == 0
    para("", 6, indent=0)


def ms(v):
    if v < 0.01:
        return f"{v:.4f}"
    return f"{v:.3f}" if v < 10 else f"{v:.1f}"


# ------------------------------------------------------------ title block ---
page_setup(doc.sections[0])
centre("GPU Parallel Prefix Sum (Thrust-Style): A Work-Efficient, Bank-Conflict-Free, "
       "Multi-Block Scan in CUDA", 22, after=10)
centre("Madni Sagheer", 11)
centre("SP24-BSCS-0056", 10)
centre("Department of Computer Science", 10, italic=True)
centre("Parallel and Distributed Computing: Course Project", 10, italic=True, after=12)

body = doc.add_section(WD_SECTION.CONTINUOUS)
page_setup(body)
set_columns(body, 2)

# --------------------------------------------------------------- abstract ---
p = para("", 9, bold=True)
p.runs[0].text = "Abstract\u2014"
p.runs[0].italic = True
r = p.add_run(
    "Prefix sum (scan) is a basic building block of parallel programs, used in stream compaction "
    "and sorting. This paper presents a CUDA C++ implementation of the Blelloch scan with a "
    "Thrust-style interface. It handles inputs of any length through a hierarchy of blocks and "
    "uses an XOR-skewed shared-memory layout under which no warp access in the scan tree has a "
    "bank conflict, without the extra memory of padding. On an NVIDIA RTX 3050 laptop GPU, "
    f"the scan of {big_n:,} 32-bit integers takes {ms(big['skewed'])} ms, which is "
    f"{cpu_speedup:.1f} times faster than a sequential CPU loop and {global_speedup:.1f} times "
    f"faster than a Blelloch scan kept in global memory. Thrust remains {thrust_ratio:.1f} times "
    "faster at this size. In a shared-memory stress test the skewed layout "
    f"{stress_claim}, while the effect on the complete scan is too small to measure reliably.")
r.font.size, r.bold = Pt(9), True
p = para("", 9, bold=True, before=3)
p.runs[0].text = "Index Terms\u2014"
p.runs[0].italic = True
r = p.add_run("CUDA, GPU computing, prefix sum, Blelloch scan, bank conflicts, shared memory, "
              "stream compaction, radix sort.")
r.font.size, r.bold = Pt(9), True

# ----------------------------------------------------------- introduction ---
h1("Introduction")
para("Given an array a[0..n-1] and an associative operator with identity 0, the exclusive scan "
     "produces b[i] = a[0] + ... + a[i-1] with b[0] = 0; the inclusive scan also includes a[i]. "
     "The sequential loop is trivial, but each result depends on the previous one, so it cannot "
     "be split among threads directly. Scan matters because it turns many irregular problems "
     "into regular ones: it tells every thread where to write its output [1], [2].")
para("The goal of this project is an efficient GPU scan of the kind used inside libraries such "
     "as Thrust [9] for stream compaction and sorting. The work covers three points: a "
     "work-efficient algorithm, shared-memory access free of bank conflicts, and correct handling "
     "of inputs far larger than one thread block. The contributions are:")
bullet("a multi-block, multi-level Blelloch scan with exclusive, inclusive and in-place use;")
bullet("a comparison of linear, padded and XOR-skewed shared-memory layouts, with a short "
       "proof that the skewed layout is conflict free;")
bullet("stream compaction and radix sort built on the scan, compared with the CPU and Thrust.")

h1("Background and Related Work")
para("Hillis and Steele [3] scan an array in log2 n steps by adding to each element the one "
     "2^k positions before it. It has few steps but performs O(n log n) additions, so it is not "
     "work-efficient. Blelloch [1] views the array as a balanced binary tree: an up-sweep "
     "computes partial sums toward the root and a down-sweep pushes prefixes back to the leaves. "
     "It performs about 2n additions and n moves, which is O(n) work in 2 log2 n steps.")
para("Harris et al. [4] described a CUDA version that scans blocks in shared memory and combines "
     "them through a scan of block totals, and Sengupta et al. [5] extended scan to segmented "
     "scan and sorting. Merrill and Garland [6] later showed that a single pass over the data "
     "with decoupled look-back reduces memory traffic; modern library scans follow this idea.")
para("GPU shared memory is divided into 32 banks, each delivering one 4-byte word per cycle "
     "[8]. If the 32 threads of a warp request different words from the same bank, the requests "
     "are served one after another. This is a bank conflict. Padding the array is the usual "
     "remedy [4]. XOR-based bank selection is a known technique from interleaved memory "
     "design [7].")

h1("Design")
h2("Block Scan in Shared Memory")
para("Each thread block owns B elements and uses B/2 threads, one for each node on the lowest "
     "tree level. It copies its elements into shared memory, runs the up-sweep, saves the root "
     "as the block total, sets the root to zero and runs the down-sweep. A barrier "
     "(__syncthreads) separates tree levels. Fig. 1 traces the algorithm on eight elements.")
code(["for (d = 1; d < B; d *= 2)      // up-sweep",
      "  for each node j in parallel:",
      "    r = (j+1)*2*d - 1;",
      "    s[r] += s[r-d];",
      "total = s[B-1];  s[B-1] = 0;",
      "for (d = B/2; d >= 1; d /= 2)   // down-sweep",
      "  for each node j in parallel:",
      "    r = (j+1)*2*d - 1;",
      "    t = s[r-d];  s[r-d] = s[r];  s[r] += t;"])
figure("blelloch_tree.png", "Up-sweep and down-sweep of the Blelloch scan on eight elements.")

h2("Bank Conflicts and Memory Layouts")
para("With the identity (linear) layout, element i is stored in word i and bank i mod 32. At "
     "tree level d the threads of a warp access indices that are 2d apart, so they reach only "
     "32/(2d) banks and the conflict degree grows up to 32. Three layouts were implemented. "
     "Linear stores element i at word i. Padded inserts one unused word after every 32 elements:")
equation("p(i) = i + floor(i / 32)", 1)
para("Skewed keeps element i in its own 32-word row but chooses the column by XOR of three "
     "5-bit fields of the index:", indent=0)
equation("bank(i) = (i \u2295 (i >> 5) \u2295 (i >> 10)) mod 32", 2)
equation("p(i) = 32 floor(i / 32) + bank(i)", 3)
para("Within one row the upper bits are constant, so (3) is a permutation of the row: no two "
     "elements collide and no extra memory is needed.")

h2("Why the Skewed Layout Is Conflict Free")
para("Take level d = 2^k and lane l (0 to 31) of warp w. The right child index is "
     "r = (32w + l + 1) 2d - 1. The term 2d\u00b7l occupies bits k+1 to k+5, and these bits are "
     "zero in the rest of the expression, so r = c \u2295 (l << (k+1)) for a value c shared by "
     "the warp. Function (2) is linear over XOR, hence bank(r) = bank(c) \u2295 "
     "bank(l << (k+1)). Bit position q of the index feeds bank bit q mod 5, and five "
     "consecutive positions have five different residues. The 32 lanes therefore map to 32 "
     "different banks. The same argument holds for the left child r - d. It applies to indices "
     "below 2^15, which covers every block size used here.")

h2("Multi-Block Hierarchy")
para("An input of n elements is cut into ceil(n/B) blocks. Level 0 scans every block and writes "
     "one total per block. The array of totals is then scanned by the same routine, recursively, "
     "until it fits in one block. Finally, each block adds its scanned total, which is the sum of "
     "all earlier blocks, to its elements. A partial last block is filled with zeros in shared "
     "memory, so n need not be a power of two. All buffers for the totals are allocated once, "
     "and together they need about n/(B-1) extra words.")
code(["scan(in, out, n):",
      "  totals = blockScan(in, out, n)   // kernel 1",
      "  if (blocks > 1):",
      "    scan(totals, totals, blocks)   // recursion",
      "    addOffsets(out, totals, n)     // kernel 2"])

h2("Applications")
para("Stream compaction marks each element that satisfies a predicate with a flag of 1, takes "
     "the exclusive scan of the flags, and writes each kept element to the position given by "
     "the scan. The output keeps the input order. Radix sort repeats a stable split for each of "
     "the 32 key bits, lowest first [10]: keys whose bit is 0 are moved to the front using the "
     "scan of the zero flags, and the remaining keys follow them.")

# --------------------------------------------------------- implementation ---
h1("Implementation")
para("The library is written in C++17 and CUDA. ScanPlan allocates temporary buffers in its "
     "constructor and offers exclusiveScan and inclusiveScan on device pointers. The block "
     "kernel is a template over the block size and the layout, so the index mapping is compiled "
     "into each variant with no run-time branch. BaselinePlan provides the Hillis-Steele scan "
     "and a Blelloch scan that keeps the whole tree in global memory with one kernel per level. "
     "Applications provides compaction and sorting. The default block size is 256 elements.")

# ------------------------------------------------------------ methodology ---
h1("Experimental Method")
table("Test Platform", ["Item", "Value"], [
    ["GPU", gpu.split(" (")[0]],
    ["Streaming multiprocessors", "20 (compute capability 8.6)"],
    ["CPU", "Intel Core Ultra 9 185H"],
    ["Operating system", "Windows 11"],
    ["Driver / CUDA Toolkit", "566.07 / 12.6"],
    ["Host compiler", "MSVC 19.44 (Visual Studio 2022)"],
    ["Power source", info["power"]],
], [1.5, 2.0])
para("Inputs are pseudo-random 32-bit integers with a fixed seed. GPU times are measured with "
     "CUDA events around the operation, with the data already on the device; host-device "
     "transfer is not included. Each measurement is warmed up for at least 200 ms. CPU "
     "baselines are single threaded (a plain loop, std::copy_if and std::sort) and write into "
     "preallocated memory, except that std::sort works in place. Each program run takes the "
     f"median of several samples, and the tables give the median of {info['runs']} program "
     f"runs. The median spread between runs, (max - min)/median, was "
     f"{info['gpu_spread_percent']}% for GPU timings and {info['cpu_spread_percent']}% for "
     "CPU timings (measurements under 0.1 ms excluded). Every benchmarked scan, compaction and sort result is "
     "compared with a CPU reference; the stress test is not checked, because its output is "
     "meaningless by design. A separate test mode passed 882 checks covering 18 input sizes "
     "from 1 to 5,000,011, all layouts and block sizes, exclusive, inclusive and in-place use, "
     "both baselines and both applications.")

# ---------------------------------------------------------------- results ---
h1("Results")
h2("Bank Conflict Degree")
para("Table II lists the largest number of words that one warp requests from one bank at each "
     "tree level for a block of 1024 elements. The values come from evaluating the index "
     "mapping used by the kernel, not from hardware counters. Table III gives the worst level "
     "for each block size.")
table("Conflict Degree per Tree Level, B = 1024 (1 = No Conflict)",
      ["Child distance d", "Linear", "Padded", "Skewed"],
      [[int(r["stride"]), int(r["linear"]), int(r["padded"]), int(r["skewed"])] for r in banks])
table("Worst Conflict Degree by Block Size", ["B", "Linear", "Padded", "Skewed"],
      [[int(r["block"]), int(r["linear"]), int(r["padded"]), int(r["skewed"])] for r in summary])
para("Padding removes all conflicts up to B = 1024, because the levels with large strides then "
     "have fewer than 32 active threads. At B = 2048 it leaves a two-way conflict. The skewed "
     "layout has none at any tested size.")

h2("Effect of the Layout on Run Time")
para("The stress test repeats the in-block tree 100 times after a single load, so that shared "
     "memory and barriers dominate. Table IV and Fig. 2 show that the skewed layout "
     f"{stress_claim}. Padded and skewed differ by at most {padded_diff:.0f}%. The gain is far "
     "smaller than the conflict degree suggests: only some levels conflict, and those with the "
     "highest degree involve few threads.")
table("Stress Test, 2^18 Elements, 100 Repetitions (ms)", ["B", "Linear", "Padded", "Skewed"],
      [[int(r["block"]), ms(r["linear"]), ms(r["padded"]), ms(r["skewed"])] for r in stress])
figure("bank_stress.png", "Shared-memory stress test by layout and block size.")
para("Table V repeats the comparison for the complete scan of 2^24 elements. The fastest and "
     f"slowest layout at one block size differ by at most {full_diff:.0f}%, "
     + (f"which is within the {info['gpu_spread_percent']}% spread between runs. "
        if full_diff <= info["gpu_spread_percent"] else "with no large or consistent winner. ")
     + "Global memory traffic dominates "
     "the run time, and the XOR costs a few extra instructions. The block size matters more. A "
     f"block of 2048 elements takes {largest['skewed'] / default['skewed']:.2f} times as long as "
     "one of 256, which is likely due to the extra tree levels, each with a barrier across "
     "1024 threads.")
table("Complete Scan of 2^24 Elements by Block Size (ms)", ["B", "Linear", "Padded", "Skewed"],
      [[int(r["block"]), ms(r["linear"]), ms(r["padded"]), ms(r["skewed"])] for r in blocks])

h2("Scan Performance")
keys = ["cpu", "hillis_steele", "blelloch_global", "linear", "padded", "skewed", "thrust"]
table("Exclusive Scan Time (ms), B = 256",
      ["n", "CPU", "H-S", "Global", "Linear", "Padded", "Skewed", "Thrust"],
      [[power_of_two(r["n"])] + [ms(r[k]) for k in keys] for r in scan],
      [0.38] + [0.445] * 7)
figure("scan_time.png", "Scan time against input size (logarithmic axes).")
crossover = (f"The block scan overtakes the CPU from n = {power_of_two(cross['n'])}. "
             if cross else "")
para(f"For small inputs the CPU wins, since launching a kernel costs tens of microseconds. "
     f"{crossover}At n = {power_of_two(big_n)} it is {cpu_speedup:.1f} times faster than the "
     f"CPU, {global_speedup:.1f} times faster than the global-memory Blelloch scan and "
     f"{hillis_speedup:.1f} times faster than Hillis-Steele (Fig. 4). The global-memory version "
     "launches one kernel per tree level and reaches memory with large strides, which explains "
     "most of its cost.")
figure("throughput.png", "Scan throughput against input size.")

h2("Applications")
table("Compaction and Sorting Time (ms)",
      ["n", "Copy CPU", "Copy ours", "Copy Thrust", "Sort CPU", "Sort ours", "Sort Thrust"],
      [[power_of_two(r["n"])] + [ms(r[k]) for k in ("compact_cpu", "compact_gpu", "compact_thrust",
                                                    "sort_cpu", "sort_gpu", "sort_thrust")]
       for r in apps], [0.38] + [0.52] * 6)
para(f"At n = {power_of_two(app['n'])}, compaction is {compact_speedup:.1f} times faster than "
     f"std::copy_if and radix sort is {sort_speedup:.1f} times faster than std::sort. Thrust is "
     f"{app['compact_gpu'] / app['compact_thrust']:.1f} times faster than our compaction and "
     f"{app['sort_gpu'] / app['sort_thrust']:.1f} times faster than our sort.")

# ------------------------------------------------------------- discussion ---
h1("Discussion and Limitations")
para("Thrust is faster for large inputs. Our scan writes the output in the block pass and then "
     "reads and writes it again to add the offsets, whereas a single-pass scan [6] touches each "
     "element once. Our sort handles one bit per pass and so needs 32 passes; library radix "
     "sorts process several bits per pass and need far fewer [10]. For mid-sized inputs Thrust "
     "was sometimes slower than our scan; it allocates temporary storage inside each call, "
     "which may be the reason, but this was not verified.")
para("The study has limits. It uses one laptop GPU under Windows, where timings varied "
     "noticeably between runs, so small differences should not be read as real. The "
     "conflict degrees are derived from the index pattern and were not confirmed with a "
     "hardware profiler. Only addition of 32-bit unsigned integers is supported, with "
     "wrap-around on overflow. Natural extensions are a single-pass scan, a reduce-then-scan "
     "variant that avoids the second write, a 4-bit radix sort, and templates over the element "
     "type and operator.")

h1("Conclusion")
para("A work-efficient, multi-block Blelloch scan was implemented in CUDA and used for stream "
     "compaction and radix sort. An XOR-skewed layout removes every bank conflict in the scan "
     "tree without extra memory. Measurements put the benefit in perspective: it is visible "
     "when shared memory dominates, but global memory traffic and kernel structure decide the "
     f"speed of the full scan. The implementation is {cpu_speedup:.1f} times faster than a CPU "
     f"loop at {big_n:,} elements and shows where production libraries gain their advantage.")

h1("References", numbered=False)
refs = [
    "G. E. Blelloch, \u201cPrefix sums and their applications,\u201d School of Computer Science, "
    "Carnegie Mellon Univ., Tech. Rep. CMU-CS-90-190, 1990.",
    "G. E. Blelloch, \u201cScans as primitive parallel operations,\u201d IEEE Trans. Comput., "
    "vol. 38, no. 11, pp. 1526\u20131538, Nov. 1989.",
    "W. D. Hillis and G. L. Steele, Jr., \u201cData parallel algorithms,\u201d Commun. ACM, "
    "vol. 29, no. 12, pp. 1170\u20131183, Dec. 1986.",
    "M. Harris, S. Sengupta, and J. D. Owens, \u201cParallel prefix sum (scan) with CUDA,\u201d "
    "in GPU Gems 3, H. Nguyen, Ed. Boston, MA, USA: Addison-Wesley, 2007, ch. 39.",
    "S. Sengupta, M. Harris, Y. Zhang, and J. D. Owens, \u201cScan primitives for GPU "
    "computing,\u201d in Proc. Graphics Hardware, 2007, pp. 97\u2013106.",
    "D. Merrill and M. Garland, \u201cSingle-pass parallel prefix scan with decoupled "
    "look-back,\u201d NVIDIA, Tech. Rep. NVR-2016-002, 2016.",
    "B. R. Rau, \u201cPseudo-randomly interleaved memory,\u201d in Proc. 18th Int. Symp. "
    "Computer Architecture (ISCA), 1991, pp. 74\u201383.",
    "NVIDIA Corp., CUDA C++ Programming Guide, ver. 12.6, 2024.",
    "N. Bell and J. Hoberock, \u201cThrust: A productivity-oriented library for CUDA,\u201d in "
    "GPU Computing Gems, Jade Edition. Waltham, MA, USA: Morgan Kaufmann, 2011, ch. 26.",
    "N. Satish, M. Harris, and M. Garland, \u201cDesigning efficient sorting algorithms for "
    "manycore GPUs,\u201d in Proc. IEEE Int. Symp. Parallel and Distributed Processing "
    "(IPDPS), 2009.",
]
for i, ref in enumerate(refs, 1):
    p = para(f"[{i}]  {ref}", 8, indent=-0.25)
    p.paragraph_format.left_indent = Inches(0.25)

for p in doc.paragraphs:
    superscripts(p)
for t in doc.tables:
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                superscripts(p)
doc.save(OUT)
print("report written to", OUT)
