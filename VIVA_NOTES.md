# Viva Notes: GPU Parallel Prefix Sum

For exact timings, quote the tables in the report.

## One-minute summary

"I implemented a parallel prefix sum in CUDA using the Blelloch algorithm. Each
thread block scans its part in shared memory, the block totals are scanned
recursively, and each block adds its offset. I compared three shared-memory
layouts to study bank conflicts, and used the scan to build stream compaction
and radix sort."

## Demo order

1. `.\build\pscan.exe demo`: explain the up-sweep and down-sweep lines.
2. `.\build\pscan.exe test`: every result is checked against the CPU.
3. `.\build\pscan.exe bench`: show the conflict table and the timings. Plug in
   the charger first. This overwrites `results/` with single-run values.

## Basics

**What is a prefix sum?**
Each output is the sum of the inputs before it. Exclusive: `[3,1,7,0]` becomes
`[0,3,4,11]`. Inclusive: `[3,4,11,11]`.

**Why is it hard to parallelise?**
In the simple loop each result depends on the previous one.

**Where is it used?**
Stream compaction, radix sort, building sparse matrix row offsets, histograms,
allocating output space to threads.

## Algorithm

**How does Blelloch work?**
Up-sweep adds pairs up a binary tree until the root holds the total. Set the
root to 0. Down-sweep: at each node, the left child gets the parent's value and
the right child gets parent plus the old left value.

**Work and step complexity?**
Blelloch: O(n) work, 2 log2 n steps. Hillis-Steele: O(n log n) work, log2 n
steps. Sequential: O(n) work, n steps.

**What does "work-efficient" mean?**
The total operations grow at the same rate as the best sequential algorithm.

**Why is exclusive scan the natural output of Blelloch?**
The root is set to 0 before the down-sweep, so every leaf gets the sum of the
elements before it. Inclusive = exclusive + own element.

## CUDA

**Thread, block, warp, SM?**
Threads are grouped into blocks. A block runs on one streaming multiprocessor
(SM). The hardware executes threads in groups of 32 called warps.

**Why shared memory?**
It is on-chip and much faster than global memory, and it lets the threads of a
block work on the same data.

**Why `__syncthreads()` after every tree level?**
The next level reads values written by other threads in this level. Without the
barrier there is a race condition.

**What is coalescing?**
Neighbouring threads access neighbouring global addresses, so one memory
transaction serves many threads. The load and store loops are coalesced.

## Bank conflicts (the most likely question)

**What is a bank conflict?**
Shared memory has 32 banks of 4-byte words. If threads in one warp ask for
different words in the same bank, the accesses happen one after another.

**Why does Blelloch cause them?**
At deeper levels a warp accesses indices 2, 4, 8, ... apart, so it reaches only
a few banks.

**What is the padded layout?**
`p(i) = i + i/32`. One empty word after every 32 elements shifts each row by
one bank. It removes all conflicts up to 1024 elements per block, but at 2048 a
two-way conflict remains, and it wastes memory.

**What is your skewed layout?**
Keep the element in its 32-word row and pick the column with
`(i ^ (i>>5) ^ (i>>10)) & 31`. No two elements collide, no extra memory, and a
warp striding by any power of two hits 32 different banks.

**Why is that true?**
XOR is linear. The lane number sits in five consecutive address bits, and those
five bits map to five different bank bits, so 32 lanes give 32 banks.

**Did you invent it?**
No. XOR-based bank mapping is a known idea in interleaved memory design (Rau,
1991). My work applies it to the scan tree and measures it.

**Did it make the program much faster?**
No. In the stress test, where shared memory dominates, it is usually somewhat
faster than the unpadded layout and about equal to padding. In the full scan the three
layouts are within measurement noise, because global memory dominates.

**How did you measure conflicts?**
By computing, from the same index function the kernel uses, how many addresses
each warp sends to each bank. I did not use a hardware profiler counter.

## Multi-block handling

**What if n is larger than one block?**
Three steps: scan each block and save its total; scan the totals (recursively);
add each block's offset to its elements.

**How many levels for 3,000,000 elements with 256 per block?**
3,000,000 gives 11,719 totals, then 46, then 1. That is three levels.

**What if n is not a power of two?**
The last block is filled with zeros in shared memory, and only real elements are
written back.

**Is in-place scan safe?**
Yes. A block copies its input to shared memory before writing anything, and for
inclusive scan each thread reads an element before it overwrites it.

## Applications

**Stream compaction?**
Make 0/1 flags, exclusive-scan them, and write each flagged element to
`out[scan[i]]`. The last scan value plus the last flag is the output size.

**Radix sort?**
For each bit from lowest to highest, move keys with bit 0 to the front and keys
with bit 1 after them, keeping their order. 32 passes for 32-bit keys.

**Why must each pass be stable?**
Later passes must not undo the order set by earlier, lower bits.

## Results and comparison

**Why is the CPU faster for small inputs?**
Launching a kernel has a fixed overhead of tens of microseconds.

**Why is Thrust faster than yours at large sizes?**
It uses a single-pass scan with decoupled look-back, so it reads and writes each
element once. Mine writes the output, then reads and writes it again to add the
offsets. Its radix sort also handles several bits per pass.

**How would you improve it?**
Reduce-then-scan or a single-pass scan, a 4-bit radix sort, and templates for
other types and operators.

**Do your times include copying data to the GPU?**
No. They measure the operation with data already on the device.
