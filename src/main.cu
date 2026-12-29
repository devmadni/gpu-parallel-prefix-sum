// Command-line driver: demo, correctness tests and benchmarks.
// Author: Madni Sagheer (SP24-BSCS-0056)
#include "scan.hpp"

#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <numeric>
#include <random>
#include <string>

using pscan::Layout;
using u32 = std::uint32_t;

namespace {

const Layout kLayouts[] = {Layout::Linear, Layout::Padded, Layout::Skewed};
const int kBlockSizes[] = {128, 256, 512, 1024, 2048};

// ---------------------------------------------------------------- helpers ---
struct BelowHalf {  // predicate for thrust::copy_if
    __host__ __device__ bool operator()(u32 x) const { return x < 0x80000000u; }
};

struct DeviceArray {
    u32* p = nullptr;
    explicit DeviceArray(std::size_t n)
    {
        CUDA_CHECK(cudaMalloc(&p, std::max<std::size_t>(n, 1) * sizeof(u32)));
    }
    ~DeviceArray() { cudaFree(p); }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    void upload(const std::vector<u32>& h)
    {
        if (!h.empty()) CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(u32), cudaMemcpyHostToDevice));
    }
    std::vector<u32> download(std::size_t n) const
    {
        std::vector<u32> h(n);
        if (n) CUDA_CHECK(cudaMemcpy(h.data(), p, n * sizeof(u32), cudaMemcpyDeviceToHost));
        return h;
    }
};

std::vector<u32> randomData(std::size_t n, u32 maxValue, unsigned seed = 42)
{
    std::mt19937 rng(seed);
    std::uniform_int_distribution<u32> dist(0, maxValue);
    std::vector<u32> v(n);
    for (u32& x : v) x = dist(rng);
    return v;
}

void cpuExclusiveInto(const std::vector<u32>& in, std::vector<u32>& out)
{
    u32 sum = 0;
    for (std::size_t i = 0; i < in.size(); ++i) {
        out[i] = sum;
        sum += in[i];
    }
}

std::vector<u32> cpuExclusive(const std::vector<u32>& in)
{
    std::vector<u32> out(in.size());
    cpuExclusiveInto(in, out);
    return out;
}

double median(std::vector<double> t)
{
    std::sort(t.begin(), t.end());
    const std::size_t mid = t.size() / 2;
    return t.size() % 2 ? t[mid] : 0.5 * (t[mid - 1] + t[mid]);
}

// Median GPU time of `work` in milliseconds. `reset` runs before every sample and is not timed.
double gpuTime(const std::function<void()>& work, int runs,
               const std::function<void()>& reset = [] {})
{
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    // Warm up for at least 200 ms so an idle laptop GPU reaches its working clocks.
    const auto begin = std::chrono::steady_clock::now();
    do {
        reset();
        work();
        CUDA_CHECK(cudaDeviceSynchronize());
    } while (std::chrono::steady_clock::now() - begin < std::chrono::milliseconds(200));
    std::vector<double> samples;
    for (int r = 0; r < runs; ++r) {
        reset();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(start));
        work();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        samples.push_back(ms);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return median(samples);
}

double cpuTime(const std::function<void()>& work, int runs,
               const std::function<void()>& reset = [] {})
{
    std::vector<double> samples;
    for (int r = 0; r < runs; ++r) {
        reset();
        const auto a = std::chrono::steady_clock::now();
        work();
        const auto b = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(b - a).count());
    }
    return median(samples);
}

std::string deviceName()
{
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    return std::string(prop.name) + " (SM " + std::to_string(prop.major) + "." +
           std::to_string(prop.minor) + ", " + std::to_string(prop.multiProcessorCount) + " SMs, " +
           std::to_string(prop.totalGlobalMem >> 20) + " MiB)";
}

void print(const char* label, const std::vector<u32>& v)
{
    std::cout << "  " << label;
    for (u32 x : v) std::cout << ' ' << x;
    std::cout << '\n';
}

// ------------------------------------------------------------------- demo ---
void demo()
{
    std::cout << "\n=== DEMO 1: Blelloch exclusive scan, step by step ===\n";
    std::vector<u32> t = {3, 1, 7, 0, 4, 1, 6, 3};
    const std::vector<u32> input = t;
    print("input            :", t);
    const std::size_t n = t.size();
    for (std::size_t s = 1; s < n; s <<= 1) {
        for (std::size_t r = 2 * s - 1; r < n; r += 2 * s) t[r] += t[r - s];
        print(("up-sweep   s=" + std::to_string(s) + "   :").c_str(), t);
    }
    t[n - 1] = 0;
    print("root := 0        :", t);
    for (std::size_t s = n / 2; s >= 1; s >>= 1) {
        for (std::size_t r = 2 * s - 1; r < n; r += 2 * s) {
            const u32 left = t[r - s];
            t[r - s] = t[r];
            t[r] += left;
        }
        print(("down-sweep s=" + std::to_string(s) + "   :").c_str(), t);
    }

    DeviceArray in(n), out(n);
    in.upload(input);
    pscan::ScanPlan plan(n);
    plan.exclusiveScan(in.p, out.p, n);
    print("GPU result       :", out.download(n));

    std::cout << "\n=== DEMO 2: multi-block scan ===\n";
    const std::size_t big = 3000000;
    const std::vector<u32> h = randomData(big, 9);
    DeviceArray bin(big), bout(big);
    bin.upload(h);
    pscan::ScanPlan bigPlan(big);
    bigPlan.exclusiveScan(bin.p, bout.p, big);
    const bool ok = bout.download(big) == cpuExclusive(h);
    std::cout << "  " << big << " elements, block size " << bigPlan.blockSize() << ", "
              << bigPlan.levels() << " levels: " << (ok ? "matches CPU" : "MISMATCH") << '\n';

    std::cout << "\n=== DEMO 3: stream compaction (keep values < 50) ===\n";
    const std::vector<u32> c = {81, 14, 3, 94, 35, 63, 9, 50, 27, 97};
    DeviceArray cin(c.size()), cout_(c.size());
    cin.upload(c);
    pscan::Applications apps(c.size());
    const std::size_t kept = apps.compact(cin.p, cout_.p, c.size(), 50);
    print("input            :", c);
    print("compacted        :", cout_.download(kept));

    std::cout << "\n=== DEMO 4: radix sort using scan ===\n";
    apps.radixSort(cin.p, c.size());
    print("sorted           :", cin.download(c.size()));
}

// ------------------------------------------------------------------ tests ---
bool runTests()
{
    std::cout << "\n=== CORRECTNESS TESTS ===\n";
    const std::size_t sizes[] = {1, 2, 3, 31, 32, 33, 127, 128, 129, 1023, 1024, 1025,
                                 4096, 65537, 1048575, 1048576, 1048577, 5000011};
    const std::size_t maxN = 5000011;
    DeviceArray in(maxN), out(maxN);
    int passed = 0, failed = 0;
    auto check = [&](bool ok, const std::string& what) {
        if (ok) {
            ++passed;
        } else {
            ++failed;
            std::cout << "  FAIL: " << what << '\n';
        }
    };

    for (Layout layout : kLayouts) {
        for (int block : kBlockSizes) {
            pscan::ScanPlan plan(maxN, block, layout);
            for (std::size_t n : sizes) {
                const std::vector<u32> h = randomData(n, 0xFFFFFFFFu, static_cast<unsigned>(n));
                const std::vector<u32> ex = cpuExclusive(h);
                std::vector<u32> inc(n);
                std::partial_sum(h.begin(), h.end(), inc.begin());
                const std::string tag = std::string(pscan::layoutName(layout)) + " B=" +
                                        std::to_string(block) + " n=" + std::to_string(n);
                in.upload(h);
                plan.exclusiveScan(in.p, out.p, n);
                check(out.download(n) == ex, "exclusive " + tag);
                plan.inclusiveScan(in.p, out.p, n);
                check(out.download(n) == inc, "inclusive " + tag);
                plan.exclusiveScan(in.p, in.p, n);
                check(in.download(n) == ex, "in-place " + tag);
            }
        }
    }

    pscan::BaselinePlan base(maxN);
    pscan::Applications apps(maxN);
    for (std::size_t n : sizes) {
        const std::vector<u32> h = randomData(n, 0xFFFFFFFFu, static_cast<unsigned>(n) + 1);
        const std::vector<u32> ex = cpuExclusive(h);
        const std::string tag = " n=" + std::to_string(n);
        in.upload(h);
        base.hillisSteele(in.p, out.p, n);
        check(out.download(n) == ex, "hillis-steele" + tag);
        base.blellochGlobal(in.p, out.p, n);
        check(out.download(n) == ex, "global blelloch" + tag);

        std::vector<u32> kept;
        std::copy_if(h.begin(), h.end(), std::back_inserter(kept), [](u32 x) { return x < 0x40000000u; });
        const std::size_t count = apps.compact(in.p, out.p, n, 0x40000000u);
        check(count == kept.size() && out.download(count) == kept, "compaction" + tag);

        std::vector<u32> sorted = h;
        std::sort(sorted.begin(), sorted.end());
        apps.radixSort(in.p, n);
        check(in.download(n) == sorted, "radix sort" + tag);
    }

    std::cout << "  " << passed << " passed, " << failed << " failed\n";
    return failed == 0;
}

// ------------------------------------------------------------- benchmarks ---
void verify(const DeviceArray& out, const std::vector<u32>& expected, const char* what)
{
    if (out.download(expected.size()) != expected) {
        std::cerr << "verification failed: " << what << '\n';
        std::exit(EXIT_FAILURE);
    }
}

void bankAnalysis()
{
    std::cout << "\n=== BANK CONFLICT DEGREE per tree level, block 1024 (1 = conflict free) ===\n";
    std::ofstream csv("results/bank_conflicts.csv");
    csv << "stride,linear,padded,skewed\n";
    std::printf("  stride  linear  padded  skewed\n");
    for (int stride = 1; stride < 1024; stride <<= 1) {
        const int l = pscan::bankConflictDegree(Layout::Linear, 1024, stride);
        const int p = pscan::bankConflictDegree(Layout::Padded, 1024, stride);
        const int s = pscan::bankConflictDegree(Layout::Skewed, 1024, stride);
        std::printf("  %6d  %6d  %6d  %6d\n", stride, l, p, s);
        csv << stride << ',' << l << ',' << p << ',' << s << '\n';
    }

    std::cout << "\n  worst degree over all levels, per block size\n";
    std::ofstream summary("results/bank_summary.csv");
    summary << "block,linear,padded,skewed\n";
    std::printf("   block  linear  padded  skewed\n");
    for (int block : kBlockSizes) {
        std::printf("  %6d", block);
        summary << block;
        for (Layout layout : kLayouts) {
            int worst = 0;
            for (int stride = 1; stride < block; stride <<= 1) {
                worst = std::max(worst, pscan::bankConflictDegree(layout, block, stride));
            }
            std::printf("  %6d", worst);
            summary << ',' << worst;
        }
        std::printf("\n");
        summary << '\n';
    }
}

void benchScan(int maxLog)
{
    std::cout << "\n=== SCAN BENCHMARK (median ms, data already on device) ===\n";
    std::ofstream csv("results/scan_benchmark.csv");
    csv << "n,cpu,hillis_steele,blelloch_global,linear,padded,skewed,thrust\n";
    std::printf("  %10s %9s %9s %9s %9s %9s %9s %9s\n",
                "n", "cpu", "hillis", "global", "linear", "padded", "skewed", "thrust");

    for (int lg = 10; lg <= maxLog; lg += 2) {
        const std::size_t n = std::size_t{1} << lg;
        const int runs = 21;
        const std::vector<u32> h = randomData(n, 100);
        std::vector<u32> expected(n);
        DeviceArray in(n), out(n);
        in.upload(h);

        std::vector<double> ms;
        ms.push_back(cpuTime([&] { cpuExclusiveInto(h, expected); }, 11));
        {
            pscan::BaselinePlan base(n);
            ms.push_back(gpuTime([&] { base.hillisSteele(in.p, out.p, n); }, runs));
            verify(out, expected, "hillis-steele");
            ms.push_back(gpuTime([&] { base.blellochGlobal(in.p, out.p, n); }, runs));
            verify(out, expected, "global blelloch");
        }
        for (Layout layout : kLayouts) {
            pscan::ScanPlan plan(n, pscan::kDefaultBlock, layout);
            ms.push_back(gpuTime([&] { plan.exclusiveScan(in.p, out.p, n); }, runs));
            verify(out, expected, pscan::layoutName(layout));
        }
        ms.push_back(gpuTime([&] { thrust::exclusive_scan(thrust::device, in.p, in.p + n, out.p); }, runs));
        verify(out, expected, "thrust");

        std::printf("  %10zu", n);
        csv << n;
        for (double v : ms) {
            std::printf(" %9.3f", v);
            csv << ',' << v;
        }
        std::printf("\n");
        csv << '\n';
    }
}

void benchBlockSize(int lg)
{
    const std::size_t n = std::size_t{1} << lg;
    std::cout << "\n=== BLOCK SIZE (full scan, n = 2^" << lg << ", median ms) ===\n";
    std::ofstream csv("results/block_size.csv");
    csv << "block,linear,padded,skewed\n";
    std::printf("  %6s %9s %9s %9s\n", "block", "linear", "padded", "skewed");
    const std::vector<u32> h = randomData(n, 100);
    const std::vector<u32> expected = cpuExclusive(h);
    DeviceArray in(n), out(n);
    in.upload(h);
    for (int block : kBlockSizes) {
        std::printf("  %6d", block);
        csv << block;
        for (Layout layout : kLayouts) {
            pscan::ScanPlan plan(n, block, layout);
            const double ms = gpuTime([&] { plan.exclusiveScan(in.p, out.p, n); }, 21);
            verify(out, expected, "block size");
            std::printf(" %9.3f", ms);
            csv << ',' << ms;
        }
        std::printf("\n");
        csv << '\n';
    }
}

void benchStress()
{
    const std::size_t n = std::size_t{1} << 18;
    const int reps = 100;
    std::cout << "\n=== SHARED MEMORY STRESS (tree repeated " << reps << "x, median ms) ===\n";
    std::ofstream csv("results/bank_stress.csv");
    csv << "block,linear,padded,skewed\n";
    std::printf("  %6s %9s %9s %9s\n", "block", "linear", "padded", "skewed");
    const std::vector<u32> h = randomData(n, 100);
    DeviceArray in(n), out(n);
    in.upload(h);
    for (int block : kBlockSizes) {
        std::printf("  %6d", block);
        csv << block;
        for (Layout layout : kLayouts) {
            pscan::ScanPlan plan(n, block, layout);
            const double ms = gpuTime([&] { plan.stressBlocks(in.p, out.p, n, reps); }, 15);
            std::printf(" %9.3f", ms);
            csv << ',' << ms;
        }
        std::printf("\n");
        csv << '\n';
    }
}

void benchApps(int maxLog)
{
    std::cout << "\n=== APPLICATIONS (median ms) ===\n";
    std::ofstream csv("results/applications.csv");
    csv << "n,compact_cpu,compact_gpu,compact_thrust,sort_cpu,sort_gpu,sort_thrust\n";
    std::printf("  %10s | %9s %9s %9s | %9s %9s %9s\n",
                "n", "cpy cpu", "cpy gpu", "cpy thr", "srt cpu", "srt gpu", "srt thr");

    for (int lg = 16; lg <= maxLog; lg += 2) {
        const std::size_t n = std::size_t{1} << lg;
        const std::vector<u32> h = randomData(n, 0xFFFFFFFFu);
        const u32 threshold = 0x80000000u;
        DeviceArray in(n), out(n), keys(n);
        in.upload(h);
        pscan::Applications apps(n);

        // Stream compaction
        std::vector<u32> cpuOut(n);
        std::size_t cpuKept = 0;
        const double cc = cpuTime([&] {
            cpuKept = std::copy_if(h.begin(), h.end(), cpuOut.begin(),
                                   [=](u32 x) { return x < threshold; }) - cpuOut.begin();
        }, 7);
        cpuOut.resize(cpuKept);
        std::size_t kept = 0;
        const double cg = gpuTime([&] { kept = apps.compact(in.p, out.p, n, threshold); }, 11);
        if (kept != cpuKept) { std::cerr << "compaction count mismatch\n"; std::exit(1); }
        verify(out, cpuOut, "compaction");
        const double ct = gpuTime([&] {
            thrust::copy_if(thrust::device, in.p, in.p + n, out.p,
                            BelowHalf{});
        }, 11);
        verify(out, cpuOut, "thrust copy_if");

        // Sorting
        std::vector<u32> work;
        const double sc = cpuTime([&] { std::sort(work.begin(), work.end()); }, 3, [&] { work = h; });
        const auto reset = [&] {
            CUDA_CHECK(cudaMemcpy(keys.p, in.p, n * sizeof(u32), cudaMemcpyDeviceToDevice));
        };
        const double sg = gpuTime([&] { apps.radixSort(keys.p, n); }, 7, reset);
        verify(keys, work, "radix sort");
        const double st = gpuTime([&] { thrust::sort(thrust::device, keys.p, keys.p + n); }, 7, reset);
        verify(keys, work, "thrust sort");

        std::printf("  %10zu | %9.3f %9.3f %9.3f | %9.3f %9.3f %9.3f\n", n, cc, cg, ct, sc, sg, st);
        csv << n << ',' << cc << ',' << cg << ',' << ct << ',' << sc << ',' << sg << ',' << st << '\n';
    }
}

void bench()
{
    std::filesystem::create_directories("results");
    std::ofstream("results/device.txt") << deviceName() << '\n';
    bankAnalysis();
    benchScan(26);
    benchBlockSize(24);
    benchStress();
    benchApps(24);
    std::cout << "\nCSV files written to results/\n";
}

}  // namespace

int main(int argc, char** argv)
{
    const std::string mode = argc > 1 ? argv[1] : "demo";
    if (mode != "demo" && mode != "test" && mode != "bench" && mode != "all") {
        std::cout << "usage: pscan [demo|test|bench|all]\n";
        return 1;
    }
    try {
        std::cout << "GPU: " << deviceName() << '\n';
        bool ok = true;
        if (mode == "demo" || mode == "all") demo();
        if (mode == "test" || mode == "all") ok = runTests();
        if (mode == "bench" || mode == "all") bench();
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
