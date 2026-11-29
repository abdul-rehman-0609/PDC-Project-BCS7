// main.cpp - batch tool: demo mode (serial vs OpenMP side by side) and
// benchmark mode (repeated timed runs written to a CSV for the report).
//
// Demo:  pdc_filters --input data/input --output data/output --ops bc,blur,sharpen --threads 4 --preview 3
// Bench: pdc_filters --bench --input data/input --output data/output --limit 100 --configs serial,1,2,4 --runs 3 --csv results/strong.csv
#include "filters.hpp"
#include "gui.hpp"

#include <omp.h>
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct Options {
    std::string input = "data/input", output = "data/output";
    std::string ops = "bc,blur,sharpen";
    Params p;
    int threads = 4;
    int limit = 0;        // 0 = all images in the folder
    int preview = 3;      // before/after previews for the first N images
    bool show = false;    // also open preview windows
    bool save = true;
    bool gui = false;     // interactive window with sliders
    // benchmark mode
    bool bench = false;
    std::string configs = "serial,1,2,4";
    int runs = 3, warmup = 5;
    std::string csv = "results/results.csv", label = "strong";
};

static void usage() {
    std::cout <<
        "Usage: pdc_filters [options]\n"
        "  --input DIR         folder of images (default data/input)\n"
        "  --output DIR        where processed images go (default data/output)\n"
        "  --ops LIST          comma list of: bc,gray,thresh,blur,sharpen (applied in order)\n"
        "  --contrast A        contrast factor alpha (default 1.2)\n"
        "  --brightness B      brightness offset beta (default 20)\n"
        "  --threshold T       black/white cut-off 0..255 (default 128)\n"
        "  --threads N         OpenMP threads in demo mode (default 4)\n"
        "  --limit N           only the first N images (sorted by name)\n"
        "  --preview N         save before/after previews of the first N images\n"
        "  --show              also display previews in a window\n"
        "  --no-save           do not write processed images\n"
        "  --gui               open a window with sliders to choose operations and settings\n"
        " Benchmark mode:\n"
        "  --bench             run timed benchmark instead of the demo\n"
        "  --configs LIST      e.g. serial,1,2,4  (numbers = OpenMP thread counts)\n"
        "  --runs N            measured runs per config (default 3)\n"
        "  --warmup N          images in the untimed warm-up (default 5)\n"
        "  --csv FILE          append results here (default results/results.csv)\n"
        "  --label NAME        tag rows, e.g. strong or weak\n";
}

static Options parseArgs(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "missing value for " << a << "\n"; std::exit(1); }
            return argv[++i];
        };
        try {
        if (a == "--input") o.input = next();
        else if (a == "--output") o.output = next();
        else if (a == "--ops") o.ops = next();
        else if (a == "--contrast") o.p.contrast = std::stod(next());
        else if (a == "--brightness") o.p.brightness = std::stod(next());
        else if (a == "--threshold") o.p.threshold = std::stoi(next());
        else if (a == "--threads") o.threads = std::stoi(next());
        else if (a == "--limit") o.limit = std::stoi(next());
        else if (a == "--preview") o.preview = std::stoi(next());
        else if (a == "--show") o.show = true;
        else if (a == "--no-save") o.save = false;
        else if (a == "--gui") o.gui = true;
        else if (a == "--bench") o.bench = true;
        else if (a == "--configs") o.configs = next();
        else if (a == "--runs") o.runs = std::stoi(next());
        else if (a == "--warmup") o.warmup = std::stoi(next());
        else if (a == "--csv") o.csv = next();
        else if (a == "--label") o.label = next();
        else if (a == "-h" || a == "--help") { usage(); std::exit(0); }
        else { std::cerr << "unknown option " << a << "\n"; usage(); std::exit(1); }
        } catch (const std::logic_error&) {  // std::stoi/stod: not a number or out of range
            std::cerr << "invalid value for " << a << ": " << argv[i] << "\n";
            std::exit(1);
        }
    }
    if (o.threads < 1) { std::cerr << "--threads must be at least 1\n"; std::exit(1); }
    if (o.runs < 1) { std::cerr << "--runs must be at least 1\n"; std::exit(1); }
    if (o.warmup < 0) o.warmup = 0;
    return o;
}

static std::vector<fs::path> listImages(const std::string& dir, int limit) {
    static const std::vector<std::string> exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".ppm"};
    std::vector<fs::path> files;
    for (auto& e : fs::directory_iterator(dir)) {
        if (!e.is_regular_file()) continue;
        std::string ext = e.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (std::find(exts.begin(), exts.end(), ext) != exts.end()) files.push_back(e.path());
    }
    std::sort(files.begin(), files.end());
    if (limit > 0 && (int)files.size() > limit) files.resize(limit);
    return files;
}

// Loads one image; prints an error and returns empty for unreadable files.
static cv::Mat load(const fs::path& f) {
    cv::Mat img = cv::imread(f.string(), cv::IMREAD_COLOR);
    if (img.empty()) std::cerr << "  [skip] cannot read " << f.filename().string() << "\n";
    return img;
}

// FNV-1a hash of the pixels, used in benchmark mode to compare parallel
// outputs with the serial reference without keeping every image in RAM.
static uint64_t hashImage(const cv::Mat& m) {
    uint64_t h = 1469598103934665603ULL;
    for (int y = 0; y < m.rows; ++y) {
        const unsigned char* r = m.ptr<unsigned char>(y);
        for (size_t i = 0; i < (size_t)m.cols * m.elemSize(); ++i) { h ^= r[i]; h *= 1099511628211ULL; }
    }
    return h;
}

static void savePreview(const cv::Mat& before, const cv::Mat& after, const fs::path& out, bool show) {
    cv::Mat pair;
    cv::hconcat(before, after, pair);
    double scale = std::min(1.0, 1600.0 / pair.cols);
    cv::resize(pair, pair, cv::Size(), scale, scale, cv::INTER_AREA);
    cv::putText(pair, "before", {10, 30}, cv::FONT_HERSHEY_SIMPLEX, 1, {0, 255, 255}, 2);
    cv::putText(pair, "after", {pair.cols / 2 + 10, 30}, cv::FONT_HERSHEY_SIMPLEX, 1, {0, 255, 255}, 2);
    cv::imwrite(out.string(), pair);
    if (show) {
        cv::imshow("before | after (press a key)", pair);
        cv::waitKey(0);
    }
}

// ---------------------------------------------------------------- demo mode
static int runDemo(const Options& o, const std::vector<Op>& ops) {
    auto files = listImages(o.input, o.limit);
    if (files.empty()) { std::cerr << "no images found in " << o.input << "\n"; return 1; }
    fs::create_directories(fs::path(o.output) / "previews");

    std::cout << "Images: " << files.size() << " | ops:";
    for (Op op : ops) std::cout << " " << opName(op);
    std::cout << " | OpenMP threads: " << o.threads << " (cores reported: " << omp_get_num_procs() << ")\n\n";

    double tSerial = 0, tParallel = 0, batchStart = omp_get_wtime();
    long long pixels = 0; long badPixels = 0;  // 64-bit: 800 DIV2K images exceed 2^31 pixels
    int done = 0, skipped = 0;
    std::vector<ThreadStats> sumStats(o.threads);

    for (size_t i = 0; i < files.size(); ++i) {
        std::printf("[%zu/%zu] %s\n", i + 1, files.size(), files[i].filename().string().c_str());
        cv::Mat img = load(files[i]);
        if (img.empty()) { ++skipped; continue; }

        double t0 = omp_get_wtime();
        cv::Mat serialOut = processSerial(img, ops, o.p);
        double t1 = omp_get_wtime();
        std::vector<ThreadStats> st;
        cv::Mat parallelOut = processParallel(img, ops, o.p, o.threads, &st);
        double t2 = omp_get_wtime();

        long bad = countMismatches(serialOut, parallelOut);  // outside timed regions
        std::printf("    %dx%d  serial %.3fs  parallel %.3fs  speedup %.2fx  %s\n", img.cols, img.rows,
                    t1 - t0, t2 - t1, (t1 - t0) / (t2 - t1), bad ? "MISMATCH" : "outputs match");

        tSerial += t1 - t0;
        tParallel += t2 - t1;
        pixels += (long long)img.total();
        badPixels += bad;
        for (int t = 0; t < o.threads; ++t) {
            sumStats[t].busy += st[t].busy;
            sumStats[t].barrierWait += st[t].barrierWait;
            sumStats[t].rows += st[t].rows;
        }
        ++done;

        if (o.save) cv::imwrite((fs::path(o.output) / files[i].filename()).string(), parallelOut);
        if ((int)i < o.preview)
            savePreview(img, parallelOut,
                        fs::path(o.output) / "previews" / (files[i].stem().string() + "_preview.jpg"), o.show);
    }
    double batch = omp_get_wtime() - batchStart;

    std::printf("\n=== Summary ===\n");
    std::printf("Processed %d image(s), skipped %d, %.1f megapixels\n", done, skipped, pixels / 1e6);
    std::printf("Serial processing time:   %.3f s\n", tSerial);
    std::printf("Parallel processing time: %.3f s  (%d threads)\n", tParallel, o.threads);
    if (tParallel > 0)
        std::printf("Speedup %.2fx, efficiency %.0f%%\n", tSerial / tParallel, 100 * tSerial / tParallel / o.threads);
    std::printf("Pixel mismatches (serial vs parallel): %ld\n", badPixels);
    std::printf("Total batch time incl. file I/O and previews: %.3f s\n", batch);
    std::printf("\nPer-thread work (load balance, schedule(static)):\n");
    for (int t = 0; t < o.threads; ++t)
        std::printf("  thread %d: rows %ld, busy %.3f s, barrier wait %.3f s\n", t, sumStats[t].rows,
                    sumStats[t].busy, sumStats[t].barrierWait);
    return badPixels ? 2 : 0;
}

// ----------------------------------------------------------- benchmark mode
struct RunResult { double proc = 0, total = 0, maxBusy = 0, minBusy = 0, barrier = 0; long long pixels = 0; long bad = 0; int images = 0; };

// One timed pass over the batch: load -> process -> save, image by image,
// so only one image is in memory at a time (bounded RAM).
static RunResult runBatch(const std::vector<fs::path>& files, const std::vector<Op>& ops, const Options& o,
                          int threads, std::map<std::string, uint64_t>& reference, bool isReference) {
    RunResult r;
    std::vector<double> busy(std::max(threads, 1), 0.0);
    double start = omp_get_wtime();
    for (auto& f : files) {
        cv::Mat img = load(f);
        if (img.empty()) continue;
        std::vector<ThreadStats> st;
        double t0 = omp_get_wtime();
        cv::Mat out = threads == 0 ? processSerial(img, ops, o.p) : processParallel(img, ops, o.p, threads, &st);
        r.proc += omp_get_wtime() - t0;
        for (size_t t = 0; t < st.size(); ++t) { busy[t] += st[t].busy; r.barrier += st[t].barrierWait; }

        double c0 = omp_get_wtime();  // correctness check, excluded from both timings
        uint64_t h = hashImage(out);
        std::string key = f.filename().string();
        if (isReference) reference[key] = h;
        else if (reference.count(key) && reference[key] != h) r.bad++;
        start += omp_get_wtime() - c0;

        if (o.save) cv::imwrite((fs::path(o.output) / f.filename()).string(), out);
        r.pixels += (long long)img.total();
        r.images++;
    }
    r.total = omp_get_wtime() - start;
    r.maxBusy = *std::max_element(busy.begin(), busy.end());
    r.minBusy = *std::min_element(busy.begin(), busy.end());
    if (threads > 0) r.barrier /= threads;
    return r;
}

static int runBench(const Options& o, const std::vector<Op>& ops) {
    auto files = listImages(o.input, o.limit);
    if (files.empty()) { std::cerr << "no images found in " << o.input << "\n"; return 1; }
    fs::create_directories(o.output);
    if (fs::path(o.csv).has_parent_path()) fs::create_directories(fs::path(o.csv).parent_path());

    bool newFile = !fs::exists(o.csv);
    std::ofstream csv(o.csv, std::ios::app);
    if (newFile)
        csv << "label,images,megapixels,ops,config,threads,run,proc_time,total_time,"
               "max_thread_busy,min_thread_busy,avg_barrier_wait,mismatched_images\n";

    std::string opsTag;
    for (Op op : ops) opsTag += (opsTag.empty() ? "" : "+") + opName(op);

    // Serial reference hashes for the correctness check (computed untimed).
    std::map<std::string, uint64_t> reference;
    {
        Options q = o; q.save = false;
        std::cout << "Computing serial reference outputs (untimed)...\n";
        runBatch(files, ops, q, 0, reference, true);
    }

    std::stringstream ss(o.configs);
    std::string cfg;
    while (std::getline(ss, cfg, ',')) {
        int threads = 0;
        if (cfg != "serial") {
            size_t used = 0;
            try { threads = std::stoi(cfg, &used); } catch (const std::logic_error&) { used = 0; }
            if (used != cfg.size() || threads < 1) {
                std::cerr << "invalid --configs entry '" << cfg << "' (use serial or a thread count >= 1)\n";
                return 1;
            }
        }
        std::vector<fs::path> warm(files.begin(), files.begin() + std::min<size_t>(o.warmup, files.size()));
        Options q = o; q.save = false;
        runBatch(warm, ops, q, threads, reference, false);  // untimed warm-up

        for (int run = 1; run <= o.runs; ++run) {
            RunResult r = runBatch(files, ops, o, threads, reference, false);
            std::printf("[%s] %s run %d: %d images, %.1f MP, proc %.3fs, total %.3fs, mismatched %ld\n",
                        o.label.c_str(), cfg.c_str(), run, r.images, r.pixels / 1e6, r.proc, r.total, r.bad);
            csv << o.label << "," << r.images << "," << r.pixels / 1e6 << "," << opsTag << "," << cfg << ","
                << std::max(threads, 1) << "," << run << "," << r.proc << "," << r.total << "," << r.maxBusy << ","
                << r.minBusy << "," << r.barrier << "," << r.bad << "\n";
            csv.flush();
        }
    }
    std::cout << "Results appended to " << o.csv << "\n";
    return 0;
}

int main(int argc, char** argv) {
    Options o = parseArgs(argc, argv);
    cv::setNumThreads(0);  // disable OpenCV's own threading so only our OpenMP code runs in parallel
    std::vector<Op> ops;
    try { ops = parseOps(o.ops); } catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
    if (!fs::is_directory(o.input)) { std::cerr << "input folder not found: " << o.input << "\n"; return 1; }
    if (o.bench) return runBench(o, ops);
    if (o.gui) {
        std::vector<std::string> files;
        for (auto& f : listImages(o.input, o.limit)) files.push_back(f.string());
        if (files.empty()) { std::cerr << "no images found in " << o.input << "\n"; return 1; }
        // GUI returns the chosen settings; 'b' in the window runs the batch with them.
        if (!runGui(files, o.ops, o.p, o.threads, o.output)) return 0;
        ops = parseOps(o.ops);
    }
    return runDemo(o, ops);
}
