// gui.cpp - OpenCV highgui front end: sliders choose operations and settings,
// the preview shows before/after plus serial vs OpenMP times for this image.
// All filtering still goes through processSerial()/processParallel().
#include "gui.hpp"

#include <omp.h>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdio>
#include <filesystem>
#include <iostream>

namespace fs = std::filesystem;

namespace {

const char* CTRL = "Controls";
const char* VIEW = "Before | After";

// Slider name, initial value, maximum.
struct Slider { const char* name; int value; int max; };

Slider sliders[] = {
    {"Brightness/contrast on", 1, 1},
    {"Brightness (+100)", 120, 200},     // slider 0..200 -> beta -100..100
    {"Contrast x100", 120, 300},         // slider 0..300 -> alpha 0.00..3.00
    {"Grayscale on", 0, 1},
    {"Threshold on", 0, 1},
    {"Threshold value", 128, 255},
    {"Gaussian blur 5x5 on", 1, 1},
    {"Sharpen 3x3 on", 1, 1},
    {"OpenMP threads", 4, 8},
};
const int N_SLIDERS = sizeof(sliders) / sizeof(sliders[0]);

int pos(int i) { return cv::getTrackbarPos(sliders[i].name, CTRL); }

// Reads the sliders into an ops string ("bc,blur,..."), Params and thread count.
// Stages always run in the fixed order bc -> gray -> thresh -> blur -> sharpen.
std::string readSettings(Params& p, int& threads) {
    std::string ops;
    auto add = [&](const char* s) { ops += (ops.empty() ? "" : ",") + std::string(s); };
    if (pos(0)) add("bc");
    if (pos(3)) add("gray");
    if (pos(4)) add("thresh");
    if (pos(6)) add("blur");
    if (pos(7)) add("sharpen");
    p.brightness = pos(1) - 100;
    p.contrast = pos(2) / 100.0;
    p.threshold = pos(5);
    threads = std::max(1, pos(8));
    return ops;
}

void label(cv::Mat& img, const std::string& text, int line) {
    cv::Point at(10, 28 + 26 * line);
    cv::putText(img, text, at, cv::FONT_HERSHEY_SIMPLEX, 0.7, {0, 0, 0}, 4);
    cv::putText(img, text, at, cv::FONT_HERSHEY_SIMPLEX, 0.7, {0, 255, 255}, 2);
}

}  // namespace

bool runGui(const std::vector<std::string>& files, std::string& opsOut, Params& pOut, int& threadsOut,
            const std::string& outDir) {
    cv::namedWindow(CTRL, cv::WINDOW_NORMAL);
    cv::resizeWindow(CTRL, 500, 420);
    cv::namedWindow(VIEW, cv::WINDOW_AUTOSIZE);
    for (auto& s : sliders) {
        cv::createTrackbar(s.name, CTRL, nullptr, s.max);
        cv::setTrackbarPos(s.name, CTRL, s.value);
    }
    // Start the sliders from the command-line settings.
    cv::setTrackbarPos(sliders[1].name, CTRL, (int)pOut.brightness + 100);
    cv::setTrackbarPos(sliders[2].name, CTRL, (int)(pOut.contrast * 100 + 0.5));
    cv::setTrackbarPos(sliders[5].name, CTRL, pOut.threshold);
    cv::setTrackbarPos(sliders[8].name, CTRL, threadsOut);
    const int toggle[] = {0, 3, 4, 6, 7};  // slider index for bc, gray, thresh, blur, sharpen
    for (int t : toggle) cv::setTrackbarPos(sliders[t].name, CTRL, 0);
    for (Op op : parseOps(opsOut)) cv::setTrackbarPos(sliders[toggle[(int)op]].name, CTRL, 1);

    size_t index = 0;
    cv::Mat img, result;
    std::string shown;      // settings + image currently displayed
    bool runBatch = false;
    std::string lastOps = opsOut;  // last settings read, kept in case a window is closed

    std::cout << "GUI keys: n/p = next/previous image, s = save, b = run batch with these settings, q = quit\n";
    while (true) {
        if (img.empty()) {
            img = cv::imread(files[index], cv::IMREAD_COLOR);
            if (img.empty()) {
                std::cerr << "  [skip] cannot read " << fs::path(files[index]).filename().string() << "\n";
                img = cv::Mat(400, 600, CV_8UC3, cv::Scalar(40, 40, 40));
                label(img, "Cannot read this file - press n", 0);
            }
            shown.clear();
        }

        // Closing either window with its X button ends the GUI.
        if (cv::getWindowProperty(CTRL, cv::WND_PROP_VISIBLE) < 1 ||
            cv::getWindowProperty(VIEW, cv::WND_PROP_VISIBLE) < 1) break;
        Params p;
        int threads;
        std::string ops = readSettings(p, threads);
        lastOps = ops, pOut = p, threadsOut = threads;
        char key[160];
        std::snprintf(key, sizeof key, "%zu|%s|%.2f|%.0f|%d|%d", index, ops.c_str(), p.contrast, p.brightness,
                      p.threshold, threads);

        if (shown != key) {  // settings or image changed: recompute
            shown = key;
            cv::Mat before = img, after = img.clone();
            std::string line1 = fs::path(files[index]).filename().string() + "  (" + std::to_string(index + 1) +
                                "/" + std::to_string(files.size()) + ")";
            std::string line2 = "no operation selected", line3;
            if (!ops.empty()) {
                std::vector<Op> list = parseOps(ops);
                double t0 = omp_get_wtime();
                cv::Mat serial = processSerial(img, list, p);
                double t1 = omp_get_wtime();
                after = processParallel(img, list, p, threads);
                double t2 = omp_get_wtime();
                cv::Mat diff;
                cv::absdiff(serial, after, diff);
                bool match = cv::countNonZero(diff.reshape(1)) == 0;
                char buf[200];
                std::snprintf(buf, sizeof buf, "serial %.3fs | OpenMP %dT %.3fs | speedup %.2fx", t1 - t0, threads,
                              t2 - t1, (t1 - t0) / (t2 - t1));
                line2 = buf;
                line3 = "ops: " + ops + (match ? "   outputs match" : "   OUTPUTS DIFFER");
            }
            result = after;
            cv::Mat pair;
            cv::hconcat(before, after, pair);
            double scale = std::min(1.0, 1400.0 / pair.cols);
            cv::resize(pair, pair, cv::Size(), scale, scale, cv::INTER_AREA);
            label(pair, line1, 0);
            label(pair, line2, 1);
            if (!line3.empty()) label(pair, line3, 2);
            cv::imshow(VIEW, pair);
        }

        int k = cv::waitKey(50);
        if (k == 'q' || k == 27) break;
        if (k == 'b') { runBatch = true; break; }
        if (k == 'n' || k == 'p') {
            index = (index + (k == 'n' ? 1 : files.size() - 1)) % files.size();
            img.release();
        }
        if (k == 's' && !result.empty()) {
            fs::create_directories(outDir);
            fs::path out = fs::path(outDir) / fs::path(files[index]).filename();
            cv::imwrite(out.string(), result);
            std::cout << "  saved " << out.string() << "\n";
        }
    }

    opsOut = lastOps;
    cv::destroyAllWindows();
    std::printf("Settings: --ops %s --brightness %.0f --contrast %.2f --threshold %d --threads %d\n",
                opsOut.c_str(), pOut.brightness, pOut.contrast, pOut.threshold, threadsOut);
    return runBatch && !opsOut.empty();
}
