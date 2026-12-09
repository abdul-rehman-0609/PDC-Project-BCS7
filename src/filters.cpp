// filters.cpp - row kernels plus the serial and OpenMP pipelines.
//
// Images are 8-bit, 3-channel BGR (OpenCV's default). Grayscale and threshold
// write the same value to all three channels so every stage keeps one format.
// Borders use "replicate" (clamp the coordinate to the nearest edge pixel).
#include "filters.hpp"

#include <omp.h>
#include <opencv2/core.hpp>

#include <cmath>
#include <sstream>
#include <stdexcept>

namespace {

typedef unsigned char uchar;

const char* OP_NAMES[] = {"bc", "gray", "thresh", "blur", "sharpen"};  // same order as enum Op

inline uchar clamp255(int v) { return (uchar)(v < 0 ? 0 : (v > 255 ? 255 : v)); }
inline int clampIdx(int i, int n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); }

// Integer luminance, weights 0.299 R + 0.587 G + 0.114 B scaled by 256.
// Integer math keeps serial and parallel results bit-identical.
inline int luma(const uchar* px) { return (29 * px[0] + 150 * px[1] + 77 * px[2] + 128) >> 8; }

// ---- point operations: each output pixel depends on one input pixel ----

void rowBrightnessContrast(const cv::Mat& in, cv::Mat& out, int y, const Params& p) {
    const uchar* s = in.ptr<uchar>(y);
    uchar* d = out.ptr<uchar>(y);
    for (int i = 0; i < in.cols * 3; ++i)
        d[i] = clamp255((int)std::lround(p.contrast * s[i] + p.brightness));
}

// Grayscale, or black/white when threshold >= 0.
void rowGray(const cv::Mat& in, cv::Mat& out, int y, int threshold) {
    const uchar* s = in.ptr<uchar>(y);
    uchar* d = out.ptr<uchar>(y);
    for (int x = 0; x < in.cols; ++x) {
        int g = luma(s + 3 * x);
        if (threshold >= 0) g = g >= threshold ? 255 : 0;
        d[3 * x] = d[3 * x + 1] = d[3 * x + 2] = (uchar)g;
    }
}

// ---- convolution: each output pixel reads a k x k neighbourhood ----

const int GAUSS5[25] = {1, 4,  6,  4,  1,   // outer product of [1 4 6 4 1], sum 256
                        4, 16, 24, 16, 4,
                        6, 24, 36, 24, 6,
                        4, 16, 24, 16, 4,
                        1, 4,  6,  4,  1};
const int SHARP3[9] = {0, -1, 0, -1, 5, -1, 0, -1, 0};  // sum 1

// Computes output row y with a K x K integer kernel; the result is sum >> shift
// (shift 8 divides by 256 for the Gaussian, shift 0 leaves the sharpen sum as is).
// Reads rows y-K/2 .. y+K/2 of the input, so it needs neighbouring rows that
// may belong to another thread: this is why stages are separated by a barrier.
void rowConvolve(const cv::Mat& in, cv::Mat& out, int y, const int* kernel, int K, int shift) {
    const int r = K / 2;
    uchar* d = out.ptr<uchar>(y);
    for (int x = 0; x < in.cols; ++x) {
        int sum[3] = {0, 0, 0};
        for (int ky = 0; ky < K; ++ky) {
            const uchar* row = in.ptr<uchar>(clampIdx(y + ky - r, in.rows));
            for (int kx = 0; kx < K; ++kx) {
                const uchar* px = row + 3 * clampIdx(x + kx - r, in.cols);
                const int w = kernel[ky * K + kx];
                if (w == 0) continue;
                sum[0] += w * px[0];
                sum[1] += w * px[1];
                sum[2] += w * px[2];
            }
        }
        for (int c = 0; c < 3; ++c) d[3 * x + c] = clamp255((sum[c] + ((1 << shift) >> 1)) >> shift);
    }
}

// One row of one stage. Both pipelines call this, so their arithmetic is identical.
inline void applyRow(Op op, const cv::Mat& in, cv::Mat& out, int y, const Params& p) {
    switch (op) {
        case Op::BrightnessContrast: rowBrightnessContrast(in, out, y, p); break;
        case Op::Grayscale:          rowGray(in, out, y, -1); break;
        case Op::Threshold:          rowGray(in, out, y, p.threshold); break;
        case Op::GaussianBlur5:      rowConvolve(in, out, y, GAUSS5, 5, 8); break;
        case Op::Sharpen3:           rowConvolve(in, out, y, SHARP3, 3, 0); break;
    }
}

}  // namespace

std::vector<Op> parseOps(const std::string& list) {
    std::vector<Op> ops;
    std::stringstream ss(list);
    std::string t;
    while (std::getline(ss, t, ',')) {
        int i = 0;
        while (i < 5 && t != OP_NAMES[i]) ++i;
        if (i == 5) throw std::runtime_error("unknown operation: " + t);
        ops.push_back((Op)i);
    }
    if (ops.empty()) throw std::runtime_error("no operations selected");
    return ops;
}

std::string opName(Op op) { return OP_NAMES[(int)op]; }

// Counts PIXELS where any channel differs (not individual channel values).
long countMismatches(const cv::Mat& a, const cv::Mat& b) {
    if (a.size() != b.size() || a.type() != b.type()) return (long)a.total();
    cv::Mat diff;
    cv::absdiff(a, b, diff);
    std::vector<cv::Mat> ch;
    cv::split(diff, ch);
    cv::Mat any = ch[0].clone();
    for (size_t c = 1; c < ch.size(); ++c) cv::bitwise_or(any, ch[c], any);
    return (long)cv::countNonZero(any);
}

// Two buffers ("ping-pong"): stage s reads buf[s%2] and writes buf[(s+1)%2].
// Reading and writing different buffers is what makes the convolution safe
// to parallelise: no thread ever reads a pixel another thread is writing.

cv::Mat processSerial(const cv::Mat& src, const std::vector<Op>& ops, const Params& p) {
    CV_Assert(src.type() == CV_8UC3);  // row kernels assume 8-bit, 3-channel BGR
    cv::Mat buf[2] = {src.clone(), cv::Mat(src.size(), src.type())};
    for (size_t s = 0; s < ops.size(); ++s)
        for (int y = 0; y < src.rows; ++y) applyRow(ops[s], buf[s % 2], buf[(s + 1) % 2], y, p);
    return buf[ops.size() % 2];
}

cv::Mat processParallel(const cv::Mat& src, const std::vector<Op>& ops, const Params& p,
                        int threads, std::vector<ThreadStats>* stats) {
    CV_Assert(src.type() == CV_8UC3);  // row kernels assume 8-bit, 3-channel BGR
    cv::Mat buf[2] = {src.clone(), cv::Mat(src.size(), src.type())};
    std::vector<ThreadStats> all(threads);

    // One team of threads for the whole image (fork once, not once per stage).
    #pragma omp parallel num_threads(threads)
    {
        ThreadStats mine;  // private to this thread (no false sharing in the hot loop)

        for (size_t s = 0; s < ops.size(); ++s) {
            const cv::Mat& in = buf[s % 2];  // shared, read-only during this stage
            cv::Mat& out = buf[(s + 1) % 2]; // shared, but each row has one writer

            double t0 = omp_get_wtime();
            // Domain decomposition: rows split into contiguous equal blocks.
            #pragma omp for schedule(static) nowait
            for (int y = 0; y < src.rows; ++y) {
                applyRow(ops[s], in, out, y, p);
                mine.rows++;
            }
            double t1 = omp_get_wtime();

            // Barrier between stages: the next stage reads neighbouring rows
            // that other threads wrote, so everyone must finish this stage first.
            #pragma omp barrier
            mine.busy += t1 - t0;
            mine.barrierWait += omp_get_wtime() - t1;
        }
        all[omp_get_thread_num()] = mine;  // each thread writes only its own slot
    }

    if (stats) *stats = all;
    return buf[ops.size() % 2];
}
