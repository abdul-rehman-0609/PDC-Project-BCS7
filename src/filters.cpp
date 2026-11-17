// filters.cpp - row kernels plus the serial and OpenMP pipelines.
//
// Images are 8-bit, 3-channel BGR (OpenCV's default). Grayscale and threshold
// write the same value to all three channels so every stage keeps one format.
// Borders use "replicate" (clamp the coordinate to the nearest edge pixel).
#include "filters.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace {

inline unsigned char clamp255(int v) { return (unsigned char)(v < 0 ? 0 : (v > 255 ? 255 : v)); }
inline int clampIdx(int i, int n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); }

// Integer luminance, weights 0.299 R + 0.587 G + 0.114 B scaled by 256.
// Integer math keeps serial and parallel results bit-identical.
inline int luma(const unsigned char* px) { return (29 * px[0] + 150 * px[1] + 77 * px[2] + 128) >> 8; }

// ---- point operations (each output pixel depends on one input pixel) ----

void rowBrightnessContrast(const cv::Mat& in, cv::Mat& out, int y, const Params& p) {
    const unsigned char* s = in.ptr<unsigned char>(y);
    unsigned char* d = out.ptr<unsigned char>(y);
    const int n = in.cols * 3;
    for (int i = 0; i < n; ++i)
        d[i] = clamp255((int)std::lround(p.contrast * s[i] + p.brightness));
}

void rowGrayscale(const cv::Mat& in, cv::Mat& out, int y, const Params&) {
    const unsigned char* s = in.ptr<unsigned char>(y);
    unsigned char* d = out.ptr<unsigned char>(y);
    for (int x = 0; x < in.cols; ++x) {
        unsigned char g = (unsigned char)luma(s + 3 * x);
        d[3 * x] = d[3 * x + 1] = d[3 * x + 2] = g;
    }
}

void rowThreshold(const cv::Mat& in, cv::Mat& out, int y, const Params& p) {
    const unsigned char* s = in.ptr<unsigned char>(y);
    unsigned char* d = out.ptr<unsigned char>(y);
    for (int x = 0; x < in.cols; ++x) {
        unsigned char v = luma(s + 3 * x) >= p.threshold ? 255 : 0;
        d[3 * x] = d[3 * x + 1] = d[3 * x + 2] = v;
    }
}

// ---- neighbourhood operations (convolution: reads neighbouring rows) ----

// 5x5 Gaussian = outer product of [1 4 6 4 1], sum 256. Direct 25-tap loop,
// as described in the proposal's workload estimate.
const int G5[5][5] = {{1, 4, 6, 4, 1},
                      {4, 16, 24, 16, 4},
                      {6, 24, 36, 24, 6},
                      {4, 16, 24, 16, 4},
                      {1, 4, 6, 4, 1}};

void rowGaussian5(const cv::Mat& in, cv::Mat& out, int y, const Params&) {
    const unsigned char* r[5];
    for (int k = 0; k < 5; ++k) r[k] = in.ptr<unsigned char>(clampIdx(y + k - 2, in.rows));
    unsigned char* d = out.ptr<unsigned char>(y);
    for (int x = 0; x < in.cols; ++x) {
        int sum[3] = {0, 0, 0};
        for (int ky = 0; ky < 5; ++ky)
            for (int kx = 0; kx < 5; ++kx) {
                const unsigned char* px = r[ky] + 3 * clampIdx(x + kx - 2, in.cols);
                const int w = G5[ky][kx];
                sum[0] += w * px[0];
                sum[1] += w * px[1];
                sum[2] += w * px[2];
            }
        for (int c = 0; c < 3; ++c) d[3 * x + c] = clamp255((sum[c] + 128) >> 8);
    }
}

// 3x3 sharpen: [0 -1 0; -1 5 -1; 0 -1 0].
const int S3[3][3] = {{0, -1, 0}, {-1, 5, -1}, {0, -1, 0}};

void rowSharpen3(const cv::Mat& in, cv::Mat& out, int y, const Params&) {
    const unsigned char* r[3];
    for (int k = 0; k < 3; ++k) r[k] = in.ptr<unsigned char>(clampIdx(y + k - 1, in.rows));
    unsigned char* d = out.ptr<unsigned char>(y);
    for (int x = 0; x < in.cols; ++x) {
        int sum[3] = {0, 0, 0};
        for (int ky = 0; ky < 3; ++ky)
            for (int kx = 0; kx < 3; ++kx) {
                const int w = S3[ky][kx];
                if (w == 0) continue;
                const unsigned char* px = r[ky] + 3 * clampIdx(x + kx - 1, in.cols);
                sum[0] += w * px[0];
                sum[1] += w * px[1];
                sum[2] += w * px[2];
            }
        for (int c = 0; c < 3; ++c) d[3 * x + c] = clamp255(sum[c]);
    }
}

inline void applyRow(Op op, const cv::Mat& in, cv::Mat& out, int y, const Params& p) {
    switch (op) {
        case Op::BrightnessContrast: rowBrightnessContrast(in, out, y, p); break;
        case Op::Grayscale:          rowGrayscale(in, out, y, p); break;
        case Op::Threshold:          rowThreshold(in, out, y, p); break;
        case Op::GaussianBlur5:      rowGaussian5(in, out, y, p); break;
        case Op::Sharpen3:           rowSharpen3(in, out, y, p); break;
    }
}

}  // namespace

std::vector<Op> parseOps(const std::string& list) {
    std::vector<Op> ops;
    std::stringstream ss(list);
    std::string t;
    while (std::getline(ss, t, ',')) {
        if (t == "bc") ops.push_back(Op::BrightnessContrast);
        else if (t == "gray") ops.push_back(Op::Grayscale);
        else if (t == "thresh") ops.push_back(Op::Threshold);
        else if (t == "blur") ops.push_back(Op::GaussianBlur5);
        else if (t == "sharpen") ops.push_back(Op::Sharpen3);
        else if (!t.empty()) throw std::runtime_error("unknown operation: " + t);
    }
    if (ops.empty()) throw std::runtime_error("no operations selected");
    return ops;
}

std::string opName(Op op) {
    switch (op) {
        case Op::BrightnessContrast: return "bc";
        case Op::Grayscale: return "gray";
        case Op::Threshold: return "thresh";
        case Op::GaussianBlur5: return "blur";
        case Op::Sharpen3: return "sharpen";
    }
    return "?";
}

// Two buffers ("ping-pong"): stage s reads buf[s%2] and writes buf[(s+1)%2].
// Reading and writing different buffers is what makes the convolution safe
// to parallelise: no thread ever reads a pixel another thread is writing.

cv::Mat processSerial(const cv::Mat& src, const std::vector<Op>& ops, const Params& p) {
    cv::Mat buf[2] = {src.clone(), cv::Mat(src.size(), src.type())};
    for (size_t s = 0; s < ops.size(); ++s) {
        const cv::Mat& in = buf[s % 2];
        cv::Mat& out = buf[(s + 1) % 2];
        for (int y = 0; y < in.rows; ++y) applyRow(ops[s], in, out, y, p);
    }
    return buf[ops.size() % 2];
}

cv::Mat processParallel(const cv::Mat& src, const std::vector<Op>& ops, const Params& p,
                        int threads, std::vector<ThreadStats>* stats) {
    cv::Mat buf[2] = {src.clone(), cv::Mat(src.size(), src.type())};
    std::vector<ThreadStats> local(threads);
    const int rows = src.rows;

    // One team of threads for the whole image (fork once, not once per stage).
    #pragma omp parallel num_threads(threads)
    {
        const int tid = omp_get_thread_num();
        ThreadStats& me = local[tid];  // each thread writes only its own slot

        for (size_t s = 0; s < ops.size(); ++s) {
            const cv::Mat& in = buf[s % 2];  // shared, read-only during this stage
            cv::Mat& out = buf[(s + 1) % 2]; // shared, but each row has one owner

            double t0 = omp_get_wtime();
            // Domain decomposition: rows split into contiguous equal blocks.
            #pragma omp for schedule(static) nowait
            for (int y = 0; y < rows; ++y) {
                applyRow(ops[s], in, out, y, p);
                me.rows++;
            }
            double t1 = omp_get_wtime();

            // Barrier between stages: the next stage reads neighbouring rows
            // that other threads wrote, so everyone must finish this stage first.
            #pragma omp barrier
            me.busy += t1 - t0;
            me.barrierWait += omp_get_wtime() - t1;
        }
    }

    if (stats) *stats = local;
    return buf[ops.size() % 2];
}
