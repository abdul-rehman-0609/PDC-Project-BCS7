// filters.hpp - image operations (serial + OpenMP) for the PDC project.
//
// Every operation is written as a ROW KERNEL: a function that computes one
// output row from the (read-only) input image. The serial and the OpenMP
// pipelines call exactly the same row kernels, so both modes use identical
// arithmetic and rounding and their outputs must match pixel by pixel.
#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>

enum class Op { BrightnessContrast, Grayscale, Threshold, GaussianBlur5, Sharpen3 };

struct Params {
    double contrast   = 1.2;  // alpha in  out = alpha * in + beta
    double brightness = 20;   // beta
    int    threshold  = 128;  // luminance cut-off for black/white
};

// Per-thread measurements from one parallel run (used to discuss load
// balance, barrier cost and OpenMP overhead in the report).
struct ThreadStats {
    double busy = 0;         // seconds spent computing rows
    double barrierWait = 0;  // seconds spent waiting at stage barriers
    long   rows = 0;         // rows this thread processed (all stages)
};

// Parse "bc,gray,thresh,blur,sharpen" into a list of operations.
std::vector<Op> parseOps(const std::string& list);
std::string opName(Op op);

// Run the selected stages on one image, serially (one thread, plain loops).
// Returns the processed image. Timing is done by the caller.
cv::Mat processSerial(const cv::Mat& src, const std::vector<Op>& ops, const Params& p);

// Same stages with OpenMP: one parallel region per image, an
// `omp for schedule(static)` over rows per stage, and a barrier between stages.
cv::Mat processParallel(const cv::Mat& src, const std::vector<Op>& ops, const Params& p,
                        int threads, std::vector<ThreadStats>* stats = nullptr);

// Number of PIXELS where any channel differs between two images
// (0 = identical outputs; a size/type mismatch counts every pixel of a).
long countMismatches(const cv::Mat& a, const cv::Mat& b);
