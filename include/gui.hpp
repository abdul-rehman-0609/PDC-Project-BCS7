// gui.hpp - interactive OpenCV window for choosing operations and settings.
#pragma once

#include "filters.hpp"

#include <string>
#include <vector>

// Opens a controls window (sliders) and a before/after preview window.
// Every change re-runs the selected stages on the current image both serially
// and with OpenMP, and shows both times and whether the outputs match.
// Keys: n/p next/previous image, s save, b run the batch with these settings, q/Esc quit.
// On return, `ops`, `p` and `threads` hold the chosen settings; the result is
// true when the user pressed b (run the whole folder with them).
bool runGui(const std::vector<std::string>& files, std::string& ops, Params& p, int& threads,
            const std::string& outDir);
