#include "basalt/model/control_vectors.hpp"
#include "basalt/model/flags.hpp"

#include <cmath>
#include <sstream>

namespace basalt::model {

bool parse_control_vector_flag(const std::string& a, FlagArgs& args, ControlVectorOptions& o, int& code) {
    if (a == "--control-vector") o.files.push_back({args.next("--control-vector"), 1.0f});
    else if (a == "--control-vector-scaled") {
        // FILE:SCALE, comma-separated; the LAST colon splits
        std::stringstream list(args.next("--control-vector-scaled"));
        std::string item;
        while (std::getline(list, item, ',')) {
            const size_t colon = item.rfind(':');
            char* end = nullptr;
            const float sc = colon == std::string::npos ? 0.0f : std::strtof(item.c_str() + colon + 1, &end);
            if (colon == std::string::npos || colon == 0 || end == item.c_str() + colon + 1 || *end != '\0' || !std::isfinite(sc)) {
                basalt::log::error("basalt", "--control-vector-scaled: expected FILE:SCALE, got '%s'", item.c_str());
                { code = 2; return true; }
            }
            o.files.push_back({item.substr(0, colon), sc});
        }
    }
    else if (a == "--control-vector-layer-range") {
        o.first = std::atoi(args.next("--control-vector-layer-range"));
        o.last = std::atoi(args.next("--control-vector-layer-range"));
    }
    else if (a == "--cvec-mode") {
        const std::string m = args.next("--cvec-mode");
        if (m == "project") o.mode = 0;
        else if (m == "add") o.mode = 1;
        else { basalt::log::error("basalt", "--cvec-mode: add or project, got '%s'", m.c_str()); { code = 2; return true; } }
    }
    else if (a == "--cvec-dir") {
        const std::string d = args.next("--cvec-dir");
        if (d == "per-layer") o.single = -1;
        else if (d.rfind("single:", 0) == 0) o.single = std::atoi(d.c_str() + 7);
        else { basalt::log::error("basalt", "--cvec-dir: per-layer or single:L, got '%s'", d.c_str()); { code = 2; return true; } }
    }
    else return false;
    return true;
}

}  // namespace basalt::model
