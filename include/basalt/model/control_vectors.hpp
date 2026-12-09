#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::model {

class FlagArgs;
struct ControlVectorOptions {
    std::vector<std::pair<std::string, float>> files;
    int first = -1, last = -1;
    int mode = 1;      // 0 projects out the direction, 1 adds it
    int single = -1;   // negative selects each layer's own direction
};
bool parse_control_vector_flag(const std::string& name, FlagArgs& args, ControlVectorOptions& options, int& code);
bool load_control_vectors(const ControlVectorOptions& options, int64_t layers, int64_t width, int64_t streams,
                          const char* model_hint, std::string& summary, std::string& error);

}  // namespace basalt::model
