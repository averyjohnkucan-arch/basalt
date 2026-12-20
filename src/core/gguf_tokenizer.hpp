#pragma once
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include <mutex>

namespace basalt::core {
inline std::string json_token(const std::string& value) {
    std::string out = "\"";
    const char hex[] = "0123456789abcdef";
    for (unsigned char ch : value) {
        if (ch == '\"' || ch == '\\') {
            out += '\\';
            out += (char)ch;
        } else if (ch < 32) {
            out += "\\u00";
            out += hex[ch >> 4];
            out += hex[ch & 15];
        } else
            out += (char)ch;
    }
    out += '\"';
    return out;
}
inline FileRange gguf_tokenizer_range(const std::string& path, const std::string& name) {
    if (!name.starts_with("tokenizer/"))
        return {};
    static std::mutex mutex;
    static std::map<std::string, std::map<std::string, FileRange>> cache;
    std::lock_guard<std::mutex> lock(mutex);
    auto& files = cache[path];
    if (files.empty()) {
        std::string why;
        auto map = platform::MappedFile::open_ro(path, &why);
        if (!map)
            throw std::runtime_error(why);
        Cursor c(map->data(), map->size());
        if (c.read<uint32_t>() != 0x46554747u || c.read<uint32_t>() != 3)
            throw std::runtime_error("invalid tokenizer GGUF");
        c.read<uint64_t>();
        const auto keys = c.read<uint64_t>();
        for (uint64_t i = 0; i < keys; ++i) {
            const auto key = c.str();
            const auto type = (MetaType)c.read<uint32_t>();
            std::string key_out, data;
            if (key == "tokenizer.ggml.pre" && type == MetaType::STRING) {
                key_out = "tokenizer/tokenizer.json";
                data = "{\"pre\":" + json_token(c.str()) + "}";
            } else if (key == "tokenizer.chat_template" && type == MetaType::STRING) {
                key_out = "tokenizer/chat_template.jinja";
                data = c.str();
            } else if (type == MetaType::ARRAY && (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges" ||
                                                   key == "tokenizer.ggml.token_type")) {
                const auto elem = (MetaType)c.read<uint32_t>();
                const uint64_t n = c.read<uint64_t>();
                if (n > 1000000)
                    throw std::runtime_error("implausible GGUF tokenizer array length");
                if (key == "tokenizer.ggml.tokens" && elem == MetaType::STRING) {
                    key_out = "tokenizer/vocab.json";
                    data = "{";
                    for (uint64_t j = 0; j < n; ++j) {
                        if (j)
                            data += ',';
                        data += json_token(c.str()) + ":" + std::to_string(j);
                    }
                    data += '}';
                } else if (key == "tokenizer.ggml.merges" && elem == MetaType::STRING) {
                    key_out = "tokenizer/merges.txt";
                    for (uint64_t j = 0; j < n; ++j) {
                        if (j)
                            data += '\n';
                        data += c.str();
                    }
                } else if (key == "tokenizer.ggml.token_type" && (elem == MetaType::I32 || elem == MetaType::U32)) {
                    key_out = "tokenizer/token_type.json";
                    data = "[";
                    for (uint64_t j = 0; j < n; ++j) {
                        if (j)
                            data += ',';
                        data += std::to_string(c.read<uint32_t>());
                    }
                    data += ']';
                } else
                    throw std::runtime_error("invalid GGUF tokenizer array " + key);
            } else {
                skip_value(c, type);
                continue;
            }
            files.emplace(key_out, FileRange::metadata(key_out, std::move(data)));
        }
    }
    const auto it = files.find(name);
    return it == files.end() ? FileRange{} : it->second;
}
} // namespace basalt::core
