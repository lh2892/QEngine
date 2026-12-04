#pragma once
// Start-up check: the model directory's config.json against the model profile this engine was built for
// (model_profile.h). A Qwen4-35B directory given to libqflash (or Flash-Next to libqflash35) stops here with a message
// naming the right build, instead of loading tensors of the wrong shape.
#include <fstream>
#include <sstream>
#include <string>
#include "../json.h"
#include "model_profile.h"

// "" when the config matches, else the reason
inline std::string flash_check_config(const std::string& model_dir) {
    std::ifstream f(model_dir + "/config.json");
    if (!f) return "cannot read " + model_dir + "/config.json";
    std::stringstream ss;
    ss << f.rdbuf();
    try {
        const Json root = Json::parse(ss.str());
        const Json& t = root.has("text_config") ? root["text_config"] : root;
        std::string bad;
        auto want = [&](const char* key, long long v) {
            if (!t.has(key)) { bad += std::string(bad.empty() ? "" : ", ") + key + " missing"; return; }
            const long long got = t[key].i();
            if (got != v) bad += std::string(bad.empty() ? "" : ", ") + key + " " + std::to_string(got) + " (built for " + std::to_string(v) + ")";
        };
        want("hidden_size", kModel.hidden);
        want("num_hidden_layers", kModel.layers);
        want("num_experts", kModel.experts);
        want("num_experts_per_tok", kModel.topk);
        want("moe_intermediate_size", kModel.inter);
        want("num_attention_heads", kModel.q_heads);
        want("linear_num_value_heads", kModel.v_heads);
        want("hc_lowrank", kModel.lowrank);
        {  // routed expert width (tools/convert_flash_next.py --expert-bits; no key: INT4)
            const long long eb = root.has("qengine_expert_bits") ? root["qengine_expert_bits"].i() : 4;
            if (eb != kExpertBits)
                bad += std::string(bad.empty() ? "" : ", ") + "qengine_expert_bits " + std::to_string(eb) + " (built for " +
                       std::to_string(kExpertBits) + ": the 6- / 8-bit builds are libqflash35w6 / w8, flash_run35w6 / w8)";
        }
        if (bad.empty()) return "";
        const std::string mt = root.has("model_type") ? root["model_type"].str : "?";
        return "config.json (" + mt + ") does not match this build (" + kModel.name + ", " + kModel.model_type +
               "): " + bad + ". Flash-Next runs on build/libqflash.so / flash_run, Qwen4-35B-A3B on build/libqflash35.so / flash_run35";
    } catch (const std::exception& ex) {
        return std::string("config.json: ") + ex.what();
    }
}
