#pragma once
// Model profile of the qwen4 (Flash-Next architecture) engine: the sizes that differ between the models of the
// architecture. They are compile-time constants (kernels unroll and size shared memory by them), so each model has
// its own build of the engine, selected by QE_FLASH_MODEL:
//   0  Qwen3.8-Flash-Next (qwen4_exp)  libqflash.so   / flash_run
//   1  Qwen4-35B-A3B      (qwen4_moe)  libqflash35.so / flash_run35
// Both are the same architecture (transformers' Qwen4Moe classes are its Qwen4Exp ones); at start-up the engine checks
// the model's config.json against the profile it was built for (flash_check_config).
#ifndef QE_FLASH_MODEL
#define QE_FLASH_MODEL 0
#endif
// routed expert weights: 4 (INT4 g128), 6 (6-bit g128: libqflash35w6 / flash_run35w6) or 8 (INT8 g128: libqflash35w8 /
// flash_run35w8); every MoE kernel the engine launches reads them (k_moe_gu / dn, the grouped k_moe_gu_g / dn_g, the
// prefill k_moe_gu_q / dn_q / dn_pf)
#ifndef QE_EXPERT_BITS
#define QE_EXPERT_BITS 4
#endif
constexpr int kExpertBits = QE_EXPERT_BITS;
static_assert(kExpertBits == 4 || kExpertBits == 6 || kExpertBits == 8, "QE_EXPERT_BITS: 4, 6 or 8");

struct ModelProfile {
    const char* name;        // for messages
    const char* model_type;  // config.json model_type
    const char* lib;         // the library / tool suffix of this build ("" or "35")
    int hidden, layers, experts, topk, inter;  // hidden_size, num_hidden_layers, num_experts, num_experts_per_tok, moe_intermediate_size
    int q_heads, v_heads;    // num_attention_heads, linear_num_value_heads
    int lowrank;             // hc_lowrank
    int ngram_rows;          // rows of one n-gram table shard (ple_embedding.ngram_embedding.shard_i)
    int native_ctx;          // trained context (max_position_embeddings): YaRN only above it
    bool tp3;                // the head counts split over 3 tensor-parallel ranks
    // FLASH_MTP_CONF default: the confidence-sized draft chain (kmin 3 .. kmax 5). Qwen4-35B: off (fixed k): its draft
    // passes are short, so the chain's conditional-node idle (~85 us per optional pass) outweighs the extra drafts
    // (server, 6-bit + draft vocabulary: fixed k=3 299 / 356 tok/s narrative / code vs chain 284 / 341)
    bool mtp_conf;
};

#if QE_FLASH_MODEL == 0
constexpr ModelProfile kModel{"Qwen3.8-Flash-Next", "qwen4_exp", "", 2560, 48, 512, 10, 640, 24, 48, 320, 2500012, 262144, true, true};
#elif QE_FLASH_MODEL == 1
constexpr ModelProfile kModel{"Qwen4-35B-A3B", "qwen4_moe", "35", 2048, 40, 256, 8, 512, 16, 32, 256, 1250028, 1048576, false, false};
#else
#error "QE_FLASH_MODEL: 0 (Qwen3.8-Flash-Next) or 1 (Qwen4-35B-A3B)"
#endif
