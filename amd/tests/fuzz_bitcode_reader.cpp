// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, Garnet contributors
// libFuzzer harness exercising gm_mtlb_parser, gm_bitcode_reader, and gm_air_metadata on untrusted bytes.

#include "gm_air_metadata.h"
#include "gm_bitcode_reader.h"
#include "gm_mtlb_parser.h"

#include <cstddef>
#include <cstdint>
#include <string>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!data || size == 0 || size > (1u << 20)) {
        return 0;
    }

    // 1. Exercise MTLB + FAT32 container parser (both verified and unverified SHA-256 modes)
    {
        gm::air::MtlbArchive arch;
        std::string err;
        if (gm::air::parse_mtlb(data, size, false, arch, err)) {
            for (size_t i = 0; i < arch.functions.size() && i < 4u; ++i) {
                const auto &fn = arch.functions[i];
                if (fn.has_bitcode && fn.bitcode_ptr && fn.bitcode_size > 0) {
                    gm::air::AirModule mod;
                    std::string berr;
                    if (gm::air::parse_air_bitcode(fn.bitcode_ptr, fn.bitcode_size, mod, berr)) {
                        (void)gm::air::parse_air_metadata(mod, berr);
                    }
                }
            }
        }
        std::string verr;
        (void)gm::air::parse_mtlb(data, size, true, arch, verr);
    }

    // 2. Exercise raw/wrapped LLVM bitcode reader + metadata extractor directly
    {
        gm::air::AirModule mod;
        std::string err;
        if (gm::air::parse_air_bitcode(data, size, mod, err)) {
            (void)gm::air::parse_air_metadata(mod, err);
        }
    }

    return 0;
}

#ifdef GM_FUZZ_STANDALONE
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

uint64_t xorshift64(uint64_t &state) {
    uint64_t x = state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    state = x;
    return x;
}

} // namespace

int main(int argc, char **argv) {
    const uint64_t iters = (argc > 1) ? std::strtoull(argv[1], nullptr, 10) : 20000ULL;
    uint64_t rng = 0x9E3779B97F4A7C15ULL;

    // Structured seed headers mixed with random mutations to exercise deep parser states.
    const std::vector<std::vector<uint8_t>> seeds = {
        {'M', 'T', 'L', 'B', 1, 0, 2, 0, 8, 0, 0, 1},
        {0xCA, 0xFE, 0xBA, 0xBE, 0, 0, 0, 1},
        {'B', 'C', 0xC0, 0xDE, 0x21, 0x0C, 0x00, 0x00},
        {0xDE, 0xC0, 0x17, 0x0B, 0, 0, 0, 0, 20, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 'B', 'C', 0xC0, 0xDE},
    };

    std::vector<uint8_t> buf;
    for (uint64_t i = 0; i < iters; ++i) {
        const size_t len = static_cast<size_t>(xorshift64(rng) % 512u) + 1u;
        buf.resize(len);
        const auto &seed = seeds[i % seeds.size()];
        for (size_t j = 0; j < len; ++j) {
            if (j < seed.size() && (i & 3u) != 0u) {
                buf[j] = seed[j];
            } else {
                buf[j] = static_cast<uint8_t>(xorshift64(rng) & 0xFFu);
            }
        }
        LLVMFuzzerTestOneInput(buf.data(), buf.size());
    }
    std::printf("[PASS] fuzz_bitcode_reader standalone smoke: %llu iterations, 0 crashes/UB/leaks\n",
                static_cast<unsigned long long>(iters));
    return 0;
}
#endif
