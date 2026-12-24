// SPDX-License-Identifier: BSD-2-Clause-Patent
// What a shader writes for os_log, shared with the driver that prints it.
//
// The log buffer starts with a 32-byte header; records follow it. A record is
// GmAirLogRecord and one 8-byte slot per scalar argument. Strings are never in
// the buffer: a record names them by the key of their text, and the driver
// finds the text among the string constants of the shader.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gm::air {

struct AirModule;
struct AirGlobalVar;

inline constexpr uint32_t kGmAirLogMagic = 0x474C4F47u;
inline constexpr uint32_t kGmAirLogMaxArgs = 16u;

/* Header words the shader reads or updates. */
inline constexpr uint32_t kGmAirLogWriteOffset = 0u; /* bytes of records reserved so far */
inline constexpr uint32_t kGmAirLogCapacity = 4u;    /* bytes of records that fit */
inline constexpr uint32_t kGmAirLogDropped = 8u;
inline constexpr uint32_t kGmAirLogMinLevel = 12u;   /* 0 turns logging off */
inline constexpr uint32_t kGmAirLogHeaderBytes = 32u;

/* The values of MTLLogLevel. */
enum GmAirLogLevel : uint32_t {
    GM_AIR_LOG_DEBUG = 1,
    GM_AIR_LOG_INFO = 2,
    GM_AIR_LOG_NOTICE = 3,
    GM_AIR_LOG_ERROR = 4,
    GM_AIR_LOG_FAULT = 5,
};

/* Four bits per argument in GmAirLogRecord::types. */
enum GmAirLogType : uint32_t {
    GM_AIR_LOG_I32 = 1,
    GM_AIR_LOG_I64 = 3,
    GM_AIR_LOG_F32 = 5,
    GM_AIR_LOG_F64 = 6,
    GM_AIR_LOG_POINTER = 9, /* or the key of a string */
};

struct GmAirLogRecord {
    uint32_t magic;
    uint32_t bytes; /* with the arguments */
    uint32_t level;
    uint32_t arg_count;
    uint64_t types;
    uint64_t format;
    uint64_t subsystem; /* 0 = none */
    uint64_t category;
};
static_assert(sizeof(GmAirLogRecord) == 48u);

/* FNV-1a of the text; 0 means "no string". */
inline uint64_t air_log_key(const char *text, size_t length) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < length; ++i) h = (h ^ static_cast<uint8_t>(text[i])) * 0x100000001b3ull;
    return h ? h : 1ull;
}

/* The global a constant pointer names, directly or through a cast or an all-zero GEP. */
const AirGlobalVar *air_constant_base(const AirModule &mod, uint32_t value_id);

/* The text of a constant char array. */
bool air_string_constant(const AirModule &mod, const AirGlobalVar &gv, std::string &text);

/* Every string constant of a module that logs; empty for one that does not. */
std::vector<std::string> air_log_strings(const AirModule &mod);

} // namespace gm::air
