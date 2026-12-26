// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Evaluate E2M1 FP4 (g=16, g=32, MXFP4 UE8M0) vs Q4_0 vs Q8_0 cosine similarity
// on actual RadixArk/Qwen4-35B-A3B-Dflash2 weights (model.safetensors).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

static const float E2M1_VALS[15] = {
    -6.0f, -4.0f, -3.0f, -2.0f, -1.5f, -1.0f, -0.5f, 0.0f,
     0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f
};
static const float E2M1_MIDS[14] = {
    -5.0f, -3.5f, -2.5f, -1.75f, -1.25f, -0.75f, -0.25f,
     0.25f,  0.75f,  1.25f,  1.75f,  2.5f,  3.5f,  5.0f
};

static inline float bf16_to_f32(uint16_t u) {
    uint32_t v = (uint32_t)u << 16;
    float f;
    memcpy(&f, &v, 4);
    return f;
}

static inline float fp32_to_fp16_roundtrip(float x) {
    // Round to FP16 precision using IEEE 754 half-precision approximation
    _Float16 h = (_Float16)x;
    return (float)h;
}

static inline float quant_e2m1_scalar(float v) {
    int lo = 0, hi = 14;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (v > E2M1_MIDS[mid]) lo = mid + 1;
        else hi = mid;
    }
    return E2M1_VALS[lo];
}

struct Metrics {
    double c_q4 = 0, c_mx = 0, c_f32 = 0, c_f16 = 0, c_q8 = 0;
};

static Metrics eval_tensor(const uint16_t* bf16, size_t n) {
    double norm_w = 0;
    double dot_q4 = 0, norm_q4 = 0;
    double dot_mx = 0, norm_mx = 0;
    double dot_f32 = 0, norm_f32 = 0;
    double dot_f16 = 0, norm_f16 = 0;
    double dot_q8 = 0, norm_q8 = 0;

    // Group size 32 pass (Q4_0, MXFP4, FP4-g32, Q8_0)
    for (size_t i = 0; i < n; i += 32) {
        size_t len = std::min((size_t)32, n - i);
        float blk[32];
        float amax = 0.0f;
        for (size_t j = 0; j < len; ++j) {
            float v = bf16_to_f32(bf16[i + j]);
            blk[j] = v;
            float a = fabsf(v);
            if (a > amax) amax = a;
            norm_w += (double)v * v;
        }
        float s_q4 = amax > 0 ? amax / 7.0f : 1.0f;
        float s_q8 = amax > 0 ? amax / 127.0f : 1.0f;
        float s_mx = amax > 0 ? exp2f(ceilf(log2f(std::max(amax / 6.0f, 1e-38f)))) : 1.0f;
        float s_f32 = amax > 0 ? fp32_to_fp16_roundtrip(amax / 6.0f) : 1.0f;
        if (s_f32 == 0.0f) s_f32 = 1.0f;

        for (size_t j = 0; j < len; ++j) {
            float v = blk[j];
            float dq4 = std::clamp(roundf(v / s_q4), -8.0f, 7.0f) * s_q4;
            float dq8 = std::clamp(roundf(v / s_q8), -127.0f, 127.0f) * s_q8;
            float dmx = quant_e2m1_scalar(v / s_mx) * s_mx;
            float df32 = quant_e2m1_scalar(v / s_f32) * s_f32;
            dot_q4 += (double)v * dq4; norm_q4 += (double)dq4 * dq4;
            dot_q8 += (double)v * dq8; norm_q8 += (double)dq8 * dq8;
            dot_mx += (double)v * dmx; norm_mx += (double)dmx * dmx;
            dot_f32 += (double)v * df32; norm_f32 += (double)df32 * df32;
        }
    }

    // Group size 16 pass (NVFP4 / FP4-g16)
    for (size_t i = 0; i < n; i += 16) {
        size_t len = std::min((size_t)16, n - i);
        float blk[16];
        float amax = 0.0f;
        for (size_t j = 0; j < len; ++j) {
            float v = bf16_to_f32(bf16[i + j]);
            blk[j] = v;
            float a = fabsf(v);
            if (a > amax) amax = a;
        }
        float s_f16 = amax > 0 ? fp32_to_fp16_roundtrip(amax / 6.0f) : 1.0f;
        if (s_f16 == 0.0f) s_f16 = 1.0f;
        for (size_t j = 0; j < len; ++j) {
            float v = blk[j];
            float df16 = quant_e2m1_scalar(v / s_f16) * s_f16;
            dot_f16 += (double)v * df16; norm_f16 += (double)df16 * df16;
        }
    }

    auto c = [&](double d, double nb) -> double {
        if (norm_w == 0 || nb == 0) return 1.0;
        return d / sqrt(norm_w * nb);
    };
    return {c(dot_q4, norm_q4), c(dot_mx, norm_mx), c(dot_f32, norm_f32), c(dot_f16, norm_f16), c(dot_q8, norm_q8)};
}

struct TensorInfo {
    std::string name;
    std::string dtype;
    std::vector<size_t> shape;
    size_t off0 = 0, off1 = 0;
};

// Minimal parser for safetensors JSON header
static std::vector<TensorInfo> parse_header(const std::string& hdr) {
    std::vector<TensorInfo> out;
    size_t pos = 0;
    auto skip_ws = [&]() { while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' || hdr[pos] == '\t' || hdr[pos] == ',')) pos++; };
    auto read_str = [&]() -> std::string {
        skip_ws();
        if (pos >= hdr.size() || hdr[pos] != '"') return "";
        pos++;
        std::string s;
        while (pos < hdr.size() && hdr[pos] != '"') {
            if (hdr[pos] == '\\' && pos + 1 < hdr.size()) pos++;
            s.push_back(hdr[pos++]);
        }
        if (pos < hdr.size()) pos++;
        return s;
    };
    auto read_u64 = [&]() -> size_t {
        skip_ws();
        size_t v = 0;
        while (pos < hdr.size() && hdr[pos] >= '0' && hdr[pos] <= '9') {
            v = v * 10 + (hdr[pos++] - '0');
        }
        return v;
    };

    if (hdr.empty() || hdr[0] != '{') return out;
    pos = 1;
    while (pos < hdr.size()) {
        skip_ws();
        if (pos >= hdr.size() || hdr[pos] == '}') break;
        std::string key = read_str();
        skip_ws();
        if (pos < hdr.size() && hdr[pos] == ':') pos++;
        skip_ws();
        if (pos >= hdr.size() || hdr[pos] != '{') break;
        pos++; // enter object
        TensorInfo ti;
        ti.name = key;
        int depth = 1;
        if (key == "__metadata__") {
            while (pos < hdr.size() && depth > 0) {
                if (hdr[pos] == '"') { read_str(); continue; }
                if (hdr[pos] == '{') depth++;
                else if (hdr[pos] == '}') depth--;
                pos++;
            }
            continue;
        }
        while (pos < hdr.size() && hdr[pos] != '}') {
            skip_ws();
            if (hdr[pos] == '}') break;
            std::string f = read_str();
            skip_ws();
            if (pos < hdr.size() && hdr[pos] == ':') pos++;
            skip_ws();
            if (f == "dtype") {
                ti.dtype = read_str();
            } else if (f == "shape") {
                if (hdr[pos] == '[') pos++;
                while (pos < hdr.size() && hdr[pos] != ']') {
                    skip_ws();
                    if (hdr[pos] == ']') break;
                    ti.shape.push_back(read_u64());
                    skip_ws();
                }
                if (pos < hdr.size() && hdr[pos] == ']') pos++;
            } else if (f == "data_offsets") {
                if (hdr[pos] == '[') pos++;
                ti.off0 = read_u64();
                ti.off1 = read_u64();
                skip_ws();
                if (pos < hdr.size() && hdr[pos] == ']') pos++;
            }
            skip_ws();
        }
        if (pos < hdr.size() && hdr[pos] == '}') pos++;
        out.push_back(std::move(ti));
    }
    return out;
}

int main(int argc, char** argv) {
    const char* env_dir = std::getenv("PLASM_MODEL_DIR");
    std::string default_path = (env_dir && env_dir[0])
        ? (std::string(env_dir) + "/qwen4-dflash2/model.safetensors")
        : std::string("models/qwen4-dflash2/model.safetensors");
    const char* path = argc > 1 ? argv[1] : default_path.c_str();
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); return 1; }
    uint64_t hdr_len = 0;
    f.read((char*)&hdr_len, 8);
    std::string hdr(hdr_len, '\0');
    f.read(hdr.data(), hdr_len);
    size_t data_start = 8 + hdr_len;

    auto tensors = parse_header(hdr);
    std::sort(tensors.begin(), tensors.end(), [](const TensorInfo& a, const TensorInfo& b) { return a.name < b.name; });

    printf("Loaded %zu tensors from %s\n\n", tensors.size(), path);
    printf("%-45s %-16s %10s %11s %10s %10s %10s\n", "Tensor", "Shape", "Q4_0(g32)", "MXFP4(g32)", "FP4(g32)", "FP4(g16)", "Q8_0(g32)");
    printf("%s\n", std::string(118, '-').c_str());

    struct Agg { size_t n = 0; double q4 = 0, mx = 0, f32 = 0, f16 = 0, q8 = 0; };
    std::map<std::string, Agg> cats;
    std::vector<uint16_t> buf;

    for (const auto& t : tensors) {
        if (t.dtype != "BF16" || t.shape.size() < 2) continue;
        size_t elems = 1, min_d = t.shape[0];
        for (size_t d : t.shape) { elems *= d; if (d < min_d) min_d = d; }
        if (min_d < 2) continue;

        buf.resize(elems);
        f.seekg(data_start + t.off0);
        f.read((char*)buf.data(), elems * 2);

        Metrics m = eval_tensor(buf.data(), elems);
        std::string cat = "other";
        if (t.name.find("fc") != std::string::npos) cat = "fc";
        else if (t.name.find("conv") != std::string::npos) cat = "conv";
        else if (t.name.find("self_attn") != std::string::npos) cat = "attn_proj";
        else if (t.name.find("mlp") != std::string::npos) cat = "mlp_proj";
        else if (t.name.find("codebook") != std::string::npos || t.name.find("selector") != std::string::npos) cat = "selector";

        auto& a = cats[cat];
        a.n += elems;
        a.q4 += m.c_q4 * elems;
        a.mx += m.c_mx * elems;
        a.f32 += m.c_f32 * elems;
        a.f16 += m.c_f16 * elems;
        a.q8 += m.c_q8 * elems;

        if (cat == "fc" || cat == "conv" || cat == "selector" || cat == "other" || t.name.find("layers.0.") != std::string::npos) {
            std::string sh = "[";
            for (size_t i = 0; i < t.shape.size(); ++i) sh += (i ? "," : "") + std::to_string(t.shape[i]);
            sh += "]";
            printf("%-45s %-16s %10.6f %11.6f %10.6f %10.6f %10.6f\n",
                   t.name.c_str(), sh.c_str(), m.c_q4, m.c_mx, m.c_f32, m.c_f16, m.c_q8);
        }
    }

    printf("\n=== Category Summary (element-weighted mean weight cosine) ===\n");
    printf("%-15s %10s %10s %11s %10s %10s %10s\n", "Category", "Params(M)", "Q4_0(g32)", "MXFP4(g32)", "FP4(g32)", "FP4(g16)", "Q8_0(g32)");
    printf("%s\n", std::string(82, '-').c_str());
    for (const auto& [cat, a] : cats) {
        printf("%-15s %10.2f %10.6f %11.6f %10.6f %10.6f %10.6f\n",
               cat.c_str(), a.n / 1e6, a.q4 / a.n, a.mx / a.n, a.f32 / a.n, a.f16 / a.n, a.q8 / a.n);
    }
    return 0;
}
