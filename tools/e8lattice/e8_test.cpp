//
//  e8_test.cpp
//  MNN
//
//  Correctness gate (C++ kernel vs numpy reference of the same quantized weights) and single-thread GEMV
//  latency against fp32 and int4-g128 baselines of the same shape.
//  usage: e8_test <layer.e8w> [...]   (expects layer.e8t next to each .e8w)
//

#include "E8Linear.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace MNN::E8;

static double nowSec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <typename F>
static double medianUs(F fn) {
    fn();
    std::vector<double> runs;
    for (int r = 0; r < 7; ++r) {
        int iters = 0;
        double t0 = nowSec(), t1 = t0;
        while (t1 - t0 < 0.05) {
            fn();
            ++iters;
            t1 = nowSec();
        }
        runs.push_back((t1 - t0) * 1e6 / iters);
    }
    std::sort(runs.begin(), runs.end());
    return runs[runs.size() / 2];
}

static void gemvF32(const float* w, const float* x, float* y, int out, int in) {
    for (int o = 0; o < out; ++o) {
        const float* r = w + (size_t)o * in;
        float a = 0.0f;
        for (int i = 0; i < in; ++i) {
            a += r[i] * x[i];
        }
        y[o] = a;
    }
}

// int4 asymmetric, group 128 along in, two nibbles per byte, fp32 scale/zero per group
static void gemvInt4(const uint8_t* q, const float* sc, const float* zp, const float* x, float* y, int out, int in) {
    const int ng = in / 128;
    for (int o = 0; o < out; ++o) {
        float a = 0.0f;
        for (int g = 0; g < ng; ++g) {
            const uint8_t* qb = q + ((size_t)o * in + (size_t)g * 128) / 2;
            const float* xb = x + (size_t)g * 128;
            float d = 0.0f, xs = 0.0f;
            for (int i = 0; i < 64; ++i) {
                d += (float)(qb[i] & 15) * xb[2 * i] + (float)(qb[i] >> 4) * xb[2 * i + 1];
                xs += xb[2 * i] + xb[2 * i + 1];
            }
            a += sc[o * ng + g] * d + zp[o * ng + g] * xs;
        }
        y[o] = a;
    }
}

static double relErr(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        num += (double)(a[i] - b[i]) * (a[i] - b[i]);
        den += (double)b[i] * b[i];
    }
    return std::sqrt(num / (den + 1e-30));
}

int main(int argc, char** argv) {
    if (argc < 2) {
        ::printf("usage: %s <layer.e8w> [...]\n", argv[0]);
        return 1;
    }
    int failures = 0;
    ::printf("%-34s %3s %10s %12s %12s | %9s %9s %9s | %8s %8s\n", "layer [out x in]", "k", "kernelErr", "quantErr",
             "bpw(+cb)", "e8 us", "f32 us", "int4 us", "e8 KB", "f32 KB");
    for (int a = 1; a < argc; ++a) {
        std::string wp = argv[a];
        std::string tp = wp.substr(0, wp.size() - 4) + ".e8t";
        E8Linear lin;
        if (!lin.load(wp.c_str())) {
            ::printf("FAIL load %s\n", wp.c_str());
            ++failures;
            continue;
        }
        FILE* f = ::fopen(tp.c_str(), "rb");
        int32_t hdr[3] = {0, 0, 0};
        if (f == nullptr || ::fread(hdr, 4, 3, f) != 3 || hdr[1] != lin.inDim() || hdr[2] != lin.outDim()) {
            ::printf("FAIL test vectors %s\n", tp.c_str());
            ++failures;
            if (f)
                ::fclose(f);
            continue;
        }
        const int m = hdr[0], in = hdr[1], out = hdr[2];
        std::vector<float> x((size_t)m * in), yRef((size_t)m * out), yFp((size_t)m * out), y((size_t)m * out);
        bool ok = ::fread(x.data(), 4, x.size(), f) == x.size() &&
                  ::fread(yRef.data(), 4, yRef.size(), f) == yRef.size() &&
                  ::fread(yFp.data(), 4, yFp.size(), f) == yFp.size();
        ::fclose(f);
        if (!ok) {
            ::printf("FAIL short read %s\n", tp.c_str());
            ++failures;
            continue;
        }
        lin.forward(x.data(), y.data(), m);
        const double kErr = relErr(y, yRef), qErr = relErr(y, yFp);
        // batch=1 tail check: same result as row 0 of the batched call
        std::vector<float> y1(out);
        lin.forward(x.data(), y1.data(), 1);
        double tail = 0.0;
        for (int o = 0; o < out; ++o)
            tail = std::max(tail, (double)std::fabs(y1[o] - y[o]));
        const bool pass = kErr < 1e-4 && tail < 1e-4 * (1.0 + std::fabs(y[0]));
        failures += pass ? 0 : 1;

        std::mt19937 rng(0);
        std::normal_distribution<float> nd;
        std::vector<float> w((size_t)out * in), sc((size_t)out * (in / 128)), zp(sc.size());
        std::vector<uint8_t> q4((size_t)out * in / 2);
        for (auto& v : w)
            v = nd(rng);
        for (auto& v : q4)
            v = (uint8_t)(rng() & 255);
        for (size_t i = 0; i < sc.size(); ++i) {
            sc[i] = 0.01f;
            zp[i] = -0.08f;
        }
        std::vector<float> yb(out);
        const double tE8 = medianUs([&]() { lin.forward(x.data(), yb.data(), 1); });
        const double tF32 = medianUs([&]() { gemvF32(w.data(), x.data(), yb.data(), out, in); });
        const double tI4 = medianUs([&]() { gemvInt4(q4.data(), sc.data(), zp.data(), x.data(), yb.data(), out, in); });
        const double bpw = 8.0 * lin.weightBytes() / ((double)out * in);
        char name[64];
        const size_t slash = wp.find_last_of('/');
        std::string base = wp.substr(slash == std::string::npos ? 0 : slash + 1);
        ::snprintf(name, sizeof(name), "%.20s [%dx%d]", base.c_str(), out, in);
        ::printf("%-34s %3d %10.2e %12.4f %6.3f(%4dKB) | %9.1f %9.1f %9.1f | %8.1f %8.1f %s\n", name, lin.codeBits(),
                 kErr, qErr, bpw, (int)(lin.codebookBytes() / 1024), tE8, tF32, tI4, lin.weightBytes() / 1024.0,
                 out * (double)in * 4 / 1024.0, pass ? "PASS" : "FAIL");
    }
    ::printf("%s (%d failure%s)\n", failures ? "FAILED" : "ALL PASS", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
