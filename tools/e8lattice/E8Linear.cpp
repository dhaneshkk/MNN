//
//  E8Linear.cpp
//  MNN
//

#include "E8Linear.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>

namespace MNN {
namespace E8 {

float halfToFloat(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t man = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            // subnormal: renormalise
            exp = 127 - 15 + 1;
            while ((man & 0x400) == 0) {
                man <<= 1;
                exp--;
            }
            man &= 0x3ff;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000 | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    ::memcpy(&f, &bits, 4);
    return f;
}

// In-place normalised Walsh-Hadamard transform (Sylvester order), n a power of two.
void fwht(float* v, int n) {
    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += h << 1) {
            for (int j = i; j < i + h; ++j) {
                float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    const float s = 1.0f / ::sqrtf((float)n);
    for (int i = 0; i < n; ++i) {
        v[i] *= s;
    }
}

static bool readAll(FILE* f, void* dst, size_t bytes) {
    return ::fread(dst, 1, bytes, f) == bytes;
}

bool E8Linear::load(const char* path) {
    FILE* f = ::fopen(path, "rb");
    if (f == nullptr) {
        return false;
    }
    char magic[4];
    int32_t hdr[5];
    bool ok = readAll(f, magic, 4) && ::memcmp(magic, "E8W1", 4) == 0 && readAll(f, hdr, sizeof(hdr));
    if (ok) {
        mOut = hdr[0];
        mIn = hdr[1];
        mBlock = hdr[2];
        mK = hdr[3];
        ok = (hdr[4] == (1 << mK)) && mK >= 8 && mK <= 16 && mBlock % 8 == 0 && mIn % mBlock == 0 &&
             (mBlock & (mBlock - 1)) == 0;
    }
    if (ok) {
        mMask = (1u << mK) - 1;
        const size_t nCodes = (size_t)mOut * mIn / 8;
        mCodebook.resize((size_t)hdr[4] * 8);
        mSigns.resize(mIn);
        std::vector<uint16_t> s16((size_t)mOut * (mIn / mBlock));
        mCodes.resize((nCodes * mK + 7) / 8 + 4);
        ok = readAll(f, mCodebook.data(), mCodebook.size()) && readAll(f, mSigns.data(), mSigns.size()) &&
             readAll(f, s16.data(), s16.size() * 2) && readAll(f, mCodes.data(), mCodes.size());
        mScales.resize(s16.size());
        for (size_t i = 0; i < s16.size(); ++i) {
            mScales[i] = halfToFloat(s16[i]);
        }
    }
    ::fclose(f);
    return ok;
}

inline uint32_t E8Linear::code(size_t n) const {
    const size_t bit = n * (size_t)mK;
    uint32_t w;
    ::memcpy(&w, mCodes.data() + (bit >> 3), 4); // k <= 16 and bit & 7 <= 7, so one 32-bit load always covers it
    return (w >> (bit & 7)) & mMask;
}

void E8Linear::rotate(const float* x, float* xr) const {
    for (int i = 0; i < mIn; ++i) {
        xr[i] = x[i] * (float)mSigns[i];
    }
    for (int i = 0; i < mIn; i += mBlock) {
        fwht(xr + i, mBlock);
    }
}

void E8Linear::forward(const float* x, float* y, int batch) const {
    const int nb = mIn / mBlock;
    const int vecPerBlock = mBlock / 8;
    std::vector<float> xr((size_t)batch * mIn);
    for (int b = 0; b < batch; ++b) {
        rotate(x + (size_t)b * mIn, xr.data() + (size_t)b * mIn);
    }
    std::vector<float> acc(batch), blockAcc(batch);
    for (int o = 0; o < mOut; ++o) {
        for (int b = 0; b < batch; ++b) {
            acc[b] = 0.0f;
        }
        size_t n = (size_t)o * (mIn / 8);
        for (int g = 0; g < nb; ++g) {
            for (int b = 0; b < batch; ++b) {
                blockAcc[b] = 0.0f;
            }
            for (int j = 0; j < vecPerBlock; ++j, ++n) {
                // decode once, reuse across the batch
                const int8_t* c = mCodebook.data() + (size_t)code(n) * 8;
                float cf[8];
                for (int t = 0; t < 8; ++t) {
                    cf[t] = (float)c[t];
                }
                const size_t off = (size_t)g * mBlock + (size_t)j * 8;
                for (int b = 0; b < batch; ++b) {
                    const float* xv = xr.data() + (size_t)b * mIn + off;
                    float d = 0.0f;
                    for (int t = 0; t < 8; ++t) {
                        d += cf[t] * xv[t];
                    }
                    blockAcc[b] += d;
                }
            }
            const float s = mScales[(size_t)o * nb + g];
            for (int b = 0; b < batch; ++b) {
                acc[b] += blockAcc[b] * s;
            }
        }
        for (int b = 0; b < batch; ++b) {
            y[(size_t)b * mOut + o] = 0.5f * acc[b];
        }
    }
}

} // namespace E8
} // namespace MNN
