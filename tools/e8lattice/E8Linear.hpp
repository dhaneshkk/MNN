//
//  E8Linear.hpp
//  MNN
//
//  Prototype: Linear layer with E8 lattice-codebook weights (1 / 1.5 / 2 bits per weight + fp16 block scales).
//  y = 0.5 * sum_g s[o,g] * sum_j cb[code[o,g,j]] . (H D x)[g,j]; codebook entries are stored in doubled coordinates.
//

#ifndef MNN_TOOLS_E8LINEAR_HPP
#define MNN_TOOLS_E8LINEAR_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

namespace MNN {
namespace E8 {

class E8Linear {
public:
    bool load(const char* path);
    // x: [batch, inDim], y: [batch, outDim]
    void forward(const float* x, float* y, int batch) const;

    int outDim() const { return mOut; }
    int inDim() const { return mIn; }
    int codeBits() const { return mK; }
    int block() const { return mBlock; }
    // packed codes + fp16 scales + signs; the shared codebook is reported separately
    size_t weightBytes() const { return mCodes.size() - 4 + mScales.size() * 2 + mSigns.size(); }
    size_t codebookBytes() const { return mCodebook.size(); }

private:
    uint32_t code(size_t n) const;
    void rotate(const float* x, float* xr) const;

    int mOut = 0;
    int mIn = 0;
    int mBlock = 0;
    int mK = 0;
    uint32_t mMask = 0;
    std::vector<int8_t> mCodebook; // [2^k, 8], doubled coordinates
    std::vector<int8_t> mSigns;    // [in], +-1
    std::vector<float> mScales;    // [out, in / block]
    std::vector<uint8_t> mCodes;   // LSB-first k-bit stream, 4 bytes of tail padding
};

void fwht(float* v, int n);
float halfToFloat(uint16_t h);

} // namespace E8
} // namespace MNN

#endif
