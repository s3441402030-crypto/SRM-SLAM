#ifndef YOLO_MASK_DECODE_H
#define YOLO_MASK_DECODE_H
#include <algorithm>
#include <cmath>
#include <cstddef>

// Same per-pixel channel accumulation order as the original decoder, but
// traverse contiguous prototype planes. No GEMM reassociation or fast-math.
inline void YoloDecodeMaskProbabilities(float* output, const float* prototypes,
                                        const float* coefficients,
                                        int channels, std::size_t pixels) {
    std::fill(output,output+pixels,0.0f);
    for(int channel=0;channel<channels;++channel) {
        const float coefficient=coefficients[channel];
        const float* plane=prototypes+std::size_t(channel)*pixels;
        for(std::size_t pixel=0;pixel<pixels;++pixel)
            output[pixel] += coefficient*plane[pixel];
    }
    for(std::size_t pixel=0;pixel<pixels;++pixel)
        output[pixel]=1.0f/(1.0f+std::exp(-output[pixel]));
}
#endif
