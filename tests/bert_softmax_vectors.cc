#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include "tensorflow/lite/kernels/internal/common.h"
int main() {
    std::mt19937 random(42);
    for (unsigned i=0;i<8192;++i) {
        int32_t sum = i<128 ? static_cast<int32_t>((i+1)*524288) : random()%67108864 + 524288;
        int bits;
        int32_t scale=tflite::GetReciprocal(sum,12,&bits);
        int32_t exp= i%4==0 ? 0x7fffffff : static_cast<int32_t>(random()&0x7fffffffu);
        int32_t high=gemmlowp::SaturatingRoundingDoublingHighMul(scale,exp);
        int32_t value=gemmlowp::RoundingDivideByPOT(high,bits+23);
        value=std::min(255,value);
        std::cout<<sum<<' '<<scale<<' '<<bits+23<<' '<<exp<<' '<<(value^128)<<'\n';
    }
}
