// Packed 2/4/8-bit weight helpers, prepended by kernels.mm to the quantized and MPP kernel libraries.
constant uint WEIGHT_BITS [[function_constant(0)]];
constant uint WEIGHT_GROUP [[function_constant(1)]];
constant bool CALIBRATE_OUTPUT [[function_constant(2)]];
constant bool SCALE_F16 [[function_constant(3)]];

inline float load_packed_scale(device const uchar* scales, ulong index) {
    return load_scale(scales, SCALE_F16, index);
}

// Dequantizes weight (column, channel) from signed WEIGHT_BITS codes with one scale per WEIGHT_GROUP channels.
inline float unpack_weight(device const uchar* weights, device const uchar* scales, uint column, uint channel,
                           constant PackedGeometry& geometry) {
    const uint per_byte = 8 / WEIGHT_BITS;
    const uint raw = (weights[ulong(column) * (geometry.width / per_byte) + channel / per_byte] >>
                      ((channel % per_byte) * WEIGHT_BITS)) &
                     ((1u << WEIGHT_BITS) - 1);
    const uint sign = 1u << (WEIGHT_BITS - 1);
    const int value = int(raw ^ sign) - int(sign);
    return float(value) * load_packed_scale(scales, ulong(column) * (geometry.width / WEIGHT_GROUP) + channel / WEIGHT_GROUP);
}
