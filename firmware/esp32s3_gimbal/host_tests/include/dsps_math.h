#pragma once
static inline int dsps_mulc_f32(const float *in, float *out, int n, float value, int si, int so)
{
    for (int i = 0; i < n; ++i) out[i * so] = in[i * si] * value;
    return 0;
}
static inline int dsps_add_f32(const float *a, const float *b, float *out, int n, int sa, int sb, int so)
{
    for (int i = 0; i < n; ++i) out[i * so] = a[i * sa] + b[i * sb];
    return 0;
}
static inline int dsps_sub_f32(const float *a, const float *b, float *out, int n, int sa, int sb, int so)
{
    for (int i = 0; i < n; ++i) out[i * so] = a[i * sa] - b[i * sb];
    return 0;
}
