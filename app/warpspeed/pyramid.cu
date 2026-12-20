// A second physical image scale. Preserve one full-resolution geometry contribution.

// Average a 2 by 2 block, rounding the byte-valued target to the nearest integer.
extern "C" __global__ void reduce_pairs(const float4* full, const unsigned char* photo, int width,
                                        int height, float4* low, unsigned char* lowPhoto) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int halfWidth = width / 2, halfHeight = height / 2;
    if (index >= halfWidth * halfHeight)
        return;
    int origin = (index / halfWidth) * 2 * width + (index % halfWidth) * 2;
    Vec3 sum = vec3(0, 0, 0);
    int r = 0, g = 0, b = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int pixel = origin + (j % 2) + (j / 2) * width;
        sum = sum + xyz(full[pixel]);
        r += photo[3 * pixel];
        g += photo[3 * pixel + 1];
        b += photo[3 * pixel + 2];
    }
    low[index] = make_float4(sum.x * .25f, sum.y * .25f, sum.z * .25f, 0.f);
    lowPhoto[3 * index] = (r + 2) / 4;
    lowPhoto[3 * index + 1] = (g + 2) / 4;
    lowPhoto[3 * index + 2] = (b + 2) / 4;
}
