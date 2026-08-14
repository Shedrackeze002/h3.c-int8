#ifndef H3_HADAMARD_H
#define H3_HADAMARD_H

#include <stdlib.h>
#include <math.h>
#include <string.h>

#define CONVROT_GROUPSIZE 256

static float *build_hadamard(int n) {
    if (n != 4 && n != 16 && n != 64 && n != 256) return NULL;
    float *H = (float *)malloc((size_t)n * n * sizeof(float));
    if (!H) return NULL;
    static const float h4[16] = {
        1, 1, 1,-1, 1, 1,-1, 1, 1,-1, 1, 1, -1, 1, 1, 1
    };
    int size = 4;
    for (int i = 0; i < 16; i++) H[i] = h4[i];
    while (size < n) {
        float *next = (float *)malloc((size_t)size * 4 * size * 4 * sizeof(float));
        if (!next) { free(H); return NULL; }
        for (int i = 0; i < size; i++) {
            for (int j = 0; j < size; j++) {
                float v = H[i * size + j];
                for (int bi = 0; bi < 4; bi++) {
                    for (int bj = 0; bj < 4; bj++) {
                        next[(i * 4 + bi) * (size * 4) + (j * 4 + bj)] = v * h4[bi * 4 + bj];
                    }
                }
            }
        }
        free(H);
        H = next;
        size *= 4;
    }
    float scale = 1.0f / sqrtf((float)n);
    for (int i = 0; i < n * n; i++) H[i] *= scale;
    return H;
}

/* Returns 1 on success, 0 on failure. When cols is not an exact multiple
 * of group_size, or when the temp buffer cannot be allocated, the function
 * returns 0 so the caller can abort instead of silently uploading corrupt
 * (un-de-rotated) weights. */
static int derotate_weights_f32(float *weights, int rows, int cols,
                                 int group_size, const float *H) {
    /* WHY: if cols is not an exact multiple of group_size, the tail columns
     * would be silently skipped by the integer division below, leaving them
     * un-de-rotated and corrupting the output. Fail early instead. */
    if (cols % group_size != 0) return 0;
    float *temp = (float *)malloc((size_t)group_size * sizeof(float));
    if (!temp) return 0;
    /* WHY: compute n_groups once before the row loop to avoid recomputing
     * the same division on every row iteration. */
    int n_groups = cols / group_size;
    for (int r = 0; r < rows; r++) {
        float *row = weights + (size_t)r * cols;
        for (int g = 0; g < n_groups; g++) {
            float *group = row + g * group_size;
            for (int j = 0; j < group_size; j++) {
                float sum = 0.0f;
                for (int i = 0; i < group_size; i++)
                    sum += group[i] * H[i * group_size + j];
                temp[j] = sum;
            }
            memcpy(group, temp, (size_t)group_size * sizeof(float));
        }
    }
    free(temp);
    return 1;
}

#endif