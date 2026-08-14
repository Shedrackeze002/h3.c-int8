#include "h3_weights.h"
#include "h3_f16_conv.h"
#include "h3_hadamard.h"

#include <dirent.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct h3_weight_store {
    h3_st_header *headers;
    size_t count;
};

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static int safetensors_name(const char *name) {
    static const char suffix[] = ".safetensors";
    size_t length = strlen(name);
    return length > sizeof(suffix) - 1 &&
           strcmp(name + length - (sizeof(suffix) - 1), suffix) == 0;
}

static int compare_paths(const void *left, const void *right) {
    const char *const *a = left;
    const char *const *b = right;
    return strcmp(*a, *b);
}

static void free_paths(char **paths, size_t count) {
    if (!paths) return;
    for (size_t index = 0; index < count; index++) free(paths[index]);
    free(paths);
}

h3_weight_store *h3_weight_store_open(const char *directory,
                                      char *error, size_t error_size) {
    if (!directory || !*directory) {
        fail(error, error_size, "weight directory is required");
        return NULL;
    }
    DIR *stream = opendir(directory);
    if (!stream) {
        fail(error, error_size, "cannot open weight directory: %s", directory);
        return NULL;
    }
    char **paths = NULL;
    size_t count = 0;
    size_t capacity = 0;
    struct dirent *entry;
    while ((entry = readdir(stream)) != NULL) {
        if (!safetensors_name(entry->d_name)) continue;
        if (count == capacity) {
            size_t next = capacity ? capacity * 2 : 8;
            char **grown = realloc(paths, next * sizeof(*grown));
            if (!grown) {
                fail(error, error_size, "out of memory listing weight shards");
                closedir(stream);
                free_paths(paths, count);
                return NULL;
            }
            paths = grown;
            capacity = next;
        }
        size_t length = strlen(directory) + strlen(entry->d_name) + 2;
        paths[count] = malloc(length);
        if (!paths[count]) {
            fail(error, error_size, "out of memory resolving a weight shard");
            closedir(stream);
            free_paths(paths, count);
            return NULL;
        }
        snprintf(paths[count], length, "%s/%s", directory, entry->d_name);
        count++;
    }
    closedir(stream);
    if (!count) {
        fail(error, error_size, "no safetensors shards in %s", directory);
        free(paths);
        return NULL;
    }
    qsort(paths, count, sizeof(*paths), compare_paths);
    h3_weight_store *store = calloc(1, sizeof(*store));
    if (!store) {
        fail(error, error_size, "out of memory creating weight store");
        free_paths(paths, count);
        return NULL;
    }
    store->headers = calloc(count, sizeof(*store->headers));
    if (!store->headers) {
        fail(error, error_size, "out of memory allocating weight headers");
        free(store);
        free_paths(paths, count);
        return NULL;
    }
    store->count = count;
    for (size_t index = 0; index < count; index++) {
        char detail[384];
        if (!h3_st_read_header(paths[index], &store->headers[index], detail,
                               sizeof(detail))) {
            fail(error, error_size, "%s", detail);
            free_paths(paths, count);
            h3_weight_store_free(store);
            return NULL;
        }
    }
    free_paths(paths, count);
    return store;
}

void h3_weight_store_free(h3_weight_store *store) {
    if (!store) return;
    for (size_t index = 0; index < store->count; index++) {
        h3_st_free_header(&store->headers[index]);
    }
    free(store->headers);
    free(store);
}

size_t h3_weight_store_shards(const h3_weight_store *store) {
    return store ? store->count : 0;
}

const h3_st_tensor *h3_weight_find(const h3_weight_store *store,
                                   const char *name,
                                   const h3_st_header **header) {
    if (header) *header = NULL;
    if (!store || !name) return NULL;
    for (size_t index = 0; index < store->count; index++) {
        const h3_st_tensor *tensor = h3_st_find(&store->headers[index], name);
        if (tensor) {
            if (header) *header = &store->headers[index];
            return tensor;
        }
    }
    return NULL;
}

static h3_gpu_tensor *load_tensor(const h3_weight_store *store, h3_gpu *gpu,
                                  const char *name, int ndim,
                                  const uint64_t *shape, h3_dtype dtype,
                                  char *error, size_t error_size) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(store, name, &header);
    if (!tensor) {
        fail(error, error_size, "required weight is absent: %s", name);
        return NULL;
    }
    if (tensor->dtype != dtype || tensor->ndim != ndim) {
        fail(error, error_size, "weight %s has dtype/rank %s/%d, expected %s/%d",
             name, h3_dtype_name(tensor->dtype), tensor->ndim,
             h3_dtype_name(dtype), ndim);
        return NULL;
    }
    uint64_t elements = 1;
    for (int dimension = 0; dimension < ndim; dimension++) {
        if (tensor->shape[dimension] != shape[dimension]) {
            fail(error, error_size, "weight %s shape mismatch at dimension %d",
                 name, dimension);
            return NULL;
        }
        if (shape[dimension] && elements > UINT64_MAX / shape[dimension]) {
            fail(error, error_size, "weight %s shape overflows", name);
            return NULL;
        }
        elements *= shape[dimension];
    }
    if (elements > SIZE_MAX) {
        fail(error, error_size, "weight %s is too large for this process", name);
        return NULL;
    }
    h3_gpu_tensor *result = dtype == H3_DTYPE_BF16 ?
        h3_gpu_tensor_load_bf16(gpu, header->path, tensor->file_offset,
                                (size_t)elements) :
        h3_gpu_tensor_load_f32(gpu, header->path, tensor->file_offset,
                               (size_t)elements);
    if (!result) {
        fail(error, error_size, "cannot load %s: %s", name, h3_gpu_error(gpu));
    }
    return result;
}

h3_gpu_tensor *h3_weight_load_bf16(const h3_weight_store *store, h3_gpu *gpu,
                                   const char *name, int ndim,
                                   const uint64_t *shape,
                                   char *error, size_t error_size) {
    return load_tensor(store, gpu, name, ndim, shape, H3_DTYPE_BF16,
                       error, error_size);
}

h3_gpu_tensor *h3_weight_load_f32(const h3_weight_store *store, h3_gpu *gpu,
                                  const char *name, int ndim,
                                  const uint64_t *shape,
                                  char *error, size_t error_size) {
    return load_tensor(store, gpu, name, ndim, shape, H3_DTYPE_F32,
                       error, error_size);
}

/* Re-interleave QKV weights from standard [Q,K,V] layout to
 * head-interleaved [h0_Q, h0_K, h0_V, h1_Q, h1_K, h1_V, ...] layout.
 * This is what h3.c's attention kernels expect.
 *
 * standard_row = qkv * (HEADS * HEAD_DIM) + head * HEAD_DIM + i
 * interleaved_row = head * (3 * HEAD_DIM) + qkv * HEAD_DIM + i
 *
 * Works on both BF16 (in-place row swap) and as a mapping for int8.
 * For BF16: bf16_out[interleaved_row] = bf16_in[standard_row]
 */
void h3_reorder_qkv_bf16(uint16_t *data, uint32_t rows, uint32_t cols) {
    const uint32_t HEADS = 56;
    const uint32_t HEAD_DIM = 128;
    const uint32_t QKV_ROWS = HEADS * HEAD_DIM; /* 7168 per Q/K/V */
    
    /* Create permutation and apply in-place using a temp buffer */
    uint16_t *temp = (uint16_t *)malloc((size_t)rows * cols * sizeof(uint16_t));
    if (!temp) return;
    
    for (uint32_t head = 0; head < HEADS; head++) {
        for (uint32_t qkv = 0; qkv < 3; qkv++) {
            uint32_t std_row = qkv * QKV_ROWS + head * HEAD_DIM;
            uint32_t inter_row = head * (3 * HEAD_DIM) + qkv * HEAD_DIM;
            memcpy(temp + (size_t)inter_row * cols,
                   data + (size_t)std_row * cols,
                   (size_t)HEAD_DIM * cols * sizeof(uint16_t));
        }
    }
    memcpy(data, temp, (size_t)rows * cols * sizeof(uint16_t));
    free(temp);
}

/* Re-interleave int8 QKV weights + F32 scales from standard to head-interleaved.
 * Both the int8 weight tensor and the F32 scale tensor need reordering. */
void h3_reorder_qkv_int8(int8_t *w_data, float *s_data, uint32_t rows, uint32_t cols) {
    const uint32_t HEADS = 56;
    const uint32_t HEAD_DIM = 128;
    const uint32_t QKV_ROWS = HEADS * HEAD_DIM;

    /* WHY: allocate both temp buffers BEFORE mutating either output buffer.
     * If we reorder weights first and then fail to allocate the scale temp,
     * the weights would be reordered but scales would remain in original
     * order, corrupting dequantization (weight row N would pair with the
     * wrong scale row M). Allocating both upfront ensures that if either
     * allocation fails, nothing has been mutated yet. */
    int8_t *w_temp = (int8_t *)malloc((size_t)rows * cols);
    if (!w_temp) return;
    float *s_temp = (float *)malloc((size_t)rows * sizeof(float));
    if (!s_temp) {
        free(w_temp);
        return;
    }

    /* Reorder int8 weights into temp, then copy back */
    for (uint32_t head = 0; head < HEADS; head++) {
        for (uint32_t qkv = 0; qkv < 3; qkv++) {
            uint32_t std_row = qkv * QKV_ROWS + head * HEAD_DIM;
            uint32_t inter_row = head * (3 * HEAD_DIM) + qkv * HEAD_DIM;
            memcpy(w_temp + (size_t)inter_row * cols,
                   w_data + (size_t)std_row * cols,
                   (size_t)HEAD_DIM * cols);
        }
    }
    memcpy(w_data, w_temp, (size_t)rows * cols);
    free(w_temp);

    /* Reorder scales (1 per row) into temp, then copy back */
    for (uint32_t head = 0; head < HEADS; head++) {
        for (uint32_t qkv = 0; qkv < 3; qkv++) {
            uint32_t std_row = qkv * QKV_ROWS + head * HEAD_DIM;
            uint32_t inter_row = head * (3 * HEAD_DIM) + qkv * HEAD_DIM;
            for (uint32_t i = 0; i < HEAD_DIM; i++) {
                s_temp[inter_row + i] = s_data[std_row + i];
            }
        }
    }
    memcpy(s_data, s_temp, (size_t)rows * sizeof(float));
    free(s_temp);
}

/* Load a BF16 tensor and reorder QKV rows from standard [Q,K,V] to
 * head-interleaved [h0_Q,h0_K,h0_V,...] layout.
 * Only reorders if the checkpoint uses standard QKV layout: the ComfyUI
 * pruned format (adaln_t_table present) or a single-file Comfy-Org checkpoint.
 * MiniMaxAI multi-shard checkpoints are already interleaved. */
h3_gpu_tensor *h3_weight_load_bf16_qkv(const h3_weight_store *store, h3_gpu *gpu,
                                       const char *name, uint32_t rows, uint32_t cols,
                                       char *error, size_t error_size) {
    /* If checkpoint already has head-interleaved QKV, load normally.
     * WHY: the reorder decision is based on checkpoint FORMAT (detected via
     * adaln_t_table presence and shard count), not raw file count alone.
     * This prevents gray noise when multiple ComfyUI .safetensors files
     * coexist in the same directory (int8 + BF16 cache). */
    if (!h3_weight_store_needs_qkv_reorder(store)) {
        uint64_t shape[2] = {rows, cols};
        return h3_weight_load_bf16(store, gpu, name, 2, shape, error, error_size);
    }
    
    /* Single-file (Comfy-Org): load to host, reorder, upload */
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(store, name, &header);
    if (!tensor) {
        fail(error, error_size, "QKV weight not found: %s", name);
        return NULL;
    }

    /* WHY: validate dtype, rank, and shape before reading raw bytes.
     * A mismatched tensor (wrong dtype, wrong rank, or wrong shape) could
     * cause out-of-bounds reads during the reorder step. This mirrors the
     * validation that load_tensor() does for the standard BF16/F32 path. */
    if (tensor->dtype != H3_DTYPE_BF16) {
        fail(error, error_size, "QKV weight %s has dtype %s, expected BF16",
             name, h3_dtype_name(tensor->dtype));
        return NULL;
    }
    if (tensor->ndim != 2) {
        fail(error, error_size, "QKV weight %s has rank %d, expected 2",
             name, tensor->ndim);
        return NULL;
    }
    if (tensor->shape[0] != rows || tensor->shape[1] != cols) {
        fail(error, error_size, "QKV weight %s shape mismatch: got [%llu,%llu], expected [%u,%u]",
             name,
             (unsigned long long)tensor->shape[0],
             (unsigned long long)tensor->shape[1],
             rows, cols);
        return NULL;
    }
    
    size_t total = (size_t)rows * cols;
    size_t bytes = total * sizeof(uint16_t);
    uint16_t *host = (uint16_t *)malloc(bytes);
    if (!host) {
        fail(error, error_size, "OOM loading QKV BF16");
        return NULL;
    }
    
    if (!h3_st_read_data(header, tensor, host, bytes, error, error_size)) {
        free(host);
        return NULL;
    }
    
    /* Reorder from standard to head-interleaved */
    h3_reorder_qkv_bf16(host, rows, cols);
    
    /* Upload to GPU */
    h3_gpu_tensor *result = h3_gpu_tensor_from_bf16(gpu, host, total);
    free(host);
    if (!result) {
        fail(error, error_size, "cannot upload reordered QKV: %s", h3_gpu_error(gpu));
        return NULL;
    }
    return result;
}

/* Load int8 ConvRot weights, de-rotate, reorder QKV if needed, return as BF16.
 * This handles:
 * 1. Dequantize int8 + F32 scales → F32
 * 2. De-rotate ConvRot Hadamard → original weight values
 * 3. If QKV tensor: reorder from standard [Q,K,V] to head-interleaved
 * 4. Convert F32 → BF16 and upload to GPU
 * The caller places the BF16 tensor in block->qkv/out/fc1/fc2 and
 * h3.c's existing quantize_block_* functions convert it to int8 on GPU. */
h3_gpu_tensor *h3_weight_load_int8_derotated_as_bf16(
    const h3_weight_store *store, h3_gpu *gpu,
    const char *weight_name, const char *scale_name,
    uint32_t rows, uint32_t cols,
    char *error, size_t error_size) {

    const h3_st_header *w_header = NULL;
    const h3_st_tensor *w_tensor = h3_weight_find(store, weight_name, &w_header);
    if (!w_tensor) { fail(error, error_size, "int8 weight not found: %s", weight_name); return NULL; }

    const h3_st_header *s_header = NULL;
    const h3_st_tensor *s_tensor = h3_weight_find(store, scale_name, &s_header);
    if (!s_tensor) { fail(error, error_size, "scales not found: %s", scale_name); return NULL; }

    size_t total_elements = (size_t)rows * cols;
    size_t w_bytes = total_elements * sizeof(int8_t);
    size_t s_bytes = (size_t)rows * sizeof(float);

    int8_t *i8_host = (int8_t *)malloc(w_bytes);
    if (!i8_host) { fail(error, error_size, "OOM reading int8"); return NULL; }
    if (!h3_st_read_data(w_header, w_tensor, i8_host, w_bytes, error, error_size)) { free(i8_host); return NULL; }

    float *scales_host = (float *)malloc(s_bytes);
    if (!scales_host) { free(i8_host); return NULL; }
    if (!h3_st_read_data(s_header, s_tensor, scales_host, s_bytes, error, error_size)) { free(i8_host); free(scales_host); return NULL; }

    /* Dequantize: w_f32[r,c] = i8[r,c] * scales[r] */
    float *w_f32 = (float *)malloc(total_elements * sizeof(float));
    if (!w_f32) { free(i8_host); free(scales_host); return NULL; }
    for (uint32_t r = 0; r < rows; r++) {
        float scale = scales_host[r];
        const int8_t *src = i8_host + (size_t)r * cols;
        float *dst = w_f32 + (size_t)r * cols;
        for (uint32_t c = 0; c < cols; c++)
            dst[c] = (float)src[c] * scale;
    }
    free(scales_host);
    free(i8_host);

    /* De-rotate ConvRot Hadamard */
    float *H = build_hadamard(CONVROT_GROUPSIZE);
    if (!H) { free(w_f32); fail(error, error_size, "cannot build Hadamard"); return NULL; }
    /* WHY: derotate_weights_f32 returns 0 if cols is not a multiple of
     * group_size or if its temp buffer allocation fails. In either case the
     * weights are NOT de-rotated, so uploading them would produce silently
     * incorrect output. Abort instead of continuing. */
    if (!derotate_weights_f32(w_f32, (int)rows, (int)cols, CONVROT_GROUPSIZE, H)) {
        free(H);
        free(w_f32);
        fail(error, error_size,
             "derotation failed for %s (cols %u not divisible by group size %d, or temp alloc failed)",
             weight_name, cols, CONVROT_GROUPSIZE);
        return NULL;
    }
    free(H);

    /* Convert F32 → BF16 */
    uint16_t *w_bf16 = (uint16_t *)malloc(total_elements * sizeof(uint16_t));
    if (!w_bf16) { free(w_f32); return NULL; }
    for (size_t i = 0; i < total_elements; i++)
        w_bf16[i] = h3_f32_to_bf16(w_f32[i]);
    free(w_f32);

    /* If this is a QKV tensor (rows == 21504 = 56*3*128), reorder from
     * standard [Q,K,V] to head-interleaved [h0_Q,h0_K,h0_V,...].
     * WHY: use format-based detection instead of raw shard count so the
     * reorder is not skipped when both int8 and BF16 cache files coexist. */
    if (rows == 21504 && h3_weight_store_needs_qkv_reorder(store)) {
        h3_reorder_qkv_bf16(w_bf16, rows, cols);
    }

    h3_gpu_tensor *result = h3_gpu_tensor_from_bf16(gpu, w_bf16, total_elements);
    free(w_bf16);
    if (!result) { fail(error, error_size, "cannot upload BF16: %s", h3_gpu_error(gpu)); return NULL; }
    return result;
}

/* Check if a tensor exists in the weight store */
int h3_weight_store_has_tensor(const h3_weight_store *store, const char *name) {
    const h3_st_header *header = NULL;
    return h3_weight_find(store, name, &header) != NULL;
}

/* Check if a tensor has int8 dtype */
int h3_weight_store_is_int8(const h3_weight_store *store, const char *name) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(store, name, &header);
    return tensor && tensor->dtype == H3_DTYPE_I8;
}

/* Determine whether QKV weights need standard-to-head-interleaved reordering.
 *
 * The old code used file count as a proxy: 1 file = Comfy-Org (reorder),
 * >1 files = MiniMaxAI (already interleaved, skip). This silently broke when
 * both the int8 checkpoint and its BF16 derot cache sat in the same directory
 * (2 files, both standard layout, reorder skipped, gray noise output).
 *
 * The correct signal is the checkpoint FORMAT, not the file count:
 * - adaln_t_table exists in ComfyUI pruned checkpoints (int8 and BF16 cache).
 *   These always use standard [Q,K,V] layout and need reordering, regardless
 *   of how many .safetensors files are in the directory.
 * - adaln_t_table is absent in the MiniMaxAI original multi-shard checkpoint,
 *   which uses head-interleaved QKV and does NOT need reordering.
 * - adaln_t_table is also absent in the Comfy-Org BF16 single-file checkpoint,
 *   which uses standard layout and DOES need reordering. We distinguish this
 *   from MiniMaxAI by checking the shard count: single file without adaln_t_table
 *   is Comfy-Org BF16 (reorder), multi-file without adaln_t_table is MiniMaxAI
 *   (skip). */
int h3_weight_store_needs_qkv_reorder(const h3_weight_store *store) {
    /* WHY: adaln_t_table is the reliable marker for ComfyUI pruned format.
     * Both the int8 checkpoint and the BF16 derot cache contain it, and both
     * use standard QKV layout that requires reordering. Checking this first
     * means the reorder decision is correct even when multiple .safetensors
     * files coexist in the same directory. */
    if (h3_weight_store_has_tensor(store, "adaln_t_table")) {
        return 1;
    }

    /* WHY: no adaln_t_table means either MiniMaxAI (multi-shard, already
     * interleaved) or Comfy-Org BF16 (single file, standard layout).
     * The shard count distinguishes the two: multi-file = MiniMaxAI = skip,
     * single-file = Comfy-Org = reorder. */
    return h3_weight_store_shards(store) == 1 ? 1 : 0;
}

/* Load F16 tensor as BF16 (convert on CPU during load) */
h3_gpu_tensor *h3_weight_load_f16_as_bf16(const h3_weight_store *store, h3_gpu *gpu,
                                           const char *name, int ndim,
                                           const uint64_t *shape,
                                           char *error, size_t error_size) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(store, name, &header);
    if (!tensor) { fail(error, error_size, "F16 tensor not found: %s", name); return NULL; }
    
    size_t total = 1;
    for (int i = 0; i < ndim; i++) total *= shape[i];
    
    /* Read F16 data */
    size_t f16_bytes = total * sizeof(uint16_t);
    uint16_t *f16_host = (uint16_t *)malloc(f16_bytes);
    if (!f16_host) { fail(error, error_size, "OOM F16 load"); return NULL; }
    if (!h3_st_read_data(header, tensor, f16_host, f16_bytes, error, error_size)) {
        free(f16_host); return NULL;
    }
    
    /* Convert F16 → F32 → BF16 */
    uint16_t *bf16_host = (uint16_t *)malloc(total * sizeof(uint16_t));
    if (!bf16_host) { free(f16_host); return NULL; }
    for (size_t i = 0; i < total; i++) {
        float f = h3_f16_to_f32(f16_host[i]);
        bf16_host[i] = h3_f32_to_bf16(f);
    }
    free(f16_host);
    
    h3_gpu_tensor *result = h3_gpu_tensor_from_bf16(gpu, bf16_host, total);
    free(bf16_host);
    if (!result) { fail(error, error_size, "cannot upload F16→BF16: %s", h3_gpu_error(gpu)); return NULL; }
    return result;
}

/* Phase 1.5b: GPU-side de-rotation.
 * Upload int8 + scales + Hadamard to GPU, dispatch de-rotation kernel,
 * get BF16 output. QKV reordering handled by h3.c's existing BF16 path
 * (h3_weight_load_bf16_qkv detects checkpoint format via adaln_t_table
 * and shard count, so it reorders correctly even with multiple files). */
h3_gpu_tensor *h3_weight_load_int8_gpu_derotated(
    const h3_weight_store *store, h3_gpu *gpu,
    const char *weight_name, const char *scale_name,
    uint32_t rows, uint32_t cols,
    h3_gpu_tensor *hadamard_gpu,
    char *error, size_t error_size) {

    const h3_st_header *w_hdr = NULL;
    const h3_st_tensor *w_t = h3_weight_find(store, weight_name, &w_hdr);
    if (!w_t) { fail(error, error_size, "int8 weight not found: %s", weight_name); return NULL; }

    const h3_st_header *s_hdr = NULL;
    const h3_st_tensor *s_t = h3_weight_find(store, scale_name, &s_hdr);
    if (!s_t) { fail(error, error_size, "scales not found: %s", scale_name); return NULL; }

    /* WHY: validate dtype, rank, and shape of both tensors before reading.
     * A wrong dtype or shape would cause out-of-bounds reads or corrupt
     * dequantization. Weight must be I8 rank 2 [rows, cols]; scales must
     * be F32 with exactly 'rows' elements (element count is checked, any
     * rank/shape with that many elements is accepted). */
    if (w_t->dtype != H3_DTYPE_I8) {
        fail(error, error_size, "int8 weight %s has dtype %s, expected I8",
             weight_name, h3_dtype_name(w_t->dtype));
        return NULL;
    }
    if (w_t->ndim != 2 || w_t->shape[0] != rows || w_t->shape[1] != cols) {
        fail(error, error_size, "int8 weight %s shape mismatch: got rank %d [%llu,%llu], expected 2 [%u,%u]",
             weight_name, w_t->ndim,
             (unsigned long long)w_t->shape[0],
             (unsigned long long)w_t->shape[1],
             rows, cols);
        return NULL;
    }
    if (s_t->dtype != H3_DTYPE_F32) {
        fail(error, error_size, "scales %s has dtype %s, expected F32",
             scale_name, h3_dtype_name(s_t->dtype));
        return NULL;
    }
    if (h3_st_tensor_elements(s_t) != (uint64_t)rows) {
        fail(error, error_size, "scales %s has %llu elements, expected %u",
             scale_name,
             (unsigned long long)h3_st_tensor_elements(s_t),
             rows);
        return NULL;
    }

    size_t total = (size_t)rows * cols;
    size_t w_bytes = total;
    size_t s_bytes = rows * sizeof(float);

    /* Read int8 weights to host, upload to GPU */
    int8_t *i8_host = (int8_t *)malloc(w_bytes);
    if (!i8_host) { fail(error, error_size, "OOM int8 read"); return NULL; }
    if (!h3_st_read_data(w_hdr, w_t, i8_host, w_bytes, error, error_size)) { free(i8_host); return NULL; }

    h3_gpu_tensor *i8_gpu = h3_gpu_tensor_from_i8(gpu, i8_host, total);
    free(i8_host);

    /* WHY: h3_gpu_tensor_from_i8 can fail (GPU buffer allocation). If it
     * returns NULL, we must not continue, because the downstream code
     * dereferences TENSOR(int8_weights).buffer which would crash. */
    if (!i8_gpu) {
        fail(error, error_size, "cannot upload int8 weights: %s", h3_gpu_error(gpu));
        return NULL;
    }

    /* Read scales to host, upload to GPU */
    float *s_host = (float *)malloc(s_bytes);
    if (!s_host) { h3_gpu_tensor_free(i8_gpu); fail(error, error_size, "OOM scales read"); return NULL; }
    if (!h3_st_read_data(s_hdr, s_t, s_host, s_bytes, error, error_size)) { free(s_host); h3_gpu_tensor_free(i8_gpu); return NULL; }

    h3_gpu_tensor *s_gpu = h3_gpu_tensor_from_f32(gpu, s_host, rows);
    free(s_host);
    if (!s_gpu) { h3_gpu_tensor_free(i8_gpu); fail(error, error_size, "cannot upload scales"); return NULL; }

    /* Allocate output BF16 tensor */
    h3_gpu_tensor *out_gpu = h3_gpu_tensor_new_bf16(gpu, total);
    if (!out_gpu) { h3_gpu_tensor_free(i8_gpu); h3_gpu_tensor_free(s_gpu); fail(error, error_size, "OOM output"); return NULL; }

    /* Dispatch de-rotation kernel */
    if (!h3_gpu_begin(gpu) ||
        !h3_gpu_derotate_int8_convrot(gpu, i8_gpu, s_gpu, hadamard_gpu, out_gpu,
                                       rows, cols, CONVROT_GROUPSIZE) ||
        !h3_gpu_submit(gpu)) {
        h3_gpu_tensor_free(i8_gpu); h3_gpu_tensor_free(s_gpu); h3_gpu_tensor_free(out_gpu);
        fail(error, error_size, "GPU de-rotation failed: %s", h3_gpu_error(gpu));
        return NULL;
    }

    h3_gpu_tensor_free(i8_gpu);
    h3_gpu_tensor_free(s_gpu);
    /* If QKV tensor (rows == 21504 = 56*3*128), reorder from standard to
     * head-interleaved layout. Read BF16 back, reorder, re-upload.
     * WHY: use format-based detection instead of raw shard count so the
     * reorder is not skipped when both int8 and BF16 cache files coexist. */
    if (rows == 21504 && h3_weight_store_needs_qkv_reorder(store)) {
        uint16_t *bf16_host = (uint16_t *)malloc(total * sizeof(uint16_t));
        if (!bf16_host) { h3_gpu_tensor_free(out_gpu); fail(error, error_size, "OOM QKV reorder"); return NULL; }
        /* Wait for GPU to finish, then read back */
        /* The submit already waited, so we can read directly */
        /* h3_gpu_tensor_read_bf16 expects BF16 dtype */
        if (!h3_gpu_tensor_read_bf16(out_gpu, bf16_host, total)) {
            free(bf16_host); h3_gpu_tensor_free(out_gpu);
            fail(error, error_size, "cannot read back QKV for reorder"); return NULL;
        }
        h3_gpu_tensor_free(out_gpu);
        h3_reorder_qkv_bf16(bf16_host, rows, cols);
        out_gpu = h3_gpu_tensor_from_bf16(gpu, bf16_host, total);
        free(bf16_host);
        if (!out_gpu) { fail(error, error_size, "cannot re-upload QKV"); return NULL; }
    }

    return out_gpu;
}
