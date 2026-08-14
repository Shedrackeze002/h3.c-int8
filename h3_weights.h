#ifndef H3_WEIGHTS_H
#define H3_WEIGHTS_H

#include "h3_gpu.h"
#include "h3_safetensors.h"

#include <stddef.h>
#include <stdint.h>

typedef struct h3_weight_store h3_weight_store;

/* Open every safetensors header in a component directory without reading
 * tensor payloads. */
h3_weight_store *h3_weight_store_open(const char *directory,
                                      char *error, size_t error_size);
void h3_weight_store_free(h3_weight_store *store);
size_t h3_weight_store_shards(const h3_weight_store *store);

const h3_st_tensor *h3_weight_find(const h3_weight_store *store,
                                   const char *name,
                                   const h3_st_header **header);

/* Validate an exact BF16 shape, allocate a shared Metal buffer, and read the
 * payload directly into that buffer with no intermediate host allocation. */
h3_gpu_tensor *h3_weight_load_bf16(const h3_weight_store *store, h3_gpu *gpu,
                                   const char *name, int ndim,
                                   const uint64_t *shape,
                                   char *error, size_t error_size);
h3_gpu_tensor *h3_weight_load_f32(const h3_weight_store *store, h3_gpu *gpu,
                                  const char *name, int ndim,
                                  const uint64_t *shape,
                                  char *error, size_t error_size);

/* Re-interleave QKV weights from standard [Q,K,V] layout to
 * head-interleaved [h0_Q,h0_K,h0_V,...] layout that h3.c expects. */
void h3_reorder_qkv_bf16(uint16_t *data, uint32_t rows, uint32_t cols);
void h3_reorder_qkv_int8(int8_t *w_data, float *s_data, uint32_t rows, uint32_t cols);
h3_gpu_tensor *h3_weight_load_bf16_qkv(const h3_weight_store *store, h3_gpu *gpu,
                                        const char *name, uint32_t rows, uint32_t cols,
                                        char *error, size_t error_size);
h3_gpu_tensor *h3_weight_load_int8_derotated_as_bf16(
    const h3_weight_store *store, h3_gpu *gpu,
    const char *weight_name, const char *scale_name,
    uint32_t rows, uint32_t cols,
    char *error, size_t error_size);
int h3_weight_store_has_tensor(const h3_weight_store *store, const char *name);
int h3_weight_store_is_int8(const h3_weight_store *store, const char *name);

/* Determine whether QKV weights need head-interleaving reordering at load
 * time. Returns 1 if the checkpoint uses standard [Q,K,V] layout (reorder
 * needed), 0 if QKV is already head-interleaved (MiniMaxAI, no reorder).
 *
 * Previously this decision was based on raw file count (1 file = reorder,
 * >1 = skip). That broke when both the int8 checkpoint and its BF16 derot
 * cache were in the same directory: 2 files, both standard layout, but the
 * reorder was silently skipped, producing gray noise.
 *
 * The fix uses format detection instead of file count:
 * - adaln_t_table present (ComfyUI pruned int8, or BF16 derot cache):
 *   standard QKV layout, always reorder regardless of file count.
 * - adaln_t_table absent + multiple shards (MiniMaxAI original):
 *   QKV already head-interleaved, skip reorder.
 * - adaln_t_table absent + single file (Comfy-Org BF16):
 *   standard QKV layout, reorder. */
int h3_weight_store_needs_qkv_reorder(const h3_weight_store *store);
h3_gpu_tensor *h3_weight_load_f16_as_bf16(const h3_weight_store *store, h3_gpu *gpu,
                                           const char *name, int ndim,
                                           const uint64_t *shape,
                                           char *error, size_t error_size);
h3_gpu_tensor *h3_weight_load_int8_gpu_derotated(
    const h3_weight_store *store, h3_gpu *gpu,
    const char *weight_name, const char *scale_name,
    uint32_t rows, uint32_t cols,
    h3_gpu_tensor *hadamard_gpu,
    char *error, size_t error_size);

#endif
