#ifndef SAMPLE_SDK_H
#define SAMPLE_SDK_H

#include <stdint.h>

#ifdef __cplusplus
#if __cplusplus
extern "C" {
#endif
#endif

int32_t sample_avp_npu_media_system_init(void);
int32_t sample_avp_npu_media_system_deinit(void);
int32_t sample_avp_npu_set_runtime_buffer(void *handle, void **runtime_buf, uint32_t runtime_buf_size,
                                          uint32_t buffer_type);
int32_t sample_avp_npu_malloc(void **ptr, uint64_t size);
int32_t sample_avp_npu_free(void *ptr);

#ifdef __cplusplus
#if __cplusplus
}
#endif
#endif

#endif
