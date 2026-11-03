#include "platform_utils.h"
#include "ot_smr.h"
#include <string.h>
#include <stdio.h>
#include "ot_avp_npu_rts.h"

int32_t sample_avp_npu_media_system_init(void)
{
    /* LDRA_EXCLUDE 411 S */
    ot_smr_attr smr_attr = {0};
    const char *region_name = (const char *)"anony";

    (void)strcpy((char *)smr_attr.regions[0].region_name, region_name);
    smr_attr.regions[0].addr = (ot_phys_addr)0x80000000U;
    smr_attr.regions[0].len = 0x60000000U;  // 256M * 3 = 768M
    smr_attr.allocator = OT_SMR_ALLOCATOR_BBAA;
    smr_attr.num = 1;

    if (ot_smr_config(&smr_attr) != 0) {
        printf("SMR already config!\n");
    }

    if (ot_smr_init() != 0) {
        printf("SMR Init Fail.\n");
        return -1;
    }

    return 0;
}

int32_t sample_avp_npu_media_system_deinit(void)
{
    return ot_smr_deinit();
}

int32_t sample_avp_npu_malloc(void **ptr, uint64_t size)
{
    ot_smr_alloc_attr alloc_attr = {0};
    ot_phys_addr phys_addr = OT_NULL;
    alloc_attr.len = (ot_u32)size;
    alloc_attr.align = 1;
    (void)strncpy(alloc_attr.region_name, "anony", OT_SMR_REGION_NAME_LEN_MAX - 1);
    (void)strncpy(alloc_attr.chunk_name, "npu_sample", OT_SMR_REGION_NAME_LEN_MAX - 1);

    int32_t ret = ot_smr_alloc(&alloc_attr, &phys_addr);
    if (ret != 0) {
        printf("smr alloc mem_size[%lu] fail.\n", size);
        return -1;
    }
    ret = ot_smr_mmap(phys_addr, alloc_attr.len, OT_FALSE, (ot_void **)ptr);
    if (ret != 0) {
        (void)ot_smr_free(phys_addr);
        printf("smr mmap mem_size[%lu] fail.\n", size);
        return -1;
    }
    (void)memset(*ptr, 0, size);
    return 0;
}

int32_t sample_avp_npu_free(void *ptr)
{
    ot_phys_addr phys_addr = (ot_phys_addr)OT_NULL;
    int32_t ret = ot_smr_virt2phy(ptr, &phys_addr);
    if (ret != 0) {
        printf("smr virt2phy fail.\n");
        return -1;
    }
    ret = ot_smr_munmap(ptr);
    if (ret != 0) {
        printf("smr munmap fail.\n");
        return -1;
    }
    (void)ot_smr_free(phys_addr);
    return 0;
}

int32_t sample_avp_npu_set_runtime_buffer( void *handle,void **runtime_buf,uint32_t runtime_buf_size,uint32_t buffer_type)
{
    int32_t ret = -1;
    uint64_t sram_phys_addr = 0;
    uint32_t sram_size      = 0;
    void *ddr_phys_addr     = NULL;
    uint32_t ddr_size       = runtime_buf_size;
    if (buffer_type >= 1U && buffer_type <= 3U) {
        sram_phys_addr = 0x01800000U;  // app sram
        sram_size      = 0x100000U * buffer_type;
        if (sram_size < runtime_buf_size) {
            ddr_size = runtime_buf_size - sram_size;
        } else {
            sram_size = runtime_buf_size;
            ddr_size = 0;
        }
    }
    if (ddr_size > 0U) {
        ret = sample_avp_npu_malloc(runtime_buf, ddr_size);
        if (ret != 0) {
            printf("malloc runtime buf fail\n");
            return ret;
        }
        (void)ot_smr_virt2phy(*runtime_buf, (ot_phys_addr*)&ddr_phys_addr);
    }

    printf("use sram %d MB, sram_phys_addr:0x%lx, sram_size: %d B, ddr_phys_addr:0x%lx, ddr_size: %d B\n",
        buffer_type, sram_phys_addr, sram_size, (uint64_t)ddr_phys_addr,  ddr_size);

    ret = ot_avp_npu_set_runtime_buffer_with_sram(handle, sram_phys_addr, sram_size, (uint64_t)ddr_phys_addr, ddr_size);
    if (ret != 0) {
        printf("ot_avp_npu_set_runtime_buffer_with_sram fail\n");
        if (*runtime_buf != NULL) {
            (void)sample_avp_npu_free(*runtime_buf);
            *runtime_buf = NULL;
        }
        return ret;
    }
    return 0;
}
