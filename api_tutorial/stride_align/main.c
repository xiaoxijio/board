#include "ot_avp_npu_rts.h"
#include "file_utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __GNUC__
#include <unistd.h>
#endif
#ifndef SIMULATOR
#include "platform_utils.h"
#else
#include "simulator_utils.h"
#endif /* LDRA_EXCLUDE_START 652 S */
#include "opt_args.h"

static ot_s32 read_file_data_only_stride(const char* file_path, ot_u8* buf, ot_avp_npu_shape dims, ot_u32 stride)
{
    long size = 0;
    FILE *fp = fopen(file_path, "rb");
    if (fp != NULL) {
        (void)fseek(fp, 0, SEEK_END);
        size = ftell(fp);
        if (size == -1L) {
            // ftell failed
            perror("ftell failed");
            (void)fclose(fp);
            return -1;
        }
        (void)fclose(fp);
    }
    FILE *infile = fopen(file_path, "rb");
    if (infile == NULL) {
        printf("can't open path: %s", file_path);
        return -1;
    }
    (void)fseek(infile, 0, SEEK_SET);
    ot_u8* data = (ot_u8*)malloc(size);
    if (data == NULL) {
        (void)fclose(infile);
        return -1;
    }
    (void)memset(data, 0, size);
    ot_ulong read_size = fread(data, 1, size, infile);
    if (read_size != (ot_ulong)size) {
        free(data);
        (void)fclose(infile);
        printf("read size error");
        return -1;
    }
    (void)fclose(infile);

    ot_ulong loop_times = 1;
    for (ot_s32 loop = 0; loop < ((ot_s32)dims.dim_size - 1); loop++) {
        loop_times *= (ot_u32)dims.dims[loop];
    }
    printf("input_file size:%ld, stride:%d\n", size, stride);
    for (ot_u32 loop = 0; loop < loop_times; loop++) {
        if (((loop * stride) + stride) > (ot_u32)size) {
            printf("loop:%d, file data size:%d is not enough to fill buff.\n", loop, (loop * stride) + stride);
            free(data);
            return -1;
        }
        ot_u32 src_offset  = loop * stride;
        ot_u32 dest_offset = loop * stride;
        (void)memcpy(buf + dest_offset, data + src_offset, stride);
    }
    free(data);
    return 0;
}
/* LDRA_EXCLUDE_END  652 S */

int main(int argc, char** argv) {
#ifdef SIMULATOR
    ot_avp_npu_config config = {
        .core_ids = 0,
        .dump_layer = false,   // dump layer
        .perf_mode = false,  // perf_mode
        .log_level = 2,   // log level info

    };
#if defined(_WIN32)
    const char* model_path = "..\\inception_v3_stride.ortm";
    const char* input_path = "..\\ILSVRC2012_val_00024327_stride.bin";
#else
    const char* model_path = "./tmp_models/inception_v3_stride.ortm";
    const char* input_path = "./tmp_res/ILSVRC2012_val_00024327_stride.bin";
#endif
#else
    ot_avp_npu_config config = {
        .core_ids = 0,
        .dump_layer = false,   // dump layer
        .perf_mode = false,  // perf_mode
        .log_level = 2,   // log level
    };
    (void)sample_avp_npu_media_system_init();
    const char* model_path = "../../data/prebuild_ortm/inception_v3_stride.ortm";
    const char* input_path = "../../data/ImageNet/binary/ILSVRC2012_val_00024327_stride.bin";
#endif
    arg_config opt_arg = {NULL, NULL, NULL, false, false, false, 1U, 0U, 0U, 0U, false};
    if (-1 == parse_optarg(argc, argv, &opt_arg)) {
        fprintf(stderr, "parse arguments failed, exiting.\n");
        return -1;
    }
    if (opt_arg.input_path != NULL) {
        input_path = opt_arg.input_path;
    }
    if (opt_arg.model_path != NULL) {
        model_path = opt_arg.model_path;
    }
    printf("stride_align sample start\n");

    ot_avp_handle handle = NULL;
    int32_t ret = ot_avp_npu_init(&config);
    if (ret != 0) {
        printf("npu init error\n");
        return ret;
    }

    // load model
    ret = ot_avp_npu_load_model(model_path, &handle);
    if (ret != 0) {
        printf("open model error\n");
        (void)ot_avp_npu_deinit();
        return ret;
    }

    // get input and output information
    uint32_t input_num = 0;
    uint32_t output_num = 0;
    (void)ot_avp_npu_get_input_num(handle, &input_num);
    (void)ot_avp_npu_get_output_num(handle, &output_num);

    ot_avp_npu_shape input_shape;
    ot_avp_npu_shape output_shape;
    (void)ot_avp_npu_get_input_shape_by_index(handle, 0, &input_shape);
    (void)ot_avp_npu_get_output_shape_by_index(handle, 0, &output_shape);

    ot_avp_data_type input_dtype, output_dtype;
    (void)ot_avp_npu_get_input_dtype_by_index(handle, 0, &input_dtype);
    (void)ot_avp_npu_get_output_dtype_by_index(handle, 0, &output_dtype);

    ot_avp_npu_dataset* input_dataset = ot_avp_npu_create_input_dataset(handle);
    ot_avp_npu_dataset* output_dataset = ot_avp_npu_create_output_dataset(handle);

    // create buffer
    uint32_t last_dims_value = 304U;
    uint32_t input_stride = last_dims_value * (uint32_t)ot_avp_npu_data_type_size(input_dtype) / 8U;
    uint32_t input_len = 1;
    for(ot_s32 i = 0; i < ((ot_s32)input_shape.dim_size - 1); i++) {
        input_len = (ot_u32)input_shape.dims[i] * input_len;
    }
    input_len = input_len * input_stride;
    void* input_data = NULL;
    (void)sample_avp_npu_malloc(&input_data, input_len);
    (void)memset(input_data, 0, input_len);

    (void)ot_avp_npu_set_buffer(input_dataset, 0, input_data, 0, input_len, input_stride);
    (void)read_file_data_only_stride(input_path, input_data, input_shape, input_stride);

    uint32_t output_len = ot_avp_npu_get_output_size_by_index(handle, 0);

    void* output_data = NULL;
    (void)sample_avp_npu_malloc(&output_data, output_len);
    (void)memset(output_data, 0, output_len);
    uint32_t output_stride = ot_avp_npu_get_output_default_stride(handle, 0);
    (void)ot_avp_npu_set_buffer(output_dataset, 0U, output_data, 0U, output_len, output_stride);

    // execute model
    ret = ot_avp_npu_execute(handle, input_dataset, output_dataset);
    if (ret != 0) {
        printf("run model error\n");
    }

    (void)dump_data_to_binary_file("output.bin", output_data, output_shape, output_stride, output_dtype);
    printf("sample end\n");
    (void)ot_avp_npu_destroy_dataset(input_dataset);
    (void)ot_avp_npu_destroy_dataset(output_dataset);
    (void)ot_avp_npu_unload_model(handle);
    (void)ot_avp_npu_deinit();
    (void)sample_avp_npu_free(input_data);
    (void)sample_avp_npu_free(output_data);

#ifndef SIMULATOR
    (void)sample_avp_npu_media_system_deinit();
#endif
    return 0;
}
