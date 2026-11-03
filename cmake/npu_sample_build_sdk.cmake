## step1. definitions
set(NPU_ROOT_DIR        ${SDK_ROOT_DIR}/main/component/media/npu)
set(NPU_SAMPLE_OUT_DIR  ${SDK_BUILD_DIR}/main/component/media/npu/sample)

set(NPU_SAMPLES_DATA    ${NPU_ROOT_DIR}/samples/data)
set(NPU_INCLUDE_DIR     ${NPU_ROOT_DIR}/include)

set(NPU_KO_DIR          ${SDK_ROOT_DIR}/main/component/media/npu/out)
set(NPU_OUT_DIR         ${SDK_BUILD_DIR}/main/component/media/npu)
set(NPU_LIBS
    ${NPU_ROOT_DIR}/libs/libot_avp_npu.a
    ${NPU_ROOT_DIR}/libs/libot_avp_npu_custom_utils.a
    ${NPU_ROOT_DIR}/libs/libot_avp_npu.so
    ${NPU_ROOT_DIR}/libs/libot_avp_npu_custom_opsets_oritek.so
    ${NPU_ROOT_DIR}/libs/libot_avp_npu_cve_opsets_oritek.so
)
set(OPENCV_INCLUDE_DIR          ${NPU_SAMPLE_ROOT_DIR}/third_party/opencv/include)
set(OPENCV_OUT_DIR              ${NPU_SAMPLE_ROOT_DIR}/third_party/opencv/lib/aarch64)
set(OPENCV_LIBS_NAME            opencv_core opencv_imgcodecs opencv_imgproc)
set(JSON_INCLUDE_DIR            ${NPU_SAMPLE_ROOT_DIR}/third_party/json/include)
set(HTTPLIB_INCLUDE_DIR         ${NPU_SAMPLE_ROOT_DIR}/third_party/cpp-httplib)

set(NPU_KO      ${NPU_KO_DIR}/ot_avp_npu.ko)

set(NPU_SDK_INC_PATH
    ${NPU_ROOT_DIR}/include
    ${NPU_ROOT_DIR}/../common/include
)

file(GLOB NPU_CUSTOM_OPSETS_EXTERN_SRCS
    ${NPU_ROOT_DIR}/samples/api_tutorial/custom_abs/custom_ops/impl/*.c
)
set(NPU_CUSTOM_UTILS_INC_PATH
    ${NPU_ROOT_DIR}/samples/api_tutorial/custom_abs/custom_ops
)

set(NPU_SO_LIBS
    ${NPU_ROOT_DIR}/libs/libot_avp_npu.so
    ${NPU_ROOT_DIR}/libs/libot_avp_npu_custom_opsets_oritek.so
    ${NPU_ROOT_DIR}/libs/libot_avp_npu_cve_opsets_oritek.so
)

set(NPU_STATIC_LIB_NAME               ot_avp_npu.a)
set(NPU_SHARED_LIB_NAME               ot_avp_npu)
set(NPU_CUSTOM_UTILS_LIB_NAME         ot_avp_npu_custom_utils)
set(NPU_CUSTOM_OPSETS_EXTERN_LIB_NAME ot_avp_npu_custom_opsets_extern)
set(NPU_USERFS_INSTALL_SAMPLE_NAME 
    ${NPU_SAMPLE_OUT_DIR}/ortm_run_model
    ${NPU_SAMPLE_OUT_DIR}/avp_server
)

set(NPU_SAMPLE_LIB_DIRS
    ${NPU_OUT_DIR}
    ${SMR_OUT_DIR}
    ${LOG_OUT_DIR}
)
set(NPU_SAMPLE_LIB_NAME
    ${NPU_STATIC_LIB_NAME}
    ${SMR_LIB_NAME}
    ${LOG_LIB_NAME}
    m dl pthread rt
)
set(NPU_SAMPLE_SHARED_LIB_NAME
    ${NPU_SHARED_LIB_NAME}
    ${SMR_LIB_NAME}
    ${LOG_LIB_NAME}
    m dl pthread rt
)
file(GLOB_RECURSE NPU_SAMPLE_COMMOM_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/*.c*
    ${NPU_SAMPLE_ROOT_DIR}/sample_utils/*.c
)

set(NPU_SAMPLE_INC_PATH
    ${NPU_SAMPLE_ROOT_DIR}/sample_utils
    ${NPU_SDK_INC_PATH}
    ${COMMON_INC_DIRS}
    ${MEDIA_COMMON_INCLUDE_DIR}
    ${SMR_INCLUDE_DIR}
    ${LOG_INC_DIRS}
)
