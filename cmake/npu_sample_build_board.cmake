set(NPU_SAMPLE_OUT_DIR          ${CMAKE_CURRENT_SOURCE_DIR})
set(NPU_SDK_ROOT_DIR            ${NPU_SAMPLE_ROOT_DIR}/../../../../..)
set(NPU_OUT_DIR                 ${NPU_SAMPLE_ROOT_DIR}/../libs)

set(COMMON_INC_DIRS             ${NPU_SDK_ROOT_DIR}/common/include)
set(MEDIA_COMMON_INCLUDE_DIR    ${NPU_SDK_ROOT_DIR}/main/component/media/common/include)
set(SMR_INCLUDE_DIR             ${NPU_SDK_ROOT_DIR}/main/component/system/smr/include)
set(SMR_LIB_NAME                ot_smr)
set(SMR_OUT_DIR                 ${NPU_SDK_ROOT_DIR}/main/component/system/smr/out)
set(LOG_INC_DIRS                ${NPU_SDK_ROOT_DIR}/component/system/log/include)
set(LOG_OUT_DIR                 ${NPU_SDK_ROOT_DIR}/out/main/richos/lib)
set(LOG_LIB_NAME                component_log)

set(OPENCV_INCLUDE_DIR          ${NPU_SAMPLE_ROOT_DIR}/third_party/opencv/include)
set(OPENCV_OUT_DIR              ${NPU_SAMPLE_ROOT_DIR}/third_party/opencv/lib/aarch64)
set(OPENCV_LIBS_NAME            opencv_core opencv_imgcodecs opencv_imgproc)
set(JSON_INCLUDE_DIR            ${NPU_SAMPLE_ROOT_DIR}/third_party/json/include)
set(HTTPLIB_INCLUDE_DIR         ${NPU_SAMPLE_ROOT_DIR}/third_party/cpp-httplib)

if(NOT DEFINED NPU_PLATFORM )
    set(NPU_PLATFORM v200)
endif()

file(GLOB NPU_SAMPLE_COMMOM_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/*.c*
    ${NPU_SAMPLE_ROOT_DIR}/sample_utils/*.c
    ${NPU_SAMPLE_ROOT_DIR}/platform/${NPU_PLATFORM}/*.c
    ${CMAKE_CURRENT_SOURCE_DIR}/src/*.c*
)

set(NPU_INC_PATH
    ${NPU_SAMPLE_ROOT_DIR}/../include
    ${NPU_SAMPLE_ROOT_DIR}/../../common/include
)

set(NPU_SAMPLE_INC_PATH
    ${NPU_SAMPLE_ROOT_DIR}/sample_utils
    ${NPU_SAMPLE_ROOT_DIR}/platform
    ${NPU_SAMPLE_ROOT_DIR}/platform/${NPU_PLATFORM}
    ${NPU_INC_PATH}
    ${COMMON_INC_DIRS}
    ${MEDIA_COMMON_INCLUDE_DIR}
    ${SMR_INCLUDE_DIR}
    ${LOG_INC_DIRS}
)

set(NPU_STATIC_LIB_NAME               ot_avp_npu.a)
set(NPU_SHARED_LIB_NAME               ot_avp_npu)
set(NPU_CUSTOM_UTILS_LIB_NAME         ot_avp_npu_custom_utils)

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
