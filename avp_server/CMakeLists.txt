cmake_minimum_required(VERSION 3.5.0)
if(NOT "${SAMPLE_BUILD_TARGET}" STREQUAL "sdk")
project(avp_server)
endif()

set(NPU_SAMPLE_ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../)

include(${NPU_SAMPLE_ROOT_DIR}/cmake/npu_sample_build.cmake)

add_compile_definitions(CPPHTTPLIB_THREAD_POOL_MAX_NUM=2u)
# avp_server
build_binary(
    TARGET   avp_server
    SRCS     ${NPU_SAMPLE_COMMOM_SRCS}
    INC_DIRS ${NPU_SAMPLE_INC_PATH} ${JSON_INCLUDE_DIR} ${HTTPLIB_INCLUDE_DIR}
    LIB_DIRS ${NPU_SAMPLE_LIB_DIRS}
    LIBS     ${NPU_SAMPLE_LIB_NAME}
    OUT_NAME ${AVP_SERVER_NAME}
    OUT_DIR  ${NPU_SAMPLE_OUT_DIR}
    DEFS LINUX
)
