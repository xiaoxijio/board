cmake_minimum_required(VERSION 3.16)
project(sample_sparse LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
get_filename_component(SAMPLES "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
get_filename_component(SDK "${SAMPLES}/../../../../.." ABSOLUTE)
set(NPU "${SAMPLES}/..")
set(OPENCV "${SAMPLES}/third_party/opencv")
add_executable(sample_sparse main.cpp "${SAMPLES}/sample_utils/platform_utils.c")
target_include_directories(sample_sparse PRIVATE "${NPU}/include" "${SAMPLES}/sample_utils"
    "${SAMPLES}/third_party/json/include" "${OPENCV}/include"
    "${SDK}/common/include" "${SDK}/main/component/media/common/include"
    "${SDK}/main/component/system/smr/include")
target_link_libraries(sample_sparse PRIVATE "${NPU}/libs/libot_avp_npu.so"
    "${SDK}/main/component/system/smr/out/libot_smr.so" "${CMAKE_CURRENT_SOURCE_DIR}/libcomponent_log.so"
    "${OPENCV}/lib/aarch64/libopencv_imgcodecs.so"
    "${OPENCV}/lib/aarch64/libopencv_imgproc.so"
    "${OPENCV}/lib/aarch64/libopencv_core.so" m dl pthread rt)
target_link_options(sample_sparse PRIVATE "-Wl,-rpath-link,${OPENCV}/lib/aarch64" "-Wl,-rpath-link,${CMAKE_CURRENT_SOURCE_DIR}")
set_target_properties(sample_sparse PROPERTIES BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "$ORIGIN;/opt/lib" RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
