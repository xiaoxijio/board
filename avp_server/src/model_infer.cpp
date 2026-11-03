#include "model_infer.h"
#include "err_code.h"
#include "md5.h"
#include "ot_avp_npu_common.h"
#include "ot_avp_npu_rts.h"
#include "ot_avp_tensor_common.h"
#include "sample_avp_npu_common.h"
#include "platform_utils.h"
#include "file_utils.h"
#include <cstdio>
#include <cfloat>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <iostream>
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    std::map<std::string, std::string>         modelNameMap;
    std::map<std::string, ot_avp_handle>       modelHandleMap;
    std::map<std::string, const char*>         modelBufferMap;
    std::map<std::string, ot_avp_npu_dataset*> modelInputsMap;
    std::map<std::string, ot_avp_npu_dataset*> modelOutputsMap;
    std::map<std::string, std::vector<std::tuple<void*, size_t>>> modelInputBuffersMap;
    std::map<std::string, std::vector<std::tuple<void*, size_t>>> modelOutputBuffersMap;
    std::map<std::string, std::string>         modelProfilingMap;

    bool enable_dump;
    bool enable_profiling;
    bool enable_init;
    std::string drv_version;
    std::string result_path;

    std::string dump_path;
    void *dump_data;
    uint32_t dump_data_size;
} model_infer_t;

static model_infer_t g_model_infer;

void model_infer_info_clear()
{
    g_model_infer.modelNameMap.clear();

    g_model_infer.enable_dump = false;
    g_model_infer.enable_profiling = false;
    g_model_infer.enable_init = false;
    if (g_model_infer.dump_data != NULL) {
        sample_avp_npu_free(g_model_infer.dump_data);
        g_model_infer.dump_data = NULL;
        g_model_infer.dump_data_size = 0U;
    }

    SAMPLE_AVP_NPU_LOG_INFO("globle model_infer clear done.");
}

int init_npu_with_dump(std::string& dumpPath)
{
    int ret = -1;
    if (g_model_infer.enable_dump) {
        SAMPLE_AVP_NPU_LOG_INFO("avp_npu already init with enable_dump.");
        return 0;
    }

    if (g_model_infer.enable_init) {
        if (g_model_infer.modelNameMap.size() > 0) {
            SAMPLE_AVP_NPU_LOG_ERROR("please unload model befor init.");
            return -2; // 错误码
        }
        ret = deinit_npu();
        if (ret != 0) {
            SAMPLE_AVP_NPU_LOG_ERROR("ot_avp_npu_deinit fail.");
            return FAIL;
        }
    }
    SAMPLE_AVP_NPU_LOG_INFO("dumpPath:%s", dumpPath.c_str());
    extra_config extra_npu_config[2];
    memset(extra_npu_config, 0, sizeof(extra_config) * 2U);
    const char* layer_path_key   = "DUMP_PATH";
    std::string layer_path_value = "./LayerDump";
    (void)memcpy(&(extra_npu_config[0].key), (void*)layer_path_key, strlen(layer_path_key) + 1U);

    if (dumpPath.size() != 0) {
        (void)memcpy(&(extra_npu_config[0].value), (void*)dumpPath.c_str(), dumpPath.size());
        g_model_infer.dump_path = dumpPath;
    } else {
        (void)memcpy(&(extra_npu_config[0].value), (void*)layer_path_value.c_str(), layer_path_value.size());
        g_model_infer.dump_path = layer_path_value;
    }

    ot_avp_npu_config config = {
        .core_ids = 0U,
        .dump_layer = OT_TRUE,
        .perf_mode = OT_FALSE,
        .log_level = 2U,
        .thread_num = 0U,
        .extra_config_num = 2U,
        .extra_configs = extra_npu_config,
    };

    ret = ot_avp_npu_init(&config);
    if (ret != SUCCESS) {
        SAMPLE_AVP_NPU_LOG_ERROR("func:%s, line:%d, ot_avp_npu_init fail.", __FUNCTION__, __LINE__);
        return ret;
    }

    g_model_infer.enable_init = true;
    g_model_infer.enable_dump = true;
    g_model_infer.result_path = "./";
    SAMPLE_AVP_NPU_LOG_INFO("%s done.", __FUNCTION__);
    return SUCCESS;
}

int init_npu_with_profiling()
{
    int ret = -1;
    if (g_model_infer.enable_profiling) {
        SAMPLE_AVP_NPU_LOG_INFO("avp_npu already init with enable_dump.");
        return 0;
    }

    if (g_model_infer.enable_init) {
        ret = deinit_npu();
        if (ret != 0) {
            SAMPLE_AVP_NPU_LOG_ERROR("ot_avp_npu_deinit fail.");
            return FAIL;
        }
    }

    ot_avp_npu_config config = {
        .core_ids = 0U,
        .dump_layer = OT_FALSE,
        .perf_mode = OT_TRUE,
        .log_level = 2U,
        .thread_num = 0U,
        .extra_config_num = 0U,
        .extra_configs = NULL,
    };

    ret = ot_avp_npu_init(&config);
    if (ret != SUCCESS) {
        SAMPLE_AVP_NPU_LOG_ERROR("ot_avp_npu_init fail.");
        return ret;
    }
    g_model_infer.enable_init = true;
    g_model_infer.enable_profiling = true;
    g_model_infer.result_path = "./";
    SAMPLE_AVP_NPU_LOG_INFO("%s done.", __FUNCTION__);
    return SUCCESS;
}

int init_npu()
{
    int ret = -1;
    if (g_model_infer.enable_init && !g_model_infer.enable_dump && !g_model_infer.enable_profiling) {
        SAMPLE_AVP_NPU_LOG_INFO("avp_npu already init.");
        return 0;
    }
    if (g_model_infer.enable_init) {
        ret = deinit_npu();
        if (ret != 0) {
            SAMPLE_AVP_NPU_LOG_ERROR("ot_avp_npu_deinit fail.");
            return FAIL;
        }
    }
    ot_avp_npu_config config = {
        .core_ids = 0U,
        .dump_layer = OT_FALSE,
        .perf_mode = OT_FALSE,
        .log_level = 2U,
        .thread_num = 0U,
        .extra_config_num = 0U,
        .extra_configs = NULL,
    };

    ret = ot_avp_npu_init(&config);
    if (ret != SUCCESS) {
        SAMPLE_AVP_NPU_LOG_ERROR("ot_avp_npu_init fail.");
        return ret;
    }
    g_model_infer.enable_init = true;
    g_model_infer.result_path = "./";
    SAMPLE_AVP_NPU_LOG_INFO("%s done", __FUNCTION__);
    return SUCCESS;
}

int deinit_npu()
{
    model_infer_info_clear();

    int ret = ot_avp_npu_deinit();
    if (ret != 0) {
        SAMPLE_AVP_NPU_LOG_ERROR("ot_avp_npu_deinit fail");
        return FAIL;
    }
    SAMPLE_AVP_NPU_LOG_INFO("%s done.", __FUNCTION__);
    return SUCCESS;
}

int list_models(nlohmann::json& modelListInfo)
{
    for (auto pair : g_model_infer.modelNameMap) {
        nlohmann::json single;
        single["id"] = pair.first;
        single["name"] = pair.second;
        modelListInfo.push_back(single);
    }
    return SUCCESS;
}

int load_model(std::string& id, const std::string& modelName, const char* modelBuf, int bufLen)
{
    char md5Hex[33] = "\0";
    calc_md5(md5Hex, modelBuf, bufLen);
    id = std::string(md5Hex);
    SAMPLE_AVP_NPU_LOG_INFO("load_model(model_id:[%s], modelName:[%s])", id.c_str(), modelName.c_str());
    if (g_model_infer.modelNameMap.find(id) != g_model_infer.modelNameMap.end()) {
        SAMPLE_AVP_NPU_LOG_INFO("model %s already loaded.", g_model_infer.modelNameMap.at(id).c_str());
        return SUCCESS;
    }
    ot_avp_handle modelHandle = NULL;
    ot_s32 ret = -1;
    ret = ot_avp_npu_load_model_from_mem((const uint8_t*)modelBuf, bufLen, &modelHandle);
    if (ret != 0) {
        SAMPLE_AVP_NPU_LOG_ERROR("load model %s fail..", g_model_infer.modelNameMap.at(id).c_str());
        return ret;
    }
    g_model_infer.modelNameMap[id] = modelName;
    g_model_infer.modelHandleMap[id] = modelHandle;
    g_model_infer.modelBufferMap[id] = modelBuf;
    auto inputs = ot_avp_npu_create_input_dataset(modelHandle);
    auto outputs = ot_avp_npu_create_output_dataset(modelHandle);
    g_model_infer.modelInputsMap[id] = inputs;
    g_model_infer.modelOutputsMap[id] = outputs;
    ot_u32 inputNum = 0U;
    ot_avp_npu_get_input_num(g_model_infer.modelHandleMap.at(id), &inputNum);
    ot_u32 outputNum = 0U;
    ot_avp_npu_get_output_num(g_model_infer.modelHandleMap.at(id), &outputNum);
    for (ot_u32 i = 0U; i < inputNum; i++) {
        void* buf = NULL;
        const int size = ot_avp_npu_get_input_size_by_index(g_model_infer.modelHandleMap.at(id), i);
        sample_avp_npu_malloc(&buf, size);
        const int stride = ot_avp_npu_get_input_default_stride(g_model_infer.modelHandleMap.at(id), i);
        ot_avp_npu_set_buffer(inputs, i, (ot_u8*)buf, 0, size, stride);
        g_model_infer.modelInputBuffersMap[id].push_back(std::make_tuple(buf, size));
    }
    for (ot_u32 i = 0U; i < outputNum; i++) {
        void* buf = NULL;
        const int size = ot_avp_npu_get_output_size_by_index(g_model_infer.modelHandleMap.at(id), i);
        sample_avp_npu_malloc(&buf, size);
        const int stride = ot_avp_npu_get_output_default_stride(g_model_infer.modelHandleMap.at(id), i);
        ot_avp_npu_set_buffer(outputs, i, (ot_u8*)buf, 0, size, stride);
        g_model_infer.modelOutputBuffersMap[id].push_back(std::make_tuple(buf, size));
    }
    return SUCCESS;
}

static const char* DTYPE_STR[] = {
    "F32",
    "F64",
    "INT8",
    "INT16",
    "INT32",
    "INT64",
    "UINT8",
    "UINT16",
    "UINT32",
    "UINT64",
    "F16",
    "INT4",
    "UINT4",
    "INT5",
    "UINT5",
    "INT6",
    "UINT6",
    "INT7",
    "UINT7",
    "BOOL",
    "INT10",
    "UINT10",
    "INT12",
    "UINT12",
};

int get_model_info(const std::string& id, nlohmann::json& modelInfo)
{
    modelInfo["id"] = id;
    if (g_model_infer.modelNameMap.find(id) == g_model_infer.modelNameMap.end()) {
        modelInfo["result"] = "get model info fail, model_id is not exist.";
        return FAIL;
    }

    modelInfo["name"] = g_model_infer.modelNameMap.at(id);
    ot_u32 inputNum = 0U;
    ot_u32 outputNum = 0U;
    ot_avp_npu_get_input_num(g_model_infer.modelHandleMap.at(id), &inputNum);
    ot_avp_npu_get_output_num(g_model_infer.modelHandleMap.at(id), &outputNum);
    modelInfo["inputs"] = nlohmann::json::array();
    for (ot_u32 i = 0U; i < inputNum; i++) {
        ot_avp_data_type dtype;
        ot_avp_npu_get_input_dtype_by_index(g_model_infer.modelHandleMap.at(id), i, &dtype);
        nlohmann::json tensorInfo;
        tensorInfo["data_type"] = DTYPE_STR[dtype];
        ot_avp_shape shape;
        ot_avp_npu_get_input_shape_by_index(g_model_infer.modelHandleMap.at(id), i, &shape);
        tensorInfo["shape"] = nlohmann::json::array();
        for (int j = 0; j < shape.dim_size; j++) {
            tensorInfo["shape"].push_back(shape.dims[j]);
        }
        modelInfo["inputs"].push_back(tensorInfo);
    }
    modelInfo["outputs"] = nlohmann::json::array();
    for (ot_u32 i = 0U; i < outputNum; i++) {
        ot_avp_data_type dtype;
        ot_avp_npu_get_output_dtype_by_index(g_model_infer.modelHandleMap.at(id), i, &dtype);
        nlohmann::json tensorInfo;
        tensorInfo["data_type"] = DTYPE_STR[dtype];
        ot_avp_shape shape;
        ot_avp_npu_get_output_shape_by_index(g_model_infer.modelHandleMap.at(id), i, &shape);
        tensorInfo["shape"] = nlohmann::json::array();
        for (int j = 0; j < shape.dim_size; j++) {
            tensorInfo["shape"].push_back(shape.dims[j]);
        }
        modelInfo["outputs"].push_back(tensorInfo);
    }
    return SUCCESS;
}

void delete_csv_files(const std::string& path)
{
    DIR* dir = opendir(path.c_str());
    if (!dir) {
        std::cerr << "错误：无法打开目录 " << path << std::endl;
        return;
    }

    struct dirent* entry;
    while ((entry = readdir(dir)) != nullptr) {
        // 跳过当前目录和上级目录
        if (std::string(entry->d_name) == "." ||
            std::string(entry->d_name) == "..") {
            continue;
        }

        // 检查文件扩展名
        std::string filename = entry->d_name;
        const size_t pos = filename.rfind('.');
        if (pos != std::string::npos && filename.substr(pos) == ".csv") {

            std::string full_path = path + "/" + filename;
            if (unlink(full_path.c_str()) != 0) {
                std::cerr << "错误:无法删除文件 " << filename << std::endl;
            }
        }
    }

    closedir(dir);
}

void get_csv_files(const std::string& path, std::vector<std::string>& csvPath)
{
    DIR* dir = opendir(path.c_str());
    if (!dir) {
        std::cerr << "错误: 无法打开目录 " << path << std::endl;
        return;
    }

    struct dirent* entry;
    while ((entry = readdir(dir)) != nullptr) {
        // 跳过当前目录和上级目录
        if (std::string(entry->d_name) == "." || std::string(entry->d_name) == "..") {
            continue;
        }

        // 检查文件扩展名
        std::string filename = entry->d_name;
        const size_t pos = filename.rfind('.');
        if (pos != std::string::npos && filename.substr(pos) == ".csv") {
            std::string full_path = path + "/" + filename;
            csvPath.push_back(full_path);
        }
    }

    closedir(dir);
}

void get_current_path_files(const std::string& path, std::vector<std::string>& filePath)
{
    DIR* dir = opendir(path.c_str());
    if (!dir) {
        std::cerr << "错误: 无法打开目录 " << path << std::endl;
        return;
    }

    struct dirent* entry;
    while ((entry = readdir(dir)) != nullptr) {
        // 跳过当前目录和上级目录
        if (std::string(entry->d_name) == "." || std::string(entry->d_name) == "..") {
            continue;
        }

        // 检查文件扩展名
        std::string filename = entry->d_name;
        std::string full_path = path + "/" + filename;
        filePath.push_back(full_path);
    }

    closedir(dir);
}

int update_input_buffer(const std::string& id, const char *input_buffer, int index)
{
    memcpy(std::get<0>(g_model_infer.modelInputBuffersMap.at(id)[index]), input_buffer, std::get<1>(g_model_infer.modelInputBuffersMap.at(id)[index]));
    return 0;
}

int inference(const std::string& id, std::vector<std::pair<const char*, int>>& outputs)
{
    ot_u32 inputNum = 0U;
    ot_avp_npu_get_input_num(g_model_infer.modelHandleMap.at(id), &inputNum);
    ot_u32 outputNum = 0U;
    ot_avp_npu_get_output_num(g_model_infer.modelHandleMap.at(id), &outputNum);

    SAMPLE_AVP_NPU_LOG_INFO("inference(id:[%s], input_num:[%u], output_num[%u])", id.c_str(), inputNum, outputNum);
    if (ot_avp_npu_execute(g_model_infer.modelHandleMap.at(id), g_model_infer.modelInputsMap.at(id), g_model_infer.modelOutputsMap.at(id)) != 0) {
        SAMPLE_AVP_NPU_LOG_ERROR("inference[%s] fail.", id.c_str());
    }
    outputs.clear();
    for (ot_u32 i = 0U; i < outputNum; i++) {
        auto outBuf = std::get<0>(g_model_infer.modelOutputBuffersMap.at(id)[i]);
        unsigned int outSize = std::get<1>(g_model_infer.modelOutputBuffersMap.at(id)[i]);
        ot_avp_data_type dtype;
        ot_avp_npu_get_output_dtype_by_index(g_model_infer.modelHandleMap.at(id), i, &dtype);
        ot_avp_shape shape;
        ot_avp_npu_get_output_shape_by_index(g_model_infer.modelHandleMap.at(id), i, &shape);
        const int stride = ot_avp_npu_get_output_default_stride(g_model_infer.modelHandleMap.at(id), i);

        remove_bubbles_data((uint8_t*)outBuf, &outSize, shape,
            stride, dtype);

        outputs.push_back(std::make_pair((const char *)outBuf, outSize));
    }
    return SUCCESS;
}

int inference_with_dump(const std::string& id, nlohmann::json& dumpInfo)
{
    int ret = -1;
    SAMPLE_AVP_NPU_LOG_INFO("inference(id:[%s], result_path[%s]) for dump.", id.c_str(), g_model_infer.result_path.c_str());
    if (g_model_infer.enable_init == false || g_model_infer.enable_dump == false) {
        SAMPLE_AVP_NPU_LOG_ERROR("dump not init.");
        return -1;
    }
    if (ot_avp_npu_execute(g_model_infer.modelHandleMap.at(id), g_model_infer.modelInputsMap.at(id), g_model_infer.modelOutputsMap.at(id)) != 0) {
        SAMPLE_AVP_NPU_LOG_ERROR("inference[%s] fail.", id.c_str());
        ret = -1;
    } else {
        ret = 0;
    }
    SAMPLE_AVP_NPU_LOG_INFO("inference_with_dump[%s] done.", id.c_str());
    std::vector<std::string> dumpFilesPath;
    get_current_path_files(g_model_infer.dump_path, dumpFilesPath);
    dumpInfo["file_path"] = nlohmann::json::array();
    for (const auto& path: dumpFilesPath) {
        dumpInfo["file_path"].push_back(path);
    }
    return ret;
}

int inference_with_profiling(const std::string& id, nlohmann::json& profilingInfo)
{
    SAMPLE_AVP_NPU_LOG_INFO("inference(id:[%s], result_path[%s]) for profiling.", id.c_str(), g_model_infer.result_path.c_str());

    delete_csv_files(g_model_infer.result_path);
    if (ot_avp_npu_execute(g_model_infer.modelHandleMap.at(id), g_model_infer.modelInputsMap.at(id), g_model_infer.modelOutputsMap.at(id)) != 0) {
        SAMPLE_AVP_NPU_LOG_ERROR("inference[%s] fail.", id.c_str());
        profilingInfo["result"] = "inference_with_perf fail";
        return FAIL;
    }
    std::vector<std::string> csvPath;
    get_csv_files(g_model_infer.result_path, csvPath);
    profilingInfo["result"] = "success";
    profilingInfo["csv_path"] = nlohmann::json::array();
    for (const auto& path: csvPath) {
        profilingInfo["csv_path"].push_back(path);
    }
    return SUCCESS;
}

int inference_with_perf(const std::string& id, nlohmann::json& perfInfo)
{
    SAMPLE_AVP_NPU_LOG_INFO("inference(id:[%s]) for perf.", id.c_str());
    struct timespec start, end;
    double max_time = 0.0, min_time = DBL_MAX, sum_time = 0.0, avg_time = 0.0, fps = 0.0;
    uint32_t i = 0U;
    const uint32_t repeat_times = 1000U;
    int ret = -1;
    for (i = 0U; i < repeat_times; i++) {
        clock_gettime(CLOCK_REALTIME, &start);
        ret = ot_avp_npu_execute(g_model_infer.modelHandleMap.at(id), g_model_infer.modelInputsMap.at(id), g_model_infer.modelOutputsMap.at(id));
        clock_gettime(CLOCK_REALTIME, &end);
        if (ret != 0) {
            SAMPLE_AVP_NPU_LOG_ERROR("inference[%s] fail.", id.c_str());
            break;
        }

        const long long exec_time_ns = ((end.tv_sec - start.tv_sec) * 1000000000) + (end.tv_nsec - start.tv_nsec);
        const double time_ms = exec_time_ns / 1000000.0;
        sum_time += time_ms;
        max_time = std::max(max_time, time_ms);
        min_time = std::min(min_time, time_ms);
        if (repeat_times == (uint32_t)-1 && ((i % 1000U) == 1U)) {
            printf("exec %d avp_time: %.3f\n", i, sum_time / i);
        }
    }

    sum_time = (repeat_times > 2U) ? (sum_time - max_time - min_time) : sum_time;
    avg_time = sum_time / ((repeat_times > 2U) ? repeat_times - 2U : repeat_times);
    fps      = 1000.0 / avg_time;
    printf("\n==== oritek execute result ====\n");
    printf("max_time: %.3lf ms, min_time: %.3lf ms, avg_time: %.3f ms, fps: %.3f, repeat: (%d/%d)\n\n",
        max_time, min_time, avg_time, fps, i, repeat_times);
    perfInfo["max_time"] = max_time;
    perfInfo["min_time"] = min_time;
    perfInfo["avg_time"] = avg_time;
    perfInfo["fps"]      = fps;
    perfInfo["repeat"]   = i;

    return ret;
}

int unload_model(const std::string& id)
{
    const auto modelName = g_model_infer.modelNameMap.at(id);
    SAMPLE_AVP_NPU_LOG_INFO("unload_model(id:[%s], model_name:[%s])", id.c_str(), modelName.c_str());
    auto inDatasetIt = g_model_infer.modelInputsMap.find(id);
    if (inDatasetIt != g_model_infer.modelInputsMap.end()) {
        ot_avp_npu_destroy_dataset(inDatasetIt->second);
        g_model_infer.modelInputsMap.erase(inDatasetIt);
    }
    auto inBufsIt = g_model_infer.modelInputBuffersMap.find(id);
    if (inBufsIt != g_model_infer.modelInputBuffersMap.end()) {
        for (const auto& buf : inBufsIt->second) {
            sample_avp_npu_free(std::get<0>(buf));
        }
        g_model_infer.modelInputBuffersMap.erase(inBufsIt);
    }
    auto outDatasetIt = g_model_infer.modelOutputsMap.find(id);
    if (outDatasetIt != g_model_infer.modelOutputsMap.end()) {
        ot_avp_npu_destroy_dataset(outDatasetIt->second);
        g_model_infer.modelOutputsMap.erase(outDatasetIt);
    }
    auto outBufsIt = g_model_infer.modelOutputBuffersMap.find(id);
    if (outBufsIt != g_model_infer.modelOutputBuffersMap.end()) {
        for (const auto& buf : outBufsIt->second) {
            sample_avp_npu_free(std::get<0>(buf));
        }
        g_model_infer.modelOutputBuffersMap.erase(outBufsIt);
    }
    ot_avp_npu_unload_model(g_model_infer.modelHandleMap.at(id));
    sample_avp_npu_free((void *)g_model_infer.modelBufferMap.at(id));
    g_model_infer.modelBufferMap.erase(g_model_infer.modelBufferMap.find(id));
    g_model_infer.modelHandleMap.erase(g_model_infer.modelHandleMap.find(id));
    g_model_infer.modelNameMap.erase(g_model_infer.modelNameMap.find(id));
    return SUCCESS;
}


int get_file_data(const std::string& file_name, std::vector<std::pair<const char*, int>>& outputs)
{
    const int size = get_bin_size((const char *)file_name.c_str());
    outputs.clear();
    void *buf = NULL;
    sample_avp_npu_malloc(&buf, size);
    sample_avp_npu_read_bin_file(file_name.c_str(), buf, size);
    outputs.push_back(std::make_pair((const char *)buf, size));
    return 0;
}