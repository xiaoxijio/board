#ifndef AVP_SERVER_MODEL_INFER_H
#define AVP_SERVER_MODEL_INFER_H

#include <map>
#include <string>
#include <json.hpp>
#include <utility>
#include <vector>

int init_npu_with_dump(std::string& dumpPath);
int init_npu_with_profiling();
int init_npu();
int deinit_npu();

int list_models(nlohmann::json& modelListInfo);
int get_npu_drv_version(std::string& drv_version);

int load_model(std::string& id, const std::string& filename, const char* buf, int bufLen);
int unload_model(const std::string& id);

int get_model_info(const std::string& id, nlohmann::json& modelInfo);
int get_model_dump_info(const std::string& id, std::string& dumpPath, nlohmann::json& modelInfo);

int get_file_data(const std::string& file_name, std::vector<std::pair<const char*, int>>& outputs);

int update_input_buffer(const std::string& id, const char *input_buffer, int index);
int inference(const std::string& id, std::vector<std::pair<const char*, int>>& outputs);
int inference_with_dump(const std::string& id, nlohmann::json& dumpInfo);
int inference_with_profiling(const std::string& id, nlohmann::json& profilingInfo);
int inference_with_perf(const std::string& id, nlohmann::json& perfInfo);


#endif
