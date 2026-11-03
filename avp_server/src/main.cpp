#include "device_info.h"
#include "model_infer.h"
#include "platform_utils.h"
#include <cstdio>
#include <httplib.h>
#include <json.hpp>
#include <utility>
#include "file_utils.h"
#include "sample_avp_npu_common.h"
static int s_ListenPort = 1234;

int main(int argc, const char* argv[])
{
    if (argc != 1 && argc != 3) {
        printf("Usage:\n%s\nor\n%s -p port_num\n", argv[0], argv[0]);
        return -1;
    }
    if (argc == 3) {
        s_ListenPort = atoi(argv[2]);
    }
    using namespace httplib;

    Server svr;
    (void)sample_avp_npu_media_system_init();
    init_npu();

    svr.Get("/version", [](const Request&, Response& res) {
        nlohmann::json version = nlohmann::json({});
        GetVersionInfo(version);
        res.set_content(version.dump(4), "application/json");
    });

    svr.Get("/device", [](const Request&, Response& res) {
        nlohmann::json deviceInfo = nlohmann::json({});
        GetDeviceInfo(deviceInfo);
        res.set_content(deviceInfo.dump(4), "application/json");
    });

    svr.Get("/model", [&](const Request&, Response& res) {
        nlohmann::json modelListInfo = nlohmann::json::array();
        list_models(modelListInfo);
        res.set_content(modelListInfo.dump(4), "application/json");
    });

    svr.Post("/init", [&](const Request&, Response& res) {
        nlohmann::json responseJson = nlohmann::json({});
        int ret = init_npu();
        responseJson["result"] = (ret != 0) ? "init_npu fail" : "success";
        res.set_content(responseJson.dump(4), "application/json");
        return;
    });

    svr.Post("/deinit", [&](const Request&, Response& res) {
        nlohmann::json responseJson = nlohmann::json({});
        int ret = deinit_npu();
        responseJson["result"] = (ret != 0) ? "deinit_npu fail" : "success";
        res.set_content(responseJson.dump(4), "application/json");
        return;
    });

    svr.Post("/init/profiling", [&](const Request&, Response& res) {
        nlohmann::json responseJson = nlohmann::json({});
        int ret = init_npu_with_profiling();
        responseJson["result"] = (ret != 0) ? "init_npu_with_profiling fail" : "success";
        res.set_content(responseJson.dump(4), "application/json");
        return;
    });

    svr.Post("/init/dump", [&](const Request& req, Response& res) {
        std::string dump_path;
        auto it = req.headers.find("dump_path");
        if (it != req.headers.end()) {
            dump_path = it->second;
        }
        nlohmann::json responseJson = nlohmann::json({});
        int ret = init_npu_with_dump(dump_path);
        responseJson["result"] = (ret != 0) ? "init_npu_with_dump fail" : "success";
        responseJson["result"] = (ret == -2) ? "please unload model befor init." : responseJson["result"];
        res.set_content(responseJson.dump(4), "application/json");
        return;
    });

    svr.Post("/model", [&](const Request& req, Response& res, const ContentReader& content_reader) {
        nlohmann::json responseJson = nlohmann::json({});
        size_t file_size = 0U;
        bool has_error = false;
        char* model_buf = NULL;
        int ptr_offset = 0;
        std::string filename;

        auto it = req.headers.find("file_size");
        if (it != req.headers.end()) {
            std::string size = it->second;
            file_size = std::stoul(size);
            if (model_buf == NULL) {
                auto ret = sample_avp_npu_malloc((void**)&model_buf, std::stoul(size));
                if(ret != 0) {
                    SAMPLE_AVP_NPU_LOG_ERROR("sample_avp_npu_malloc err.");
                    return;
                }
            }
        }

        auto success =content_reader(
            [&](const MultipartFormData& part) {
                if (part.name == "file_size") {
                    file_size = std::stoul(part.filename);
                    if (model_buf == NULL) {
                        auto ret = sample_avp_npu_malloc((void**)&model_buf, file_size);
                        if(ret != 0) {
                            SAMPLE_AVP_NPU_LOG_ERROR("sample_avp_npu_malloc err.");
                            return false;
                        }
                    }
                } else if (part.name == "model") {
                    filename = part.filename;
                }
                return true;
            },
            [&](const char* data, size_t len) {
                if (file_size == 0U) {
                    SAMPLE_AVP_NPU_LOG_ERROR("filesize err: %d.", file_size);
                    return false;
                }
                if(ptr_offset + len <= file_size) {
                    memcpy(model_buf + ptr_offset, data, len);
                    ptr_offset+=len;
                } else {
                    has_error = true;
                    SAMPLE_AVP_NPU_LOG_ERROR("get buf err: len: %d, offset: %d, filesize: %d", len, ptr_offset, file_size);
                    return false;
                }
                return true;
            }
        );
        if (!success || has_error) {
            res.status = 500;
            res.set_content("Failed to get model", "text/plain");
            return;
        }
        std::string modelId;
        int ret = load_model(modelId, filename, model_buf, file_size);
        responseJson["result"] = (ret != 0) ? "load_model fail." : "success";
        responseJson["model_id"] = modelId;
        res.set_content(responseJson.dump(4), "application/json");
        return;
    });

    svr.Get("/model/:model_id", [&](const Request& req, Response& res) {
        auto modelId = req.path_params.at("model_id");
        nlohmann::json modelInfo;
        get_model_info(modelId, modelInfo);
        res.set_content(modelInfo.dump(4), "application/json");
    });

    svr.Get("/files/one_file_path", [&](const Request& req, Response& res) {
        nlohmann::json responseJson = nlohmann::json({});
        auto it = req.headers.find("file_path");
        if (it == req.headers.end()) {
            res.status = 400;
            responseJson["result"] = "get file fail, file_path not set.";
            res.set_content(responseJson.dump(4), "application/json");
            return;
        }
        std::string file_name = it->second;
        SAMPLE_AVP_NPU_LOG_DEBUG("/files/one_file_path, file_name:%s", file_name.c_str());
        std::vector<std::pair<const char*,int>> outputs;
        get_file_data(file_name, outputs);
        unsigned int outSumSize = 0U;
        for (auto out: outputs) {
            outSumSize += out.second;
        }
        res.set_content_provider(
            outSumSize,
            "application/octet-stream",
            [&, outputs](size_t offset, size_t length, DataSink& sink) {
                (void)offset;
                (void)length;
                for (auto out : outputs) {
                    sink.write(out.first, out.second);
                    sample_avp_npu_free((void *)out.first);
                }
                return true;
            }
        );
    });

    svr.Put("/model/:model_id", [&](const Request& req, Response& res) {
        auto modelId = req.path_params.at("model_id");
        int input_num = 0;
        for (auto in : req.files) {
            update_input_buffer(modelId, in.second.content.data(), input_num);
            input_num++;
        }
        std::vector<std::pair<const char*,int>> outputs;
        inference(modelId, outputs);
        unsigned int outSumSize = 0U;
        for (auto out: outputs) {
            outSumSize += out.second;
        }
        res.set_content_provider(
            outSumSize,
            "application/octet-stream",
            [&, outputs](size_t offset, size_t length, DataSink& sink) {
                (void)offset;
                (void)length;
                for (auto out : outputs) {
                    sink.write(out.first, out.second);
                }
                return true;
            }
        );
        SAMPLE_AVP_NPU_LOG_DEBUG("put model output to client, outSumSize[%d].", outSumSize);
    });

    svr.Put("/model/perf/:model_id", [&](const Request& req, Response& res) {
        auto modelId = req.path_params.at("model_id");
        nlohmann::json perfInfo = nlohmann::json({});
        int ret = inference_with_perf(modelId, perfInfo);
        perfInfo["result"] = (ret != 0) ? "inference_with_perf fail." : "success";
        res.set_content(perfInfo.dump(4), "application/json");
    });

    svr.Put("/model/profiling/:model_id", [&](const Request& req, Response& res) {
        auto modelId = req.path_params.at("model_id");
        nlohmann::json profilingInfo = nlohmann::json({});
        inference_with_profiling(modelId, profilingInfo);
        res.set_content(profilingInfo.dump(4), "application/json");
    });

    svr.Put("/model/dump/:model_id", [&](const Request& req, Response& res) {
        auto modelId = req.path_params.at("model_id");
        int input_num = 0;
        for (auto in : req.files) {
            update_input_buffer(modelId, in.second.content.data(), input_num);
            input_num++;
        }

        nlohmann::json dumpInfo = nlohmann::json({});
        int ret = inference_with_dump(modelId, dumpInfo);
        dumpInfo["result"] = (ret != 0) ? "inference_with_dump fail" : "success";
        res.set_content(dumpInfo.dump(4), "application/json");
    });

    svr.Delete("/model/:model_id", [&](const Request& req, Response& res) {
        auto modelId = req.path_params.at("model_id");
        unload_model(modelId);
        nlohmann::json responseJson;
        responseJson["result"] = "finish";
        res.set_content(responseJson.dump(4), "application/json");
    });

    svr.Delete("/files/one_file_path", [&](const Request& req, Response& res) {
        auto it = req.headers.find("file_path");
        if (it == req.headers.end()) {
            res.status = 400;
            return;
        }
        std::string file_name = it->second;
        SAMPLE_AVP_NPU_LOG_INFO("DELETE /files/one_file_path, file_name:%s", file_name.c_str());
        nlohmann::json responseJson;
        if (remove(file_name.c_str()) != 0) {
            SAMPLE_AVP_NPU_LOG_ERROR("delete file[%s] fail.", file_name.c_str());
            responseJson["result"] = "delete file fail";
        } else {
            responseJson["result"] = "success";
        }
        res.set_content(responseJson.dump(4), "application/json");
    });

    // Match the request path against a regular expression
    // and extract its captures
    svr.Get(R"(/numbers/(\d+))", [&](const Request& req, Response& res) {
        auto numbers = req.matches[1];
        res.set_content(numbers, "text/plain");
    });

    // Capture the second segment of the request path as "id" path param
    svr.Get("/users/:id", [&](const Request& req, Response& res) {
        auto user_id = req.path_params.at("id");
        res.set_content(user_id, "text/plain");
    });

    // Extract values from HTTP headers and URL query params
    svr.Get("/body-header-param", [](const Request& req, Response& res) {
        if (req.has_header("Content-Length")) {
            auto val = req.get_header_value("Content-Length");
        }
        if (req.has_param("key")) {
            auto val = req.get_param_value("key");
        }
        res.set_content(req.body, "text/plain");
    });

    // If the handler takes time to finish, you can also poll the connection state
    // svr.Get("/task", [&](const Request& req, Response& res) {
    //   const char * result = nullptr;
    //   process.run(); // for example, starting an external process
    //   while (result == nullptr) {
    //     sleep(1);
    //     if (req.is_connection_closed()) {
    //       process.kill(); // kill the process
    //       return;
    //     }
    //     result = process.stdout(); // != nullptr if the process finishes
    //   }
    //   res.set_content(result, "text/plain");
    // });

    SAMPLE_AVP_NPU_LOG_INFO("Listen on port %d", s_ListenPort);
    svr.listen("0.0.0.0", s_ListenPort);
}
