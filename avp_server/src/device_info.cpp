#include "device_info.h"
#include "err_code.h"
#include <fstream>
#include <regex>
#include <sys/stat.h>

#ifndef OT_AVP_NPU_BOARD_VERSION
#define OT_AVP_NPU_BOARD_VERSION  "0.0.0"
#endif

static std::map<PlatformType, std::string> PLATFORM_NAMES = {
    {V100, "V100"},
    {V200, "V200"},
    {Unknown, "Unknown"},
};

std::string GetPlatformName(PlatformType t) {
    return PLATFORM_NAMES.at(t);
}

PlatformType GetPlatform() {
    struct stat buffer;
    if (stat("/proc/umap", &buffer) == 0) {
        return V100;
    } else if (stat("/proc/omp", &buffer) == 0) {
        return V200;
    } else {
        return Unknown;
    }
}

static PlatformType s_Platform = Unknown;

static int GetNpuInfo(nlohmann::json& npuInfo) {
    int coreCnt = 0;
    std::string procPath("/proc/");
    if (s_Platform == V100) {
        procPath = procPath + "umap/avp_npu";
        coreCnt = 1;
    } else if (s_Platform == V200) {
        procPath = procPath + "omp/ot_avp_npu";
    }
    std::vector<int> coreUtils;
    std::ifstream procStream(procPath);
    std::string line;
    while (std::getline(procStream, line)) {
        // only v200 has multi core
        if (s_Platform == V200 && line.find("core_cnt") != std::string::npos) {
            procStream >> coreCnt;
        }
        if (coreCnt > 0 && line.find("hw_utilization") != std::string::npos) {
            int util = -1;
            if (s_Platform == V100) {
                int tmpVal = 0;
                procStream >> tmpVal;
                procStream >> tmpVal;
                procStream >> tmpVal;
                procStream >> tmpVal;
            }
            procStream >> util;
            coreUtils.push_back(util);
        }
    }
    npuInfo["core_cnt"] = coreCnt;
    npuInfo["info"] = nlohmann::json::array();
    for (int i = 0; i < coreCnt; i++) {
        nlohmann::json coreInfo;
        coreInfo["hw_utilization"] = coreUtils[i];
        npuInfo["info"].push_back(coreInfo);
    }
    return SUCCESS;
}

int GetDeviceInfo(nlohmann::json& info) {
    s_Platform = GetPlatform();
    info["platform"] = GetPlatformName(s_Platform);
    info["npu_info"] = nlohmann::json({});
    int ret = GetNpuInfo(info["npu_info"]);
    if (ret != SUCCESS) {
        info["result"] = "fail to get npu info";
    }
    return SUCCESS;
}

int GetVersionInfo(nlohmann::json& info)
{
    s_Platform = GetPlatform();
    std::string procPath("/proc/");
    if (s_Platform == V100) {
        procPath = procPath + "umap/avp_npu";
    } else if (s_Platform == V200) {
        procPath = procPath + "omp/ot_avp_npu";
    }
    std::string ko_version;
    std::ifstream procStream(procPath);
    std::string line;
    while (std::getline(procStream, line)) {
        if (line.find("Version:") != std::string::npos) {
            std::regex pattern;
            if (s_Platform == V100) {
                std::regex tmp(R"(V(\d+\.\d+\.\d+(?:\.\d+)?))");
                pattern = tmp;
            } else if (s_Platform == V200) {
                std::regex tmp(R"(v(\d+\.\d+\.\d+))");
                pattern = tmp;
            }
            std::smatch match;
            if (std::regex_search(line, match, pattern)) {
                ko_version = match[1];
            }
        }
    }

    info["ko_version"] = (s_Platform == V100) ? OT_AVP_NPU_BOARD_VERSION : ko_version;
    info["drv_version"] = OT_AVP_NPU_BOARD_VERSION;

    return SUCCESS;
}

