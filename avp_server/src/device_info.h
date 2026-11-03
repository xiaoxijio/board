#ifndef AVP_SERVER_DEVICE_INFO_H
#define AVP_SERVER_DEVICE_INFO_H

#include <json.hpp>

typedef enum {
    V100,
    V200,
    Unknown,
} PlatformType;


int GetDeviceInfo(nlohmann::json& info);
int GetVersionInfo(nlohmann::json& info);


#endif
