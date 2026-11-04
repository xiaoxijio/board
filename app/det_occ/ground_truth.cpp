#include "det_occ.h"
#include "zlib.h"
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <regex>
#include <stdexcept>
static uint16_t u16(const uint8_t *p) {
    return p[0] | (p[1] << 8);
}
static uint32_t u32(const uint8_t *p) {
    return uint32_t(u16(p)) | (uint32_t(u16(p + 2)) << 16);
}
struct Npy {
    std::vector<uint8_t> data;
    std::vector<int> shape;
};
static Npy npy(const std::vector<uint8_t> &b) {
    if (b.size() < 12 || memcmp(b.data(), "\x93NUMPY", 6))
        throw std::runtime_error("Invalid NPY array");
    size_t base = b[6] == 1 ? 10 : 12, len = b[6] == 1 ? u16(b.data() + 8) : u32(b.data() + 8);
    if (base + len > b.size())
        throw std::runtime_error("Truncated NPY");
    std::string header((const char *)b.data() + base, len);
    if (header.find("'|u1'") == std::string::npos && header.find("'|b1'") == std::string::npos &&
        header.find("'uint8'") == std::string::npos && header.find("'bool'") == std::string::npos)
        throw std::runtime_error("Expected uint8/bool GT");
    if (header.find("True") != std::string::npos)
        throw std::runtime_error("Fortran-order GT unsupported");
    std::smatch m;
    if (!std::regex_search(header, m, std::regex("shape['\\\"]?\\s*:\\s*\\(([^)]*)\\)")))
        throw std::runtime_error("NPY shape missing");
    Npy r;
    std::string dims = m[1];
    std::regex number("[0-9]+");
    for (auto i = std::sregex_iterator(dims.begin(), dims.end(), number);
         i != std::sregex_iterator(); i++)
        r.shape.push_back(std::stoi(i->str()));
    r.data.assign(b.begin() + base + len, b.end());
    size_t expected = 1;
    for (int n : r.shape)
        expected *= n;
    if (expected != r.data.size())
        throw std::runtime_error("NPY shape/size mismatch");
    return r;
}
static std::map<std::string, Npy> read_npz(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("Cannot read GT " + path);
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), {});
    if (b.size() < 22)
        throw std::runtime_error("Truncated ZIP");
    size_t end = b.size() - 22;
    while (u32(b.data() + end) != 0x06054b50) {
        if (!end || b.size() - end > 65557)
            throw std::runtime_error("ZIP directory missing");
        end--;
    }
    uint16_t count = u16(b.data() + end + 10);
    size_t pos = u32(b.data() + end + 16);
    std::map<std::string, Npy> result;
    for (int k = 0; k < count; k++) {
        if (pos + 46 > b.size() || u32(b.data() + pos) != 0x02014b50)
            throw std::runtime_error("Invalid ZIP directory");
        auto *p = b.data() + pos;
        uint16_t method = u16(p + 10), nl = u16(p + 28), el = u16(p + 30), cl = u16(p + 32);
        uint32_t packed = u32(p + 20), size = u32(p + 24), offset = u32(p + 42);
        if (pos + 46 + nl + el + cl > b.size())
            throw std::runtime_error("Truncated ZIP entry");
        std::string name((const char *)p + 46, nl);
        pos += 46 + nl + el + cl;
        if (name != "semantics.npy" && name != "mask_camera.npy")
            continue;
        if (size > 200 * 200 * 16 + 1024 || offset + 30 > b.size() ||
            u32(b.data() + offset) != 0x04034b50)
            throw std::runtime_error("Invalid GT ZIP entry");
        size_t start = offset + 30 + u16(b.data() + offset + 26) + u16(b.data() + offset + 28);
        if (start + packed > b.size())
            throw std::runtime_error("Truncated GT ZIP payload");
        std::vector<uint8_t> raw(size);
        if (method == 0) {
            if (packed != size)
                throw std::runtime_error("Stored ZIP size mismatch");
            memcpy(raw.data(), b.data() + start, size);
        } else if (method == 8) {
            static void *lib = dlopen("libz.so.1", RTLD_NOW);
            if (!lib)
                throw std::runtime_error("Board libz.so.1 unavailable");
            auto init = (int (*)(z_streamp, int, const char *, int))dlsym(lib, "inflateInit2_");
            auto inflate_fn = (int (*)(z_streamp, int))dlsym(lib, "inflate");
            auto finish = (int (*)(z_streamp))dlsym(lib, "inflateEnd");
            if (!init || !inflate_fn || !finish)
                throw std::runtime_error("Invalid zlib symbols");
            z_stream stream{};
            stream.next_in = b.data() + start;
            stream.avail_in = packed;
            stream.next_out = raw.data();
            stream.avail_out = size;
            if (init(&stream, -15, ZLIB_VERSION, sizeof(stream)) != Z_OK)
                throw std::runtime_error("zlib init failed");
            int rc = inflate_fn(&stream, Z_FINISH);
            finish(&stream);
            if (rc != Z_STREAM_END || stream.total_out != size)
                throw std::runtime_error("GT inflate failed");
        } else
            throw std::runtime_error("Unsupported ZIP compression");
        result[name] = npy(raw);
    }
    return result;
}
GroundTruth load_gt(const std::string &path, const Json &cfg) {
    auto arrays = read_npz(path);
    auto &labels = arrays.at("semantics.npy");
    auto &mask = arrays.at("mask_camera.npy");
    int dz = cfg["occ"]["dz"], a = cfg["occ"]["crop"][0], b = cfg["occ"]["crop"][1], side = b - a;
    if (labels.shape != std::vector<int>{200, 200, dz} || mask.shape != labels.shape)
        throw std::runtime_error("Expected original Occ3D 200x200x16 arrays");
    GroundTruth gt;
    gt.labels.resize(side * side * dz);
    gt.mask.resize(gt.labels.size());
    for (int x = 0; x < side; x++)
        for (int y = 0; y < side; y++)
            for (int z = 0; z < dz; z++) {
                size_t src = ((x + a) * 200 + y + a) * dz + z, dst = (x * side + y) * dz + z;
                gt.labels[dst] = labels.data[src];
                gt.mask[dst] = mask.data[src] && labels.data[src] < 18;
            }
    return gt;
}
