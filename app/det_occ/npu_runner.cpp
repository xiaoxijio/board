#include "det_occ.h"
#include "ot_avp_npu_rts.h"
#include "platform_utils.h"
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
static void check(int code, const std::string &action) {
    if (code)
        throw std::runtime_error(action + ": " + std::to_string(code));
}
double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
void save_json(const std::string &p, const Json &j) {
    std::ofstream f(p);
    if (!f)
        throw std::runtime_error("Cannot write " + p);
    f << j.dump(2) << "\n";
    if (!f)
        throw std::runtime_error("Write failed " + p);
}
struct Tensor {
    void *data = nullptr;
    ot_avp_npu_shape shape{};
    ot_avp_data_type dtype{};
    uint32_t size = 0, stride = 0;
    size_t rows = 1, width = 0;
    std::string name;
    ~Tensor() {
        if (data)
            sample_avp_npu_free(data);
    }
    Json describe() const {
        return {{"name", name},
                {"shape", std::vector<int>(shape.dims, shape.dims + shape.dim_size)},
                {"stride", stride},
                {"dtype", int(dtype)}};
    }
};
struct NpuRunner::Impl {
    bool media = false, init = false, first = true;
    ot_avp_handle handle = nullptr;
    ot_avp_npu_dataset *input = nullptr, *output = nullptr;
    std::vector<std::unique_ptr<Tensor>> in, out;
    ~Impl() {
        if (input)
            ot_avp_npu_destroy_dataset(input);
        if (output)
            ot_avp_npu_destroy_dataset(output);
        in.clear();
        out.clear();
        if (handle)
            ot_avp_npu_unload_model(handle);
        if (init)
            ot_avp_npu_deinit();
        if (media)
            sample_avp_npu_media_system_deinit();
    }
};
static float half(uint16_t h) {
    unsigned e = (h >> 10) & 31, m = h & 1023;
    float x = e == 31 ? (m ? NAN : INFINITY)
                      : (e ? std::ldexp(float(m + 1024), int(e) - 25) : std::ldexp(float(m), -24));
    return (h & 32768) ? -x : x;
}
NpuRunner::NpuRunner(const std::string &model, const Json &cfg, unsigned cores) : impl(new Impl) {
    auto &p = *impl;
    check(sample_avp_npu_media_system_init(), "SMR init");
    p.media = true;
    ot_avp_npu_config c{};
    c.core_ids = cores;
    c.log_level = 3;
    check(ot_avp_npu_init(&c), "NPU init");
    p.init = true;
    check(ot_avp_npu_load_model(model.c_str(), &p.handle), "Load ORTM");
    uint32_t ni = 0, no = 0;
    check(ot_avp_npu_get_input_num(p.handle, &ni), "Input count");
    check(ot_avp_npu_get_output_num(p.handle, &no), "Output count");
    if (ni != 1 || no != 7)
        throw std::runtime_error("Expected single-input seven-output G6 model");
    p.input = ot_avp_npu_create_input_dataset(p.handle);
    p.output = ot_avp_npu_create_output_dataset(p.handle);
    if (!p.input || !p.output)
        throw std::runtime_error("Create datasets failed");
    for (int side = 0; side < 2; side++)
        for (uint32_t i = 0; i < (side ? no : ni); i++) {
            std::unique_ptr<Tensor> t(new Tensor);
            if (side) {
                check(ot_avp_npu_get_output_shape_by_index(p.handle, i, &t->shape), "Output shape");
                check(ot_avp_npu_get_output_dtype_by_index(p.handle, i, &t->dtype), "Output dtype");
                t->stride = ot_avp_npu_get_output_default_stride(p.handle, i);
                t->size = ot_avp_npu_get_output_size_by_index(p.handle, i);
                char name[1024] = {};
                check(ot_avp_npu_get_output_name_by_index(p.handle, i, name, sizeof(name)),
                      "Output name");
                t->name = name;
                if (!cfg["outputs"].contains(t->name) ||
                    cfg["outputs"][t->name] != t->describe()["shape"])
                    throw std::runtime_error("Output incompatible with config: " + t->name);
            } else {
                check(ot_avp_npu_get_input_shape_by_index(p.handle, i, &t->shape), "Input shape");
                check(ot_avp_npu_get_input_dtype_by_index(p.handle, i, &t->dtype), "Input dtype");
                t->stride = ot_avp_npu_get_input_default_stride(p.handle, i);
                t->size = ot_avp_npu_get_input_size_by_index(p.handle, i);
                t->name = "img";
                if (t->describe()["shape"] != cfg["input_shape"])
                    throw std::runtime_error("Input incompatible with config");
            }
            if (t->shape.dim_size != 4 || (!side && t->dtype != OT_AVP_DTYPE_F32) ||
                (side && t->dtype != OT_AVP_DTYPE_F32 && t->dtype != OT_AVP_DTYPE_F16))
                throw std::runtime_error("Unsupported tensor rank or dtype");
            t->width = t->shape.dims[3];
            for (int d = 0; d < 3; d++)
                t->rows *= t->shape.dims[d];
            if (!t->width || t->width * (ot_avp_npu_data_type_size(t->dtype) / 8) > t->stride ||
                t->rows * t->stride > t->size)
                throw std::runtime_error("Invalid tensor stride");
            check(sample_avp_npu_malloc(&t->data, t->size), "Allocate tensor");
            check(ot_avp_npu_set_buffer(side ? p.output : p.input, i, (ot_u8 *)t->data, 0, t->size,
                                        t->stride),
                  "Set buffer");
            (side ? p.out : p.in).push_back(std::move(t));
        }
}
NpuRunner::~NpuRunner() = default;
std::vector<std::string> NpuRunner::names() const {
    std::vector<std::string> n;
    for (auto &t : impl->out)
        n.push_back(t->name);
    return n;
}
Json NpuRunner::descriptors() const {
    Json d = Json::array();
    for (auto &t : impl->out)
        d.push_back(t->describe());
    return d;
}
std::vector<std::vector<float>> NpuRunner::execute(const std::vector<float> &image, unsigned warmup,
                                                   unsigned repeat, Timings &timing) {
    auto &p = *impl;
    auto &t = *p.in[0];
    if (image.size() != t.rows * t.width)
        throw std::runtime_error("Image tensor size mismatch");
    double copy = now_ms();
    for (size_t r = 0; r < t.rows; r++)
        memcpy((char *)t.data + r * t.stride, image.data() + r * t.width, t.width * 4);
    timing.input_copy = now_ms() - copy;
    if (p.first) {
        for (unsigned k = 0; k < warmup; k++)
            check(ot_avp_npu_execute(p.handle, p.input, p.output), "Warmup");
        p.first = false;
    }
    for (unsigned k = 0; k < repeat; k++) {
        double start = now_ms();
        check(ot_avp_npu_execute(p.handle, p.input, p.output), "Execute");
        timing.execute.push_back(now_ms() - start);
    }
    copy = now_ms();
    std::vector<std::vector<float>> result;
    for (auto &q : p.out) {
        auto &o = *q;
        std::vector<float> dense(o.rows * o.width);
        if (o.dtype == OT_AVP_DTYPE_F32 && o.stride == o.width * 4)
            memcpy(dense.data(), o.data, dense.size() * 4);
        else
            for (size_t r = 0; r < o.rows; r++) {
                const char *row = (const char *)o.data + r * o.stride;
                if (o.dtype == OT_AVP_DTYPE_F32)
                    memcpy(dense.data() + r * o.width, row, o.width * 4);
                else
                    for (size_t x = 0; x < o.width; x++)
                        dense[r * o.width + x] = half(((const uint16_t *)row)[x]);
            }
        result.push_back(std::move(dense));
    }
    timing.output_copy = now_ms() - copy;
    return result;
}
