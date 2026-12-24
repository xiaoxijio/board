#include "bevdet.h"
#include "ot_avp_npu_rts.h"
#include "ot_smr.h"
#include "platform_utils.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>
#include <utility>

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

static void alloc_cached_buf(void **ptr, ot_phys_addr *phy, size_t size) {
    ot_smr_alloc_attr a{};
    a.len = (ot_u32)size;
    a.align = 1;
    strncpy(a.region_name, "anony", OT_SMR_REGION_NAME_LEN_MAX - 1);
    strncpy(a.chunk_name, "npu_sample", OT_SMR_CHUNK_NAME_MAX - 1);
    check(ot_smr_alloc(&a, phy), "smr alloc");
    check(ot_smr_mmap(*phy, a.len, OT_TRUE, ptr), "smr mmap cached");
    memset(*ptr, 0, size);
}
static void free_cached_buf(void *ptr) {
    if (!ptr)
        return;
    ot_phys_addr phy = 0;
    if (ot_smr_virt2phy(ptr, &phy) == 0) {
        (void)ot_smr_munmap(ptr);
        (void)ot_smr_free(phy);
    }
}
struct Tensor {
    ot_phys_addr phy = 0;
    void *data = nullptr;
    ot_avp_npu_shape shape{};
    ot_avp_data_type dtype{};
    uint32_t size = 0, stride = 0;
    size_t rows = 1, width = 0;
    std::string name;
    ~Tensor() { free_cached_buf(data); }
    size_t numel() const { return rows * width; }
    Json describe() const {
        return {{"name", name},
                {"shape", std::vector<int>(shape.dims, shape.dims + shape.dim_size)},
                {"stride", stride},
                {"dtype", int(dtype)}};
    }
};
static void flatten_shape(Tensor &t) {
    if (t.shape.dim_size <= 0)
        throw std::runtime_error("Invalid tensor shape: " + t.name);
    t.rows = 1;
    for (int d = 0; d + 1 < t.shape.dim_size; ++d)
        t.rows *= t.shape.dims[d];
    t.width = t.shape.dims[t.shape.dim_size - 1];
    const size_t elem = ot_avp_npu_data_type_size(t.dtype) / 8;
    if (!t.width || t.width * elem > t.stride || t.rows * t.stride > t.size)
        throw std::runtime_error("Invalid tensor stride: " + t.name);
}
struct Slot {
    std::vector<std::unique_ptr<Tensor>> in, out;
    std::vector<std::vector<float>> dense_f32;
    std::vector<std::vector<uint8_t>> dense_u8;
    double trigger_time = 0;
    bool has_result = false;
};
struct NpuRunner::Impl {
    bool media = false, init = false;
    bool async_mode = false;
    ot_avp_handle handle = nullptr;
    ot_avp_npu_dataset *input = nullptr, *output = nullptr;
    Slot slots[2];
    int bound_slot = -1;
    std::map<std::string, int> in_index;
    int image_index = -1;
    std::vector<std::string> geom_names;
    ~Impl() {
        if (input)
            ot_avp_npu_destroy_dataset(input);
        if (output)
            ot_avp_npu_destroy_dataset(output);
        slots[0] = Slot();
        slots[1] = Slot();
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
static void bind_slot(NpuRunner::Impl *p, int slot);

NpuRunner::NpuRunner(const std::string &model, const Json &cfg, unsigned cores) : impl(new Impl) {
    auto &p = *impl;
    p.async_mode = cfg.value("async", true);
    check(sample_avp_npu_media_system_init(), "SMR init");
    p.media = true;
    ot_avp_npu_config c{};
    c.core_ids = cores;
    c.log_level = 3;
    c.thread_num = p.async_mode ? 1 : 0;  // 异步推理必须 > 0
    check(ot_avp_npu_init(&c), "NPU init");
    p.init = true;
    check(ot_avp_npu_load_model(model.c_str(), &p.handle), "Load ORTM");
    uint32_t ni = 0, no = 0;
    check(ot_avp_npu_get_input_num(p.handle, &ni), "Input count");
    check(ot_avp_npu_get_output_num(p.handle, &no), "Output count");
    if (!cfg.contains("inputs") || !cfg.contains("outputs") || !cfg.contains("geometry_inputs") ||
        !cfg.contains("input_order"))
        throw std::runtime_error("Config missing inputs/outputs/geometry_inputs/input_order");
    const auto &order = cfg["input_order"];
    if (ni != cfg["inputs"].size() || no != cfg["outputs"].size() || ni != order.size())
        throw std::runtime_error("ORTM input/output count does not match config");
    p.input = ot_avp_npu_create_input_dataset(p.handle);
    p.output = ot_avp_npu_create_output_dataset(p.handle);
    if (!p.input || !p.output)
        throw std::runtime_error("Create datasets failed");

    // 两个 slot 的独立输入/输出缓冲，用于异步 NPU 与 CPU 预处理/后处理重叠
    for (int slot = 0; slot < 2; slot++) {
        auto &S = p.slots[slot];
        for (int side = 0; side < 2; side++)
            for (uint32_t i = 0; i < (side ? no : ni); i++) {
                std::unique_ptr<Tensor> t(new Tensor);
                char name[1024] = {};
                if (side) {
                    check(ot_avp_npu_get_output_shape_by_index(p.handle, i, &t->shape), "Output shape");
                    check(ot_avp_npu_get_output_dtype_by_index(p.handle, i, &t->dtype), "Output dtype");
                    t->stride = ot_avp_npu_get_output_default_stride(p.handle, i);
                    t->size = ot_avp_npu_get_output_size_by_index(p.handle, i);
                    check(ot_avp_npu_get_output_name_by_index(p.handle, i, name, sizeof(name)),
                          "Output name");
                    t->name = name;
                    if (!cfg["outputs"].contains(t->name) ||
                        cfg["outputs"][t->name] != t->describe()["shape"])
                        throw std::runtime_error("Output incompatible with config: " + t->name);
                    Json dtypes = cfg.contains("output_dtypes") ? cfg["output_dtypes"] : Json::object();
                    const std::string want =
                        dtypes.contains(t->name) ? dtypes[t->name].get<std::string>() : "float32";
                    if (want == "int32") {
                        if (t->dtype != OT_AVP_DTYPE_INT32)
                            throw std::runtime_error("Expected INT32 output: " + t->name);
                    } else if (want == "uint8") {
                        if (t->dtype != OT_AVP_DTYPE_UINT8)
                            throw std::runtime_error("Expected UINT8 output: " + t->name);
                    } else if (want == "float16") {
                        if (t->dtype != OT_AVP_DTYPE_F16)
                            throw std::runtime_error("Expected F16 output: " + t->name);
                    } else if (t->dtype != OT_AVP_DTYPE_F32 && t->dtype != OT_AVP_DTYPE_F16) {
                        throw std::runtime_error("Unsupported output dtype: " + t->name);
                    }
                } else {
                    check(ot_avp_npu_get_input_shape_by_index(p.handle, i, &t->shape), "Input shape");
                    check(ot_avp_npu_get_input_dtype_by_index(p.handle, i, &t->dtype), "Input dtype");
                    t->stride = ot_avp_npu_get_input_default_stride(p.handle, i);
                    t->size = ot_avp_npu_get_input_size_by_index(p.handle, i);
                    t->name = order[i].get<std::string>();
                    if (!cfg["inputs"].contains(t->name) ||
                        cfg["inputs"][t->name] != t->describe()["shape"])
                        throw std::runtime_error("Input incompatible with config: " + t->name);
                    if (t->dtype != OT_AVP_DTYPE_F32)
                        throw std::runtime_error("Expected F32 input: " + t->name);
                    if (slot == 0)
                        p.in_index[t->name] = int(i);
                }
                flatten_shape(*t);
                alloc_cached_buf(&t->data, &t->phy, t->size);
                (side ? S.out : S.in).push_back(std::move(t));
            }
        S.dense_f32.resize(S.out.size());
        S.dense_u8.resize(S.out.size());
        for (size_t i = 0; i < S.out.size(); ++i)
            if (S.out[i]->dtype == OT_AVP_DTYPE_F16)
                S.dense_f32[i].resize(S.out[i]->numel());
    }
    if (!p.in_index.count("img"))
        throw std::runtime_error("ORTM missing img input");
    p.image_index = p.in_index.at("img");
    for (auto &n : cfg["geometry_inputs"]) {
        std::string name = n.get<std::string>();
        if (!p.in_index.count(name))
            throw std::runtime_error("ORTM missing geometry input: " + name);
        p.geom_names.push_back(name);
    }
}
static void bind_slot(NpuRunner::Impl *p, int slot) {
    if (p->bound_slot == slot)
        return;
    auto &S = p->slots[slot];
    for (size_t i = 0; i < S.in.size(); ++i)
        check(ot_avp_npu_set_buffer(p->input, i, (ot_u8 *)S.in[i]->data, 0, S.in[i]->size,
                                    S.in[i]->stride), "Set input buffer");
    for (size_t i = 0; i < S.out.size(); ++i)
        check(ot_avp_npu_set_buffer(p->output, i, (ot_u8 *)S.out[i]->data, 0, S.out[i]->size,
                                    S.out[i]->stride), "Set output buffer");
    p->bound_slot = slot;
}
NpuRunner::~NpuRunner() = default;
std::vector<std::string> NpuRunner::names() const {
    std::vector<std::string> n;
    for (auto &t : impl->slots[0].out)
        n.push_back(t->name);
    return n;
}
Json NpuRunner::descriptors() const {
    Json d = Json::array();
    for (auto &t : impl->slots[0].out)
        d.push_back(t->describe());
    return d;
}
Json NpuRunner::input_descriptors() const {
    Json d = Json::array();
    for (auto &t : impl->slots[0].in)
        d.push_back(t->describe());
    return d;
}
float *NpuRunner::image_ptr(int slot) {
    auto &p = *impl;
    auto &t = p.slots[slot].in[p.image_index];
    if (t->stride != t->width * sizeof(float))
        throw std::runtime_error("img input must be contiguous");
    return static_cast<float *>(t->data);
}
static void copy_float_input(Tensor &t, const std::vector<float> &src) {
    if (src.size() != t.numel())
        throw std::runtime_error("Input size mismatch for " + t.name + ": got " +
                                 std::to_string(src.size()) + ", expected " +
                                 std::to_string(t.numel()));
    if (t.stride == t.width * sizeof(float)) {
        std::memcpy(t.data, src.data(), src.size() * sizeof(float));
    } else {
        for (size_t r = 0; r < t.rows; ++r)
            std::memcpy((char *)t.data + r * t.stride, src.data() + r * t.width,
                        t.width * sizeof(float));
    }
}
void NpuRunner::prepare_slot(int slot, const std::vector<std::vector<float>> &geometry,
                             Timings &timing) {
    auto &p = *impl;
    if (geometry.size() != p.geom_names.size())
        throw std::runtime_error("Geometry input count mismatch");
    auto &S = p.slots[slot];
    double copy = now_ms();
    for (size_t k = 0; k < geometry.size(); ++k)
        copy_float_input(*S.in[p.in_index.at(p.geom_names[k])], geometry[k]);
    // img 由 preprocess 原地写入 slot 输入缓冲；几何刚拷贝。执行前 flush 写回 DDR。
    for (auto &t : S.in)
        check(ot_smr_flush_cache(t->phy, t->size), "flush input");
    timing.input_copy = now_ms() - copy;
}
std::vector<OutputView> NpuRunner::make_views(int slot, Timings &timing) {
    auto &p = *impl;
    auto &S = p.slots[slot];
    double t = now_ms();
    for (auto &o : S.out)
        check(ot_smr_flush_cache(o->phy, o->size), "flush output");
    std::vector<OutputView> result;
    result.reserve(S.out.size());
    for (size_t k = 0; k < S.out.size(); ++k) {
        auto &o = *S.out[k];
        OutputView v;
        v.name = o.name;
        v.count = o.numel();
        const size_t elem = ot_avp_npu_data_type_size(o.dtype) / 8;
        if (o.stride != o.width * elem)
            throw std::runtime_error("Non-contiguous output unsupported: " + o.name);
        if (o.dtype == OT_AVP_DTYPE_F32) {
            // 双 slot 独立缓冲：直接指向已 flush/invalidate 的 cache 映射，
            // 在 postprocess 完成前不会被下一次 trigger（另一个 slot）覆盖。
            v.fdata = static_cast<const float *>(o.data);
        } else if (o.dtype == OT_AVP_DTYPE_UINT8) {
            v.is_uint8 = true;
            v.udata = static_cast<const uint8_t *>(o.data);
        } else if (o.dtype == OT_AVP_DTYPE_F16) {
            auto &dst = S.dense_f32[k];
            const uint16_t *src = static_cast<const uint16_t *>(o.data);
            for (size_t x = 0; x < dst.size(); ++x)
                dst[x] = half(src[x]);
            v.fdata = dst.data();
        } else {
            throw std::runtime_error("Unsupported output dtype for " + o.name);
        }
        result.push_back(std::move(v));
    }
    timing.output_copy = now_ms() - t;
    S.has_result = true;
    return result;
}
std::vector<OutputView> NpuRunner::execute_sync(int slot,
                                                const std::vector<std::vector<float>> &geometry,
                                                unsigned warmup, unsigned repeat, Timings &timing) {
    auto &p = *impl;
    auto &S = p.slots[slot];
    prepare_slot(slot, geometry, timing);
    bind_slot(&p, slot);
    if (warmup) {
        for (unsigned k = 0; k < warmup; k++)
            check(ot_avp_npu_execute(p.handle, p.input, p.output), "Warmup");
        for (auto &o : S.out)
            check(ot_smr_flush_cache(o->phy, o->size), "flush output");
    }
    for (unsigned k = 0; k < repeat; k++) {
        double start = now_ms();
        check(ot_avp_npu_execute(p.handle, p.input, p.output), "Execute");
        timing.execute.push_back(now_ms() - start);
    }
    S.trigger_time = 0;
    return make_views(slot, timing);
}
void NpuRunner::trigger(int slot) {
    auto &p = *impl;
    bind_slot(&p, slot);
    p.slots[slot].trigger_time = now_ms();
    check(ot_avp_npu_trigger(p.handle, p.input, p.output), "Trigger async");
}
double NpuRunner::wait_slot(int slot) {
    auto &p = *impl;
    check(ot_avp_npu_wait(p.handle, -1), "Wait async");
    return now_ms() - p.slots[slot].trigger_time;
}
