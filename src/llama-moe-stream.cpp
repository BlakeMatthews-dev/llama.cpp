#include "llama-moe-stream.h"

#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cuda.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

bool stream_env_int(const char * name, int64_t & out) {
    const char * v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    out = std::atoll(v);
    return true;
}

bool stream_is_host_weight(const ggml_tensor * t) {
    return t != nullptr && t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// the layers of a group share the expert tensor layout, so one set of banks fits them all
bool stream_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

} // namespace

llama_moe_stream_config llama_moe_stream_config::from_env() {
    llama_moe_stream_config cfg;

    int64_t v = 0;
    if (stream_env_int("LLAMA_STREAM_EXPERTS", v)) {
        cfg.n_buffers = (int32_t) std::min(std::max(v, (int64_t) 1), (int64_t) 8);
    }
    if (stream_env_int("LLAMA_STREAM_MIN_TOKENS", v)) {
        cfg.min_tokens = std::max(v, (int64_t) 0);
    }
    if (stream_env_int("LLAMA_STREAM_STAGING_MIB", v)) {
        cfg.staging_mib = std::max(v, (int64_t) 0);
    }
    if (stream_env_int("LLAMA_STREAM_PIN_MIB", v)) {
        cfg.pin_mib = std::max(v, (int64_t) 0);
    }
    if (const char * b = std::getenv("LLAMA_STREAM_BACKEND")) {
        cfg.cpu_backend = std::strcmp(b, "cpu") == 0;
    }

    return cfg;
}

struct llama_moe_streamer::impl {
    // one set of banks per distinct expert tensor layout (dynamic quantizations mix types per layer)
    struct group {
        std::vector<ggml_tensor *> ref;   // the expert tensors of the reference layer, in the order of the banks
        size_t expert_bytes = 0;          // the bytes of one layer's experts of this layout
        std::vector<ggml_tensor *> banks; // [n_experts * n_buffers], experts-major
        size_t n_layers = 0;
    };

    struct layer {
        bool ok = false;                 // the layer streams
        int32_t ig = -1;                 // its layout group
        llama_moe_stream_tensors tensors; // views of the banks of slot il % n_buffers
        std::vector<ggml_tensor *> experts; // the layer's own expert tensors, in the order of the banks
        std::vector<ggml_tensor *> views;   // the same views in the order of the experts
        std::vector<const uint8_t *> src;   // host source of each view (pinned copy, or the model data in cpu mode)
    };

    llama_moe_stream_config cfg;

    bool ok = false;
    bool cpu_mode = false; // staging on the CPU with memcpy copies (LLAMA_STREAM_BACKEND=cpu)

    size_t n_layer = 0;
    int32_t n_buffers = 0;
    size_t n_streamed = 0;

    ggml_backend_t backend = nullptr;   // the device that computes the streamed matmuls (cuda mode)
    ggml_backend_dev_t dev = nullptr;
    ggml_backend_buffer_type_t buft = nullptr; // its buffer type, used for the staging buffer

    std::vector<layer> layers;
    std::vector<group> groups;

    // the banks, bound to the staging buffer so that the layer views alias device memory as weights
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;      // the staging buffer
    size_t buf_size = 0;

    // pinned host copies of the expert tensors of each streamed layer (cuda mode), one buffer per layer
    std::vector<ggml_backend_buffer_ptr> host;
    size_t host_bytes = 0;

    // one backend with its own stream per staging buffer: the copy of layer il goes on stream il % n_buffers,
    // so waiting for that stream only waits for that copy (the prefetched copy of il + n_buffers - 1 runs
    // on the other streams)
    std::vector<ggml_backend_t> copy_backends;

    // fill schedule state, driven by the markers of the current graph evaluation
    int64_t last_marker = -1;
    int64_t issued_upto = 0; // the next layer whose copy has not been issued yet

    // stats
    size_t n_copies = 0;
    size_t bytes_copied = 0;
    int64_t t_wait_us = 0;
    double h2d_gib_s = 0.0;

    ~impl() {
        for (ggml_backend_t b : copy_backends) {
            ggml_backend_free(b);
        }
        if (n_copies > 0) {
            LLAMA_LOG_INFO("%s: streaming experts: %zu layer fills, %.2f GiB copied, %.1f ms spent waiting for the copies\n",
                __func__, n_copies, bytes_copied/1024.0/1024.0/1024.0, t_wait_us/1000.0);
        }
    }

    void sync_copy(int64_t il) {
        const int64_t t0 = ggml_time_us();
        ggml_backend_synchronize(copy_backends[il % n_buffers]);
        t_wait_us += ggml_time_us() - t0;
    }

    // copy the experts of layer il into its staging slot, on the stream il % n_buffers
    void issue_copy(int64_t il) {
        layer & l = layers[il];
        const int32_t slot = il % n_buffers;
        for (size_t k = 0; k < l.views.size(); ++k) {
            const size_t size = ggml_nbytes(l.views[k]);
            if (cpu_mode) {
                std::memcpy(l.views[k]->data, l.src[k], size);
            } else {
                ggml_backend_tensor_set_async(copy_backends[slot], l.views[k], l.src[k], 0, size);
            }
            n_copies++;
            bytes_copied += size;
        }
    }

    // the fill schedule, called when the scheduler reaches the marker of layer il
    void on_marker(int64_t il) {
        // markers fire in graph order, so a smaller layer index starts a new graph evaluation:
        // reset the schedule and wait for the outstanding prefetches of the previous evaluation
        if (il < last_marker) {
            for (ggml_backend_t b : copy_backends) {
                ggml_backend_synchronize(b);
            }
            issued_upto = 0;
        }
        last_marker = il;

        // issue the copies up to the prefetch distance: normally just layer il + n_buffers - 1, whose
        // slot was released when the compute of layer il - 1 completed before this marker. at the start
        // of an evaluation the first n_buffers - 1 layers are issued together.
        const int64_t upto = std::min(il + n_buffers - 1, (int64_t) n_layer - 1);
        for (int64_t k = issued_upto; k <= upto; ++k) {
            if (layers[k].ok) {
                issue_copy(k);
            }
        }
        issued_upto = std::max(issued_upto, upto + 1);

        // wait for the copy of layer il: it was issued n_buffers - 1 markers ago and has overlapped
        // the compute since; the stream holds at most that copy (the next copy on it is the prefetch
        // of layer il + n_buffers, issued at the next marker)
        if (!cpu_mode) {
            sync_copy(il);
        }
    }
};

llama_moe_streamer::llama_moe_streamer(const llama_model & model, const std::vector<ggml_backend_t> & backends,
        const std::vector<ggml_backend_buffer_type_t> & bufts, const llama_moe_stream_config & cfg) : pimpl(new impl) {
    impl & d = *pimpl;
    d.cfg = cfg;
    d.n_layer = model.layers.size();
    d.n_buffers = std::min(std::max(cfg.n_buffers, (int32_t) 1), (int32_t) 8);
    d.layers.resize(d.n_layer);

    if (model.no_alloc()) {
        // with no_alloc the staging buffer would be a dummy; the sizes are not measured either
        LLAMA_LOG_WARN("%s: streaming experts is not supported with no_alloc, it is disabled\n", __func__);
        return;
    }

    // the device that computes the streamed matmuls: the single GPU of the context, or the CPU with
    // LLAMA_STREAM_BACKEND=cpu, to validate the mechanism without a GPU
    if (cfg.cpu_backend) {
        const bool has_gpu = std::any_of(backends.begin(), backends.end(), [&](ggml_backend_t b) {
            const auto t = ggml_backend_dev_type(ggml_backend_get_device(b));
            return t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU;
        });
        if (has_gpu) {
            LLAMA_LOG_WARN("%s: LLAMA_STREAM_BACKEND=cpu with a GPU backend is not supported (the scheduler would copy the host staging of the device splits before the fill schedule runs), streaming is disabled\n", __func__);
            return;
        }
        d.cpu_mode = true;
        d.buft = ggml_backend_cpu_buffer_type();
    } else {
        size_t n_gpu = 0;
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                if (n_gpu == 0) {
                    d.backend = backends[i];
                    d.buft = bufts[i];
                    d.dev = ggml_backend_get_device(d.backend);
                }
                n_gpu++;
            }
        }
        if (n_gpu == 0) {
            LLAMA_LOG_WARN("%s: no GPU backend for streaming experts, use LLAMA_STREAM_BACKEND=cpu to validate the mechanism\n", __func__);
            return;
        }
        if (n_gpu > 1) {
            LLAMA_LOG_WARN("%s: streaming experts is only implemented for a single GPU, %zu found, it is disabled\n", __func__, n_gpu);
            return;
        }
    }

    // the layers that keep all of their expert tensors in host memory, grouped by their layout
    // (gate_up, or gate and up, plus down are required; the shared expert and the router are not staged)
    for (size_t il = 0; il < d.n_layer; ++il) {
        const llama_layer & l = model.layers[il];
        std::vector<ggml_tensor *> experts;
        if (l.ffn_gate_up_exps != nullptr) {
            experts = { l.ffn_gate_up_exps, l.ffn_down_exps };
        } else if (l.ffn_gate_exps != nullptr && l.ffn_up_exps != nullptr) {
            experts = { l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps };
        }
        if (experts.empty() || l.ffn_down_exps == nullptr || !std::all_of(experts.begin(), experts.end(), stream_is_host_weight)) {
            continue;
        }
        // the layer must be computed by the streaming device (all layers, with -ngl on one GPU)
        if (!d.cpu_mode && model.dev_layer(il) != d.dev) {
            continue;
        }
        const auto it = std::find_if(d.groups.begin(), d.groups.end(), [&](const impl::group & g) {
            return stream_same_layout(g.ref, experts);
        });
        int32_t ig = 0;
        if (it == d.groups.end()) {
            ig = (int32_t) d.groups.size();
            impl::group & g = d.groups.emplace_back();
            g.ref = experts;
            for (const ggml_tensor * t : g.ref) {
                g.expert_bytes += ggml_nbytes(t);
            }
        } else {
            ig = (int32_t) (it - d.groups.begin());
        }
        d.groups[ig].n_layers++;
        d.layers[il].ok = true;
        d.layers[il].ig = ig;
        d.layers[il].experts = experts;
        d.layers[il].views.resize(experts.size());
        d.layers[il].src.resize(experts.size());
        d.n_streamed++;
    }
    if (d.n_streamed == 0) {
        LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, streaming experts is disabled\n", __func__);
        return;
    }

    // per-buffer staging budget: the union of the layouts of one layer each (all groups, one set of
    // banks per layout). a smaller explicit budget cannot hold the experts, a larger one only reserves
    // it (the allocation stays the needed bytes).
    size_t slot_bytes = 0;
    for (const impl::group & g : d.groups) {
        slot_bytes += g.expert_bytes;
    }
    if (cfg.staging_mib > 0) {
        const size_t budget = (size_t) cfg.staging_mib*1024*1024;
        if (budget < slot_bytes) {
            LLAMA_LOG_WARN("%s: LLAMA_STREAM_STAGING_MIB=%lld is smaller than the %.2f MiB of the layouts of one layer, streaming is disabled\n",
                __func__, (long long) cfg.staging_mib, slot_bytes/1024.0/1024.0);
            return;
        }
    }

    // the banks and the per-layer views, in a no-alloc context bound to the staging buffer
    size_t n_tensors = 0;
    for (const impl::group & g : d.groups) {
        n_tensors += g.ref.size()*d.n_buffers; // the banks
    }
    for (size_t il = 0; il < d.n_layer; ++il) {
        if (d.layers[il].ok) {
            n_tensors += d.layers[il].views.size(); // the per-layer views
        }
    }
    ggml_init_params params = {
        /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    d.ctx.reset(ggml_init(params));
    if (!d.ctx) {
        LLAMA_LOG_WARN("%s: failed to create the streaming experts context, it is disabled\n", __func__);
        return;
    }

    for (impl::group & g : d.groups) {
        for (size_t k = 0; k < g.ref.size(); ++k) {
            const ggml_tensor * t = g.ref[k];
            for (int32_t s = 0; s < d.n_buffers; ++s) {
                ggml_tensor * bank = ggml_new_tensor_3d(d.ctx.get(), t->type, t->ne[0], t->ne[1], t->ne[2]);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "%s%d.%s", llama_moe_streamer::tensor_prefix, s, t->name);
                g.banks.push_back(bank);
            }
        }
    }
    for (size_t il = 0; il < d.n_layer; ++il) {
        if (!d.layers[il].ok) {
            continue;
        }
        impl::group & g = d.groups[d.layers[il].ig];
        const int32_t slot = il % d.n_buffers;
        for (size_t k = 0; k < g.ref.size(); ++k) {
            const ggml_tensor * t = d.layers[il].experts[k]; // the layer's own tensor of this kind
            const ggml_tensor * r = g.ref[k];                // the reference tensor, for the shape
            ggml_tensor * bank = g.banks[k*d.n_buffers + slot];
            ggml_tensor * view = ggml_view_3d(d.ctx.get(), bank, r->ne[0], r->ne[1], r->ne[2], bank->nb[1], bank->nb[2], 0);
            ggml_format_name(view, "%s%d.%s", llama_moe_streamer::tensor_prefix, slot, t->name);
            // the view of the layer's expert tensor, by kind: gate_up, down in the merged layout,
            // gate, up, down in the separate layout
            if (g.ref.size() == 2) {
                d.layers[il].tensors.gate_up = view;
                d.layers[il].tensors.down    = view;
            } else if (k == 0) {
                d.layers[il].tensors.gate = view;
            } else if (k == 1) {
                d.layers[il].tensors.up = view;
            } else {
                d.layers[il].tensors.down = view;
            }
            d.layers[il].views[k] = view;
            d.layers[il].src[k] = (const uint8_t *) t->data;
        }
    }

    d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, /*no_alloc =*/ false, "MoE stream staging");
    d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
    // zero, so that a missing fill reads zeros rather than garbage (the fill schedule must always run)
    ggml_backend_buffer_clear(d.buf.get(), 0);
    // as weights, the ops that read the banks run on the staging device
    ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    if (d.cpu_mode) {
        // the copies read the model tensors directly (host memory)
        LLAMA_LOG_INFO("%s: streaming experts on the CPU: %zu layers in %zu layout group(s), %d buffer%s of %.2f MiB (%s backend)\n",
            __func__, d.n_streamed, d.groups.size(), d.n_buffers, d.n_buffers > 1 ? "s" : "", slot_bytes/1024.0/1024.0, "CPU");
        d.ok = true;
        return;
    }

    // a backend with its own stream per staging buffer, for copies that overlap the compute
    for (int32_t s = 0; s < d.n_buffers; ++s) {
        ggml_backend_t b = ggml_backend_dev_init(d.dev, nullptr);
        if (b == nullptr) {
            LLAMA_LOG_WARN("%s: failed to create the copy stream %d, streaming experts is disabled\n", __func__, s);
            return;
        }
        d.copy_backends.push_back(b);
    }

    // the pinned host copies of the experts, one buffer per layer: the CUDA host buffer type pins the
    // memory with cudaHostAlloc; its silent fallback to pageable memory cannot be told apart from the
    // buffer itself, the host->device bandwidth measured below reports the actual situation.
    // only the first layers are pinned (LLAMA_STREAM_PIN_MIB): large pinned allocations degrade WSL2,
    // the layers past the budget copy from the model tensors (pageable), like the MoE cache uploads
    {
        ggml_backend_buffer_type_t buft_host = ggml_backend_cuda_host_buffer_type();
        size_t pin_left = (size_t) cfg.pin_mib*1024*1024;
        size_t n_pinned = 0;
        for (size_t il = 0; il < d.n_layer; ++il) {
            if (!d.layers[il].ok) {
                continue;
            }
            const size_t need = d.groups[d.layers[il].ig].expert_bytes;
            if (pin_left < need) {
                // the model data is the copy source of the unpinned layers
                continue;
            }
            pin_left -= need;
            n_pinned++;
            ggml_backend_buffer_ptr h(ggml_backend_buft_alloc_buffer(buft_host, need));
            if (!h) {
                LLAMA_LOG_WARN("%s: failed to allocate %.2f MiB of host memory for layer %zu, streaming experts is disabled\n",
                    __func__, need/1024.0/1024.0, il);
                return;
            }
            uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(h.get());
            size_t off = 0;
            for (size_t k = 0; k < d.layers[il].experts.size(); ++k) {
                d.layers[il].src[k] = base + off;
                off += ggml_nbytes(d.layers[il].experts[k]);
            }
            d.host.push_back(std::move(h));
            d.host_bytes += need;
        }
        LLAMA_LOG_INFO("%s: pinned host copies of the experts: %.2f GiB\n", __func__, d.host_bytes/1024.0/1024.0/1024.0);
    }
    // the pinned copy of the experts: the model data read once, host to host
    for (size_t il = 0; il < d.n_layer; ++il) {
        if (!d.layers[il].ok) {
            continue;
        }
        for (size_t k = 0; k < d.layers[il].experts.size(); ++k) {
            ggml_backend_tensor_get(d.layers[il].experts[k], (void *) d.layers[il].src[k], 0, ggml_nbytes(d.layers[il].experts[k]));
        }
    }

    // host->device bandwidth measurement through the streaming path itself: copy the first streamed
    // layer a few times to its slot and time the copies
    {
        const int64_t first = [&] {
            for (size_t il = 0; il < d.n_layer; ++il) {
                if (d.layers[il].ok) {
                    return (int64_t) il;
                }
            }
            return (int64_t) -1;
        }();
        const int reps = 3;
        const int64_t t0 = ggml_time_us();
        for (int r = 0; r < reps; ++r) {
            d.issue_copy(first);
            d.sync_copy(first);
        }
        const int64_t t1 = ggml_time_us();
        if (t1 > t0) {
            d.h2d_gib_s = (double) d.groups[d.layers[first].ig].expert_bytes*reps*1000000.0/(t1 - t0)/1024.0/1024.0/1024.0;
            LLAMA_LOG_INFO("%s: host->device bandwidth of the expert copies: %.1f GiB/s\n", __func__, d.h2d_gib_s);
            if (d.h2d_gib_s < 4.0) {
                LLAMA_LOG_WARN("%s: host->device bandwidth is only %.1f GiB/s, the pinned host copy may have fallen back to pageable memory under WSL\n",
                    __func__, d.h2d_gib_s);
            }
        }
    }

    size_t free = 0, total = 0;
    if (d.dev != nullptr) {
        ggml_backend_dev_memory(d.dev, &free, &total);
        LLAMA_LOG_INFO("%s: %10s staging = %2d x %.2f MiB = %6.2f MiB, %zu layers in %zu layout group(s), device free %.2f GiB after allocation\n",
            __func__, ggml_backend_dev_name(d.dev), d.n_buffers, slot_bytes/1024.0/1024.0, d.buf_size/1024.0/1024.0, d.n_streamed, d.groups.size(), free/1024.0/1024.0/1024.0);
    }

    d.ok = true;
}

llama_moe_streamer::~llama_moe_streamer() = default;

bool llama_moe_streamer::enabled() const {
    return pimpl->ok;
}

size_t llama_moe_streamer::staging_bytes() const {
    return pimpl->ok ? pimpl->buf_size : 0;
}

const llama_moe_stream_tensors * llama_moe_streamer::get_staged(int il, int64_t n_tokens) const {
    if (!pimpl->ok || il < 0 || (size_t) il >= pimpl->n_layer || !pimpl->layers[il].ok) {
        return nullptr;
    }
    if (n_tokens < pimpl->cfg.min_tokens) {
        return nullptr;
    }
    return &pimpl->layers[il].tensors;
}

bool llama_moe_streamer::sched_eval_callback(ggml_tensor * t, bool ask, void * user_data) {
    auto * self = static_cast<llama_moe_streamer *>(user_data);
    impl & d = *self->pimpl;

    const size_t n = std::strlen(llama_moe_streamer::marker_prefix);
    if (ask) {
        // only the markers of the streamed layers are of interest, everything else is one group
        return std::strncmp(t->name, llama_moe_streamer::marker_prefix, n) == 0;
    }

    // the scheduler synchronized the backend of the node group ending at the marker, so the nodes
    // before it (including the MoE of the previous layer) have completed
    const int64_t il = std::atoll(t->name + n);
    d.on_marker(il);

    // the expert matmuls of the layer follow the marker: continue the evaluation
    return true;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_streamer::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    if (pimpl->buf) {
        res[ggml_backend_buffer_get_type(pimpl->buf.get())] += pimpl->buf_size;
    }
    for (const auto & h : pimpl->host) {
        res[ggml_backend_buffer_get_type(h.get())] += ggml_backend_buffer_get_size(h.get());
    }
    return res;
}
