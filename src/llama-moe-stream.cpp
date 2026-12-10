#include "llama-moe-stream.h"

#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#if defined(GGML_USE_CUDA)
#include "ggml-cuda.h"
#endif
#include "ggml-cpp.h"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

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
    if (stream_env_int("LLAMA_STREAM_RING", v)) {
        cfg.n_ring = (int32_t) std::min(std::max(v, (int64_t) 1), (int64_t) 16);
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
        std::vector<size_t> off;            // per-expert offsets into a ring slot
    };

    // a ring slot: pinned (or plain) host memory holding one layer's experts while they are copied to
    // the staging buffer. the slot is written by the worker (a host memcpy from the model data) and
    // read by the H2D copy, so a slot is reused only after the H2D that reads it has completed
    struct ring_slot {
        uint8_t * data = nullptr;
        bool pinned = false;
        ggml_backend_event_t event = nullptr; // the H2D reading this slot (cuda mode)
        bool issued = false;                  // an H2D from this slot is in flight
    };

    // the fill state of a layer: the generation (graph evaluation) of the latest queued H2D
    struct fill_state {
        int64_t gen = -1;
        bool issued = false; // the H2D is queued and its event recorded (cuda), or the copy completed (cpu)
        ggml_backend_event_t event = nullptr;
    };

    llama_moe_stream_config cfg;

    bool ok = false;
    bool cpu_mode = false; // staging on the CPU with memcpy copies (LLAMA_STREAM_BACKEND=cpu)

    size_t n_layer = 0;
    int32_t n_buffers = 0;
    int32_t n_ring = 0;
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

    // the pinned ring (cuda mode; plain host memory in cpu mode), and the buffers that own it
    std::vector<ring_slot> ring; // [n_ring]
    std::vector<ggml_backend_buffer_ptr> ring_bufs;
    size_t ring_slot_bytes = 0;
    size_t ring_pinned = 0;

    // cuda mode: one backend with its own stream for all the H2D copies, the events are recorded on it
    ggml_backend_t copy_backend = nullptr;

    // the fill worker: ahead of the fill schedule, copies the experts of the next layers into free ring
    // slots and queues the async H2D to the staging buffers. the eval callback only waits for the H2D
    // event of the layer it needs, so the host memcpys and the H2D copies overlap the GPU compute.
    std::thread worker_thread;
    std::mutex mu;
    std::condition_variable cv;
    bool stop_worker = false;
    int64_t gen = 0;            // the current graph evaluation generation
    int64_t worker_pos = 0;     // the next layer to claim, per generation
    int64_t fill_seq = 0;       // the number of fills issued; a fill uses the ring slot fill_seq % n_ring
    int64_t allowed_upto = 0;   // the worker may fill layers < allowed_upto (the staging bound)
    int64_t last_marker = -1;
    std::vector<fill_state> filled; // [n_layer]

    // stats
    size_t n_fills = 0;
    size_t bytes_copied = 0;
    size_t bytes_mem = 0;
    int64_t t_memcpy_us = 0;
    int64_t t_wait_us = 0;
    double h2d_gib_s = 0.0;
    double mem_gib_s = 0.0;

    ~impl() {
        if (worker_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop_worker = true;
            }
            cv.notify_all();
            worker_thread.join();
        }
        for (auto & f : filled) {
            if (f.event != nullptr) {
                ggml_backend_event_free(f.event);
            }
        }
        if (copy_backend != nullptr) {
            ggml_backend_free(copy_backend);
        }
        for (auto & slot : ring) {
            if (slot.data != nullptr && !slot.pinned) {
                free(slot.data);
            }
        }
        if (n_fills > 0) {
            LLAMA_LOG_INFO("%s: streaming experts: %zu layer fills, %.2f GiB copied, %.1f ms of host memcpys, %.1f ms spent waiting for the copies\n",
                __func__, n_fills, bytes_copied/1024.0/1024.0/1024.0, t_memcpy_us/1000.0, t_wait_us/1000.0);
        }
    }

    void worker_loop() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            if (stop_worker) {
                break;
            }
            // the layers that do not stream have no markers and no fill state: skip them (their
            // experts are not staged and their event is not created)
            while (worker_pos < (int64_t) n_layer && !layers[worker_pos].ok) {
                worker_pos++;
            }
            if (worker_pos >= (int64_t) n_layer || worker_pos >= allowed_upto) {
                cv.wait(lk);
                continue;
            }

            // claim the next layer of the current generation, and its ring slot
            const int64_t k = worker_pos;
            const int64_t kgen = gen;
            const int32_t ig = layers[k].ig;
            const int64_t seq = fill_seq++;
            const int32_t r = (int32_t) (seq % n_ring);
            worker_pos++;
            filled[k].gen = kgen;
            filled[k].issued = false;
            lk.unlock();

            // wait for the ring slot: the H2D that reads it must have completed. in cpu mode the copy
            // from the slot completed when it was issued (ring slots are never marked in flight)
            if (ring[r].issued) {
                ggml_backend_event_synchronize(ring[r].event);
                ring[r].issued = false;
            }

            // copy the experts of the layer into the ring slot, from the model data
            {
                const int64_t t0 = ggml_time_us();
                for (size_t j = 0; j < layers[k].experts.size(); ++j) {
                    std::memcpy(ring[r].data + layers[k].off[j], layers[k].experts[j]->data, ggml_nbytes(layers[k].experts[j]));
                }
                t_memcpy_us += ggml_time_us() - t0;
                bytes_mem += groups[ig].expert_bytes;
            }

            // queue the async H2D from the pinned slot to the staging banks (cuda mode), or copy to the
            // staging buffer (cpu mode, the copy is synchronous)
            if (cpu_mode) {
                for (size_t j = 0; j < layers[k].views.size(); ++j) {
                    std::memcpy(layers[k].views[j]->data, ring[r].data + layers[k].off[j], ggml_nbytes(layers[k].views[j]));
                }
            } else {
                for (size_t j = 0; j < layers[k].views.size(); ++j) {
                    ggml_backend_tensor_set_async(copy_backend, layers[k].views[j], ring[r].data + layers[k].off[j], 0, ggml_nbytes(layers[k].views[j]));
                }
                ggml_backend_event_record(filled[k].event, copy_backend);
            }
            n_fills++;
            bytes_copied += groups[ig].expert_bytes;

            lk.lock();
            filled[k].issued = true;
            if (!cpu_mode) {
                ring[r].event = filled[k].event;
                ring[r].issued = true;
            }
            cv.notify_all();
        }
    }

    // the fill schedule, called when the scheduler reaches the marker of layer il
    void on_marker(int64_t il) {
        std::unique_lock<std::mutex> lk(mu);
        // markers fire in graph order, so a smaller layer index starts a new graph evaluation: the GPU
        // is idle between evaluations, all the staging slots are free, the fill schedule restarts
        if (il < last_marker) {
            gen++;
            worker_pos = 0;
            allowed_upto = n_buffers;
            cv.notify_all();
        }
        last_marker = il;
        // the compute of layer il - 1 has completed at the marker, so the staging slot of layer
        // il + n_buffers - 1 is free: the worker may fill up to it (the prefetch distance)
        allowed_upto = std::max(allowed_upto, il + n_buffers);
        cv.notify_all();

        // wait for the copy of the layer: the worker queues it ahead of the markers, the event covers
        // the H2D (in cpu mode the copy completed when the worker issued it)
        while (filled[il].gen != gen || !filled[il].issued) {
            cv.wait(lk);
        }
        lk.unlock();

        if (!cpu_mode) {
            const int64_t t0 = ggml_time_us();
            ggml_backend_event_synchronize(filled[il].event);
            t_wait_us += ggml_time_us() - t0;
        }
    }
};

llama_moe_streamer::llama_moe_streamer(const llama_model & model, const std::vector<ggml_backend_t> & backends,
        const std::vector<ggml_backend_buffer_type_t> & bufts, const llama_moe_stream_config & cfg) : pimpl(new impl) {
    impl & d = *pimpl;
    d.cfg = cfg;
    d.n_layer = model.layers.size();
    d.n_buffers = std::min(std::max(cfg.n_buffers, (int32_t) 1), (int32_t) 8);
    d.n_ring = std::min(std::max(cfg.n_ring, (int32_t) 1), (int32_t) 16);
    d.n_ring = std::max(d.n_ring, d.n_buffers); // the ring should cover at least the staging buffers
    d.layers.resize(d.n_layer);
    d.filled.resize(d.n_layer);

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
        d.layers[il].off.resize(experts.size());
        size_t off = 0;
        for (size_t j = 0; j < experts.size(); ++j) {
            d.layers[il].off[j] = off;
            off += ggml_nbytes(experts[j]);
        }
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
        }
    }

    d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, /*no_alloc =*/ false, "MoE stream staging");
    d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
    // zero, so that a missing fill reads zeros rather than garbage (the fill schedule must always run)
    ggml_backend_buffer_clear(d.buf.get(), 0);
    // as weights, the ops that read the banks run on the staging device
    ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // the ring: one slot per in-flight layer, pinned for the async H2D copies. the pinned budget is
    // the ring size by default (LLAMA_STREAM_PIN_MIB=0), the slots past the budget are plain host
    // memory whose H2D copies the driver stages (slower, but the worker thread absorbs the blocking)
    d.ring_slot_bytes = slot_bytes;
    {
        size_t pin_left = cfg.pin_mib > 0 ? (size_t) cfg.pin_mib*1024*1024 : (size_t) d.n_ring*slot_bytes;
        for (int32_t r = 0; r < d.n_ring; ++r) {
            impl::ring_slot & slot = d.ring.emplace_back();
#if defined(GGML_USE_CUDA)
            // the pinned ring needs the CUDA host buffer type, which only exists in CUDA builds;
            // CPU-only builds (and every slot past the budget) use plain host memory
            if (!d.cpu_mode && pin_left >= slot_bytes) {
                // the CUDA host buffer type pins with cudaHostAlloc; its silent fallback to pageable
                // memory cannot be told apart from the buffer, the bandwidth measured below reports
                ggml_backend_buffer_ptr h(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), slot_bytes));
                if (h) {
                    slot.data = (uint8_t *) ggml_backend_buffer_get_base(h.get());
                    slot.pinned = true;
                    pin_left -= slot_bytes;
                    d.ring_pinned += slot_bytes;
                    d.ring_bufs.push_back(std::move(h));
                    continue;
                }
                LLAMA_LOG_WARN("%s: failed to allocate the %.2f MiB pinned ring slot %d, it uses plain host memory\n",
                    __func__, slot_bytes/1024.0/1024.0, r);
            }
#endif // GGML_USE_CUDA
            void * mem = nullptr;
            if (posix_memalign(&mem, 64, slot_bytes) != 0 || mem == nullptr) {
                LLAMA_LOG_WARN("%s: failed to allocate the %.2f MiB ring slot %d, streaming experts is disabled\n",
                    __func__, slot_bytes/1024.0/1024.0, r);
                return;
            }
            slot.data = (uint8_t *) mem;
        }
    }

    if (d.cpu_mode) {
        // the copies read the model tensors through the ring, with memcpy copies into the staging
        LLAMA_LOG_INFO("%s: streaming experts on the CPU: %zu layers in %zu layout group(s), %d staging buffer%s of %.2f MiB, ring of %d, (%s backend)\n",
            __func__, d.n_streamed, d.groups.size(), d.n_buffers, d.n_buffers > 1 ? "s" : "", slot_bytes/1024.0/1024.0, d.n_ring, "CPU");
        d.allowed_upto = d.n_buffers; // prefill the first buffers while the graph is built
        d.worker_thread = std::thread(&impl::worker_loop, &d);
        d.ok = true;
        return;
    }

    // one backend with its own stream for the H2D copies: the events recorded on it let the markers
    // wait for one layer's copy only, and the copies do not contend with the compute stream
    d.copy_backend = ggml_backend_dev_init(d.dev, nullptr);
    if (d.copy_backend == nullptr) {
        LLAMA_LOG_WARN("%s: failed to create the copy stream, streaming experts is disabled\n", __func__);
        return;
    }
    for (size_t il = 0; il < d.n_layer; ++il) {
        if (d.layers[il].ok) {
            d.filled[il].event = ggml_backend_event_new(d.dev);
            if (d.filled[il].event == nullptr) {
                LLAMA_LOG_WARN("%s: failed to create the copy event of layer %zu, streaming experts is disabled\n", __func__, il);
                return;
            }
        }
    }

    // measure the two legs of the copy pipeline through the real path: the host memcpy of the first
    // streamed layer into a ring slot, and the async H2D of the slot into the staging buffer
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
        const int64_t bytes = (int64_t) d.groups[d.layers[first].ig].expert_bytes;
        int64_t t_mem = 0;
        for (int rep = 0; rep < reps; ++rep) {
            const int64_t t0 = ggml_time_us();
            for (size_t j = 0; j < d.layers[first].experts.size(); ++j) {
                std::memcpy(d.ring[0].data + d.layers[first].off[j], d.layers[first].experts[j]->data, ggml_nbytes(d.layers[first].experts[j]));
            }
            t_mem += ggml_time_us() - t0;
            for (size_t j = 0; j < d.layers[first].views.size(); ++j) {
                ggml_backend_tensor_set_async(d.copy_backend, d.layers[first].views[j], d.ring[0].data + d.layers[first].off[j], 0, ggml_nbytes(d.layers[first].views[j]));
            }
            ggml_backend_event_record(d.filled[first].event, d.copy_backend);
            ggml_backend_event_synchronize(d.filled[first].event);
        }
        if (t_mem > 0) {
            d.mem_gib_s = (double) bytes*reps*1000000.0/t_mem/1024.0/1024.0/1024.0;
        }
        // one timing of the H2D alone: the memcpy above ran into a slot that is already pinned
        {
            const int64_t t0 = ggml_time_us();
            for (int rep = 0; rep < reps; ++rep) {
                for (size_t j = 0; j < d.layers[first].views.size(); ++j) {
                    ggml_backend_tensor_set_async(d.copy_backend, d.layers[first].views[j], d.ring[0].data + d.layers[first].off[j], 0, ggml_nbytes(d.layers[first].views[j]));
                }
                ggml_backend_event_record(d.filled[first].event, d.copy_backend);
                ggml_backend_event_synchronize(d.filled[first].event);
            }
            const int64_t t1 = ggml_time_us();
            if (t1 > t0) {
                d.h2d_gib_s = (double) bytes*reps*1000000.0/(t1 - t0)/1024.0/1024.0/1024.0;
            }
        }
        LLAMA_LOG_INFO("%s: expert copy bandwidth: host->ring %.1f GiB/s, ring->staging (H2D) %.1f GiB/s (%zu pinned ring slot%s of %.2f GiB, %s)\n",
            __func__, d.mem_gib_s, d.h2d_gib_s, d.n_ring, d.n_ring > 1 ? "s" : "", d.ring_pinned/1024.0/1024.0/1024.0,
            d.ring_pinned == (size_t) d.n_ring*slot_bytes ? "all pinned" : "pin budget LLAMA_STREAM_PIN_MIB");
        if (d.h2d_gib_s < 4.0) {
            LLAMA_LOG_WARN("%s: host->device bandwidth is only %.1f GiB/s, the pinned ring slots may have fallen back to pageable memory under WSL\n",
                __func__, d.h2d_gib_s);
        }
    }

    size_t free = 0, total = 0;
    if (d.dev != nullptr) {
        ggml_backend_dev_memory(d.dev, &free, &total);
        LLAMA_LOG_INFO("%s: %10s staging = %2d x %.2f MiB = %6.2f MiB, %zu layers in %zu layout group(s), device free %.2f GiB after allocation\n",
            __func__, ggml_backend_dev_name(d.dev), d.n_buffers, slot_bytes/1024.0/1024.0, d.buf_size/1024.0/1024.0, d.n_streamed, d.groups.size(), free/1024.0/1024.0/1024.0);
    }

    d.allowed_upto = d.n_buffers; // prefill the first buffers while the graph is built
    d.worker_thread = std::thread(&impl::worker_loop, &d);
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
    for (const auto & b : pimpl->ring_bufs) {
        res[ggml_backend_buffer_get_type(b.get())] += ggml_backend_buffer_get_size(b.get());
    }
    return res;
}
