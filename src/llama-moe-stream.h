#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <map>
#include <memory>
#include <vector>

struct ggml_tensor;
struct llama_model;

// the tensors of one streamed layer, in place of its host-resident experts.
// only the expert weights are staged: the router (ffn_gate_inp), the shared expert and the biases
// stay wherever they are.
struct llama_moe_stream_tensors {
    ggml_tensor * gate_up = nullptr; // merged gate_up experts, if the layer uses them
    ggml_tensor * gate    = nullptr;
    ggml_tensor * up      = nullptr;
    ggml_tensor * down    = nullptr;
};

// env:
//   LLAMA_STREAM_EXPERTS=<n>       number of staging buffers (double buffering with 2), 0/absent = off
//   LLAMA_STREAM_MIN_TOKENS=<t>    stream only ubatches of at least t tokens (default 256); smaller
//                                  ubatches keep the MoE cache path (--moe-cache-mib) or the host
//                                  experts, as today
//   LLAMA_STREAM_STAGING_MIB=<m>   per-staging-buffer budget override; must cover the layouts of one
//                                  layer's experts, which is also the default
//   LLAMA_STREAM_RING=<n>          host ring slots in flight (default 4): the copy worker memcpys a
//                                  layer's experts into a free slot and queues the async H2D from it,
//                                  so the host copy, the H2D and the GPU compute overlap
//   LLAMA_STREAM_PIN_MIB=<m>       pinned budget for the ring (default 0 = the whole ring). large
//                                  pinned allocations degrade WSL2, the slots past the budget are
//                                  plain host memory whose H2D the driver stages
//   LLAMA_STREAM_BACKEND=cpu       staging buffers on the CPU with memcpy copies, to validate the fill
//                                  schedule and the tensor aliasing without a GPU (mechanism test;
//                                  requires a context without a GPU backend, mixed CPU staging with GPU
//                                  compute is not supported)
//
// when streaming is on, the MoE cache budget is reduced by the staging bytes (see llama_context).
struct llama_moe_stream_config {
    int32_t n_buffers   = 0;
    int32_t n_ring      = 4;
    int64_t min_tokens  = 256;
    int64_t staging_mib = 0;
    int64_t pin_mib     = 0;
    bool    cpu_backend = false;

    static llama_moe_stream_config from_env();
};

// streams the host-resident MoE experts of a model into device staging buffers and refills them per
// layer, so the expert matmuls of large ubatches run on the device instead of the CPU
//
// the graph builder (llm_graph_context::build_moe_ffn) references per-layer views of the staging
// buffers in place of the host experts, and inserts a marker node before the expert matmuls. a
// dedicated worker thread runs ahead of the markers: it copies each layer's experts from the model
// data into a free pinned ring slot and queues the async H2D from the slot into the staging buffer
// of the layer. the scheduler eval callback (sched_eval_callback) drives the schedule from the
// markers: at the marker of layer il the compute of layer il - 1 has completed, the callback waits
// for the H2D event of il's copy (issued ahead by the worker) and lets the worker fill ahead, into
// the staging slot that the compute of il - 1 just released. the host memcpys, the H2D copies and
// the GPU compute all overlap.
class llama_moe_streamer {
public:
    // backends and bufts are the backends of the context and their buffer types, in the same order
    llama_moe_streamer(const llama_model & model, const std::vector<ggml_backend_t> & backends,
            const std::vector<ggml_backend_buffer_type_t> & bufts, const llama_moe_stream_config & cfg);
    ~llama_moe_streamer();

    llama_moe_streamer(const llama_moe_streamer &) = delete;
    llama_moe_streamer & operator=(const llama_moe_streamer &) = delete;

    bool enabled() const;

    // device bytes of the staging buffers, to shrink the MoE cache budget by
    size_t staging_bytes() const;

    // the staged tensors of layer il for an ubatch of n_tokens tokens, nullptr if the layer does not
    // stream for this ubatch (experts not host-resident, ubatch below LLAMA_STREAM_MIN_TOKENS, ...)
    const llama_moe_stream_tensors * get_staged(int il, int64_t n_tokens) const;

    // ggml_backend_sched eval callback driving the fill schedule: markers are named
    // "moe_stream_marker-<il>" and inserted by build_moe_ffn just before the expert matmuls of layer
    // il; when the scheduler reaches one, the nodes before it have completed (the scheduler
    // synchronizes the backend of each node group), the callback waits for the copy of that layer
    // and prefetches layer il + n_buffers - 1
    static bool sched_eval_callback(ggml_tensor * t, bool ask, void * user_data);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // name prefixes of the staged tensors and the markers. ggml-cuda keeps CUDA graphs from
    // capturing the streamed nodes by these prefixes (see ggml_cuda_graph_check_compability),
    // and the eval callback parses the marker layer index from them - keep in sync
    static constexpr const char * tensor_prefix = "moe_stream.";
    static constexpr const char * marker_prefix = "moe_stream_marker-";

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_streamer_ptr = std::unique_ptr<llama_moe_streamer>;
