#ifndef ABC_TOOLS_AIG_SIM_GPU_SIM_H
#define ABC_TOOLS_AIG_SIM_GPU_SIM_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace aig_sim {

using Literal = std::uint32_t;
using PatternWord = std::uint64_t;
inline constexpr std::size_t kPatternsPerWord = 64;

constexpr std::size_t PackedWordCount(std::size_t pattern_count) noexcept {
    return pattern_count / kPatternsPerWord + (pattern_count % kPatternsPerWord != 0);
}

struct AndGate {
    Literal left;
    Literal right;
};

// Compact combinational AIG. A literal is (node ID << 1) | complemented.
// Node 0 is constant false. PIs occupy IDs 1 through input_count, in PI order.
// gates[i] produces node input_count + 1 + i and may only read earlier nodes.
struct AigCircuit {
    std::uint32_t input_count = 0;
    std::vector<AndGate> gates;
    std::vector<Literal> outputs;  // In PO order.
};

// PI-major for inputs and PO-major for outputs. Each signal occupies
// PackedWordCount(pattern_count) contiguous words. Pattern p is bit p % 64
// of word p / 64 in its signal's row. Output padding bits are always zero.
struct PackedBatch {
    std::size_t pattern_count = 0;
    std::vector<PatternWord> words;
};

// PatternOnly: one launch; each thread evaluates the whole AIG for one packed word.
// GatePattern: one launch per AIG level; threads evaluate (gate, word) pairs of that level.
// Tiled: one launch; each block owns a tile of packed words and evaluates the levels in
//   order with block barriers. Values live in reused slots, in shared memory when they fit.
//   The first batch of each size times candidate launch shapes and keeps the fastest.
enum class GpuKernel { PatternOnly, GatePattern, Tiled };

enum class TiledScratch { Auto, Shared, Global };  // Where tiled value slots live.

// Tiled overrides for tuning and tests. Zero or Auto selects automatically.
struct TiledOptions {
    std::size_t words_per_tile = 0;  // Power of two.
    unsigned threads_per_block = 0;  // Multiple of 32, at most 1024.
    std::size_t max_blocks = 0;      // Caps blocks per chunk; blocks then loop over tiles.
    std::size_t max_chunks = 0;      // Pipelined chunks, at most 4, for pinned batches; 0 or 1 disables.
    TiledScratch scratch = TiledScratch::Auto;
};

struct GpuTimings {
    // The three step times are 0 for pipelined batches: timing events between the
    // steps would serialize the streams under WDDM (Windows and WSL2).
    double h2d_ms = 0.0;          // CUDA stream time in the input transfer.
    double kernel_ms = 0.0;       // CUDA stream time in initialization, evaluation and PO gathering.
    double d2h_ms = 0.0;          // CUDA stream time in the output transfer.
    double device_ms = 0.0;       // CUDA span from the first input transfer to the last output transfer.
    double host_launch_ms = 0.0;  // Host time submitting kernels and checking launches.
    double host_wait_ms = 0.0;    // Host time in the final stream synchronizations.
    double tune_ms = 0.0;         // Host time choosing the tiled launch; only the first batch of a size pays it.
    double wall_ms = 0.0;         // End-to-end Run time, including batch allocation if needed.
    std::size_t kernel_launches = 0;
    std::size_t chunks = 0;       // Pipelined transfer and kernel chunks; 0 when nothing ran.
};

struct GpuLaunchInfo {
    std::size_t device_bytes = 0;     // Circuit data and batch buffers used by this kernel.
    std::size_t words_per_tile = 0;   // Tiled only, as are the fields below.
    std::size_t blocks = 0;           // Per chunk.
    std::size_t threads_per_block = 0;
    std::size_t scratch_slots = 0;    // Value slots per packed word after slot reuse.
    bool shared_scratch = false;
};

struct GpuRunInfo {
    GpuTimings timings;  // Host and device intervals can overlap.
    GpuLaunchInfo launch;
};

struct GpuBatchResult {
    PackedBatch outputs;
    GpuTimings timings;  // Host and device intervals can overlap.
    GpuLaunchInfo launch;
};

// Page-locked host words. Batches in this memory transfer faster, and Tiled can
// overlap their transfers with simulation in chunks (TiledOptions::max_chunks).
class PinnedWords {
public:
    explicit PinnedWords(std::size_t count = 0);
    ~PinnedWords();
    PinnedWords(PinnedWords&& other) noexcept;
    PinnedWords& operator=(PinnedWords&& other) noexcept;
    PinnedWords(const PinnedWords&) = delete;
    PinnedWords& operator=(const PinnedWords&) = delete;

    void Resize(std::size_t count);  // Discards the contents when the capacity grows.
    PatternWord* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }

private:
    PatternWord* data_ = nullptr;
    std::size_t size_ = 0;
    std::size_t capacity_ = 0;
};

class GpuSimulator {
public:
    // Validates and uploads the circuit once using the current CUDA device.
    // Malformed inputs throw std::invalid_argument. CUDA errors throw std::runtime_error.
    explicit GpuSimulator(const AigCircuit& circuit);
    ~GpuSimulator();
    GpuSimulator(const GpuSimulator&) = delete;
    GpuSimulator& operator=(const GpuSimulator&) = delete;

    // Returns after the output is available on the host. A simulator reuses
    // its device buffers across calls, so serialize calls on the same instance.
    GpuBatchResult Run(const PackedBatch& inputs, GpuKernel kernel);

    // Same layouts as PackedBatch without owning the words. inputs holds
    // input_count rows and outputs holds output_count rows, each of
    // PackedWordCount(pattern_count) words. Pinned buffers transfer faster and
    // allow chunked pipelining.
    GpuRunInfo Run(std::size_t pattern_count, const PatternWord* inputs, PatternWord* outputs, GpuKernel kernel);

    // Like Run(inputs, kernel), but reuses the capacity of outputs. Fresh output
    // vectors cost page faults on every batch.
    GpuRunInfo Run(const PackedBatch& inputs, GpuKernel kernel, PackedBatch& outputs);

    void set_tiled_options(const TiledOptions& options);
    double setup_ms() const noexcept;  // Circuit preprocessing and device initialization/upload.

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace aig_sim

#endif  // ABC_TOOLS_AIG_SIM_GPU_SIM_H
