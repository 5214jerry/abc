#include "gpu_sim.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace aig_sim {
namespace {

constexpr unsigned kThreadsPerBlock = 256;
constexpr unsigned kMaxGridBlocks = 65535;
constexpr std::size_t kMaxChunks = 4;
// Tiled indices on the device are 32-bit.
constexpr std::size_t kMaxTiledIndex = std::size_t{1} << 31;
// Tiled blocks stage up to this many gates and phases of metadata in shared memory.
constexpr std::uint32_t kWindowGates = 512;
constexpr std::uint32_t kWindowPhases = 256;
using Clock = std::chrono::steady_clock;

double ElapsedMs(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void CheckCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

std::size_t CheckedProduct(std::size_t a, std::size_t b) {
    if (a != 0 && b > SIZE_MAX / a) {
        throw std::length_error("AIG simulation buffer size overflows size_t");
    }
    return a * b;
}

std::size_t CeilDiv(std::size_t a, std::size_t b) {
    return a / b + (a % b != 0);
}

class DeviceScope {
public:
    explicit DeviceScope(int device) noexcept : status_(cudaGetDevice(&previous_)) {
        if (status_ == cudaSuccess && previous_ != device) {
            status_ = cudaSetDevice(device);
            switched_ = status_ == cudaSuccess;
        }
    }

    ~DeviceScope() {
        if (switched_) {
            (void)cudaSetDevice(previous_);
        }
    }

    cudaError_t status() const noexcept { return status_; }

private:
    int previous_ = 0;
    bool switched_ = false;
    cudaError_t status_;
};

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    ~DeviceBuffer() {
        if (data_) {
            (void)cudaFree(data_);
        }
    }

    void Reserve(std::size_t count) {
        if (count <= capacity_) {
            return;
        }

        const std::size_t bytes = CheckedProduct(count, sizeof(T));
        // The caller has drained the stream, and old contents can be discarded.
        if (data_) {
            capacity_ = 0;
            CheckCuda(cudaFree(std::exchange(data_, nullptr)), "cudaFree");
        }
        void* storage = nullptr;
        CheckCuda(cudaMalloc(&storage, bytes), "cudaMalloc");
        data_ = static_cast<T*>(storage);
        capacity_ = count;
    }

    T* data() const noexcept { return data_; }
    std::size_t capacity() const noexcept { return capacity_; }

private:
    T* data_ = nullptr;
    std::size_t capacity_ = 0;
};

enum BatchEvent { kBegin, kInputsReady, kKernelsDone, kOutputsReady, kEventCount };

class CudaQueue {
public:
    CudaQueue() = default;
    CudaQueue(const CudaQueue&) = delete;
    CudaQueue& operator=(const CudaQueue&) = delete;

    ~CudaQueue() {
        if (done_) {
            (void)cudaEventDestroy(done_);
        }
        for (cudaEvent_t event : events_) {
            if (event) {
                (void)cudaEventDestroy(event);
            }
        }
        if (stream_) {
            (void)cudaStreamDestroy(stream_);
        }
    }

    void Create() {
        CheckCuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        for (cudaEvent_t& event : events_) {
            CheckCuda(cudaEventCreate(&event), "cudaEventCreate");
        }
        CheckCuda(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming), "cudaEventCreateWithFlags");
    }

    // Untimed, so it does not serialize streams under WDDM the way timing events do.
    void RecordDone() const {
        CheckCuda(cudaEventRecord(done_, stream_), "cudaEventRecord");
    }

    void WaitFor(cudaEvent_t event) const {
        CheckCuda(cudaStreamWaitEvent(stream_, event, 0), "cudaStreamWaitEvent");
    }

    cudaEvent_t done() const noexcept { return done_; }

    void Record(BatchEvent event) const {
        CheckCuda(cudaEventRecord(events_[event], stream_), "cudaEventRecord");
    }

    cudaEvent_t event(BatchEvent event) const noexcept { return events_[event]; }
    cudaStream_t stream() const noexcept { return stream_; }

private:
    cudaStream_t stream_ = nullptr;
    std::array<cudaEvent_t, kEventCount> events_{};
    cudaEvent_t done_ = nullptr;
};

double ElapsedBetween(cudaEvent_t first, cudaEvent_t last) {
    float ms = 0.0f;
    CheckCuda(cudaEventElapsedTime(&ms, first, last), "cudaEventElapsedTime");
    return ms;
}

template <typename T>
void Upload(T* destination, const std::vector<T>& source, cudaStream_t stream) {
    if (!source.empty()) {
        CheckCuda(cudaMemcpyAsync(destination, source.data(), source.size() * sizeof(T),
                                  cudaMemcpyHostToDevice, stream),
                  "cudaMemcpyAsync (host to device)");
    }
}

template <typename T>
std::size_t ByteSize(const std::vector<T>& values) {
    return values.size() * sizeof(T);
}

bool IsPinned(const void* pointer) {
    cudaPointerAttributes attributes{};
    if (cudaPointerGetAttributes(&attributes, pointer) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return attributes.type == cudaMemoryTypeHost;
}

struct LevelSchedule {
    std::vector<std::size_t> offsets{0};
    std::vector<std::uint32_t> gate_indices;
    std::vector<std::uint32_t> levels;  // Per gate, starting at 1.
};

LevelSchedule MakeLevelSchedule(const AigCircuit& circuit, std::size_t first_gate) {
    const std::size_t node_count = first_gate + circuit.gates.size();
    for (Literal output : circuit.outputs) {
        if ((output >> 1) >= node_count) {
            throw std::invalid_argument("AIG output literal refers to a nonexistent node");
        }
    }

    LevelSchedule schedule;
    auto& levels = schedule.levels;
    levels.resize(circuit.gates.size());
    const auto level_of = [&](std::size_t node) {
        return node < first_gate ? 0u : levels[node - first_gate];
    };

    for (std::size_t i = 0; i < circuit.gates.size(); ++i) {
        const std::size_t left = circuit.gates[i].left >> 1;
        const std::size_t right = circuit.gates[i].right >> 1;
        const std::size_t node = first_gate + i;
        if (left >= node || right >= node) {
            throw std::invalid_argument("AIG gate " + std::to_string(node) + " must read earlier nodes");
        }
        const std::uint32_t level = 1 + std::max(level_of(left), level_of(right));
        levels[i] = level;
        if (level >= schedule.offsets.size()) {
            schedule.offsets.resize(static_cast<std::size_t>(level) + 1);
        }
        ++schedule.offsets[level];
    }

    // offsets[level - 1] and offsets[level] bound the gates at that level.
    std::partial_sum(schedule.offsets.begin(), schedule.offsets.end(), schedule.offsets.begin());
    auto next = schedule.offsets;
    schedule.gate_indices.resize(circuit.gates.size());
    for (std::size_t i = 0; i < levels.size(); ++i) {
        schedule.gate_indices[next[levels[i] - 1]++] = static_cast<std::uint32_t>(i);
    }
    return schedule;
}

// Tiled literals name value slots instead of nodes: (slot << 1) | complemented.
struct TiledGate {
    std::uint32_t left;
    std::uint32_t right;
    std::uint32_t out;  // Slot written by the gate.
};

struct TiledOutput {
    std::uint32_t po;
    std::uint32_t literal;
};

// Phase 0 loads slot 0 (constant false) and the PIs into slots 1..input_count.
// Phase p in 1..depth evaluates level p and gathers POs driven by level p - 1;
// phase depth + 1 gathers POs driven by level depth. A slot is released after
// the last phase that reads it and reused only from the next phase on.
struct TiledProgramHost {
    std::vector<TiledGate> gates;                // In level order.
    std::vector<std::uint32_t> level_offsets;    // depth + 2 entries.
    std::vector<TiledOutput> outputs;            // Grouped by driver level.
    std::vector<std::uint32_t> output_offsets;   // depth + 2 entries.
    std::vector<std::uint32_t> windows;          // Phase boundaries, from 1 to depth + 2.
    std::uint32_t slot_count = 0;
};

TiledProgramHost MakeTiledProgram(const AigCircuit& circuit, std::size_t first_gate, const LevelSchedule& schedule) {
    const std::size_t depth = schedule.offsets.size() - 1;
    const std::size_t node_count = first_gate + circuit.gates.size();
    const auto level_of = [&](std::size_t node) -> std::uint32_t {
        return node < first_gate ? 0u : schedule.levels[node - first_gate];
    };

    // The last phase that reads each node. A node nobody reads dies in its own phase.
    std::vector<std::uint32_t> last_phase(node_count);
    for (std::size_t node = 0; node < node_count; ++node) {
        last_phase[node] = level_of(node);
    }
    for (std::size_t i = 0; i < circuit.gates.size(); ++i) {
        const std::uint32_t level = schedule.levels[i];
        for (const Literal fanin : {circuit.gates[i].left, circuit.gates[i].right}) {
            last_phase[fanin >> 1] = std::max(last_phase[fanin >> 1], level);
        }
    }
    for (const Literal output : circuit.outputs) {
        const std::size_t node = output >> 1;
        last_phase[node] = std::max(last_phase[node], level_of(node) + 1);
    }

    // Bucket nodes other than the constant by the phase after which their slots are free.
    std::vector<std::size_t> release_offsets(depth + 3, 0);
    for (std::size_t node = 1; node < node_count; ++node) {
        ++release_offsets[last_phase[node] + 1];
    }
    std::partial_sum(release_offsets.begin(), release_offsets.end(), release_offsets.begin());
    std::vector<std::uint32_t> released(node_count - 1);
    {
        auto next = release_offsets;
        for (std::size_t node = 1; node < node_count; ++node) {
            released[next[last_phase[node]]++] = static_cast<std::uint32_t>(node);
        }
    }

    std::vector<std::uint32_t> slot(node_count);
    for (std::size_t node = 0; node < first_gate; ++node) {
        slot[node] = static_cast<std::uint32_t>(node);
    }
    std::size_t slot_count = first_gate;
    std::vector<std::uint32_t> free_slots;
    const auto release = [&](std::size_t phase) {
        for (std::size_t i = release_offsets[phase]; i < release_offsets[phase + 1]; ++i) {
            free_slots.push_back(slot[released[i]]);
        }
    };
    const auto slot_literal = [&](Literal literal) {
        return (slot[literal >> 1] << 1) | (literal & 1u);
    };

    TiledProgramHost program;
    program.gates.reserve(circuit.gates.size());
    program.level_offsets.reserve(depth + 2);
    release(0);
    for (std::size_t level = 1; level <= depth; ++level) {
        program.level_offsets.push_back(static_cast<std::uint32_t>(schedule.offsets[level - 1]));
        for (std::size_t k = schedule.offsets[level - 1]; k < schedule.offsets[level]; ++k) {
            const std::uint32_t gate = schedule.gate_indices[k];
            const std::size_t node = first_gate + gate;
            if (free_slots.empty()) {
                slot[node] = static_cast<std::uint32_t>(slot_count++);
            } else {
                slot[node] = free_slots.back();
                free_slots.pop_back();
            }
            program.gates.push_back({slot_literal(circuit.gates[gate].left),
                                     slot_literal(circuit.gates[gate].right), slot[node]});
        }
        release(level);
    }
    // Phases depth and depth + 1 both end at the last gate.
    program.level_offsets.insert(program.level_offsets.end(), 2, static_cast<std::uint32_t>(circuit.gates.size()));
    if (slot_count >= kMaxTiledIndex) {
        throw std::length_error("AIG needs too many tiled value slots");
    }
    program.slot_count = static_cast<std::uint32_t>(slot_count);

    program.output_offsets.assign(depth + 2, 0);
    for (const Literal output : circuit.outputs) {
        ++program.output_offsets[level_of(output >> 1) + 1];
    }
    std::partial_sum(program.output_offsets.begin(), program.output_offsets.end(), program.output_offsets.begin());
    program.outputs.resize(circuit.outputs.size());
    auto next = program.output_offsets;
    for (std::size_t po = 0; po < circuit.outputs.size(); ++po) {
        const Literal output = circuit.outputs[po];
        program.outputs[next[level_of(output >> 1)]++] = {static_cast<std::uint32_t>(po), slot_literal(output)};
    }

    // Greedy windows: up to kWindowPhases phases whose gates fit the staging buffer.
    // A level wider than the buffer gets a window of its own and reads gates from global memory.
    program.windows.push_back(1);
    for (std::size_t phase = 1; phase <= depth + 1;) {
        const std::size_t first = phase;
        std::size_t gates = 0;
        while (phase <= depth + 1 && phase - first < kWindowPhases) {
            const std::size_t width = program.level_offsets[phase] - program.level_offsets[phase - 1];
            if (phase > first && gates + width > kWindowGates) {
                break;
            }
            gates += width;
            ++phase;
        }
        program.windows.push_back(static_cast<std::uint32_t>(phase));
    }
    return program;
}

struct DeviceBatch {
    PatternWord* values;
    PatternWord* outputs;
    std::size_t word_count;
    PatternWord tail_mask;

    __device__ PatternWord Read(Literal literal, std::size_t word) const {
        const std::size_t node = literal >> 1;
        const PatternWord inversion = PatternWord{0} - (literal & 1u);
        return values[node * word_count + word] ^ inversion;
    }

    __device__ void Evaluate(AndGate gate, std::size_t node, std::size_t word) const {
        values[node * word_count + word] = Read(gate.left, word) & Read(gate.right, word);
    }

    __device__ void StoreOutput(Literal literal, std::size_t output, std::size_t word) const {
        const PatternWord value = Read(literal, word);
        outputs[output * word_count + word] = word + 1 == word_count ? value & tail_mask : value;
    }
};

__device__ std::size_t ThreadIndex() {
    return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ std::size_t GridStride() {
    return static_cast<std::size_t>(gridDim.x) * blockDim.x;
}

__global__ void SimulatePatterns(const AndGate* gates, const Literal* outputs, std::size_t first_gate,
                                 std::size_t gate_count, std::size_t output_count, DeviceBatch batch) {
    for (std::size_t word = ThreadIndex(); word < batch.word_count; word += GridStride()) {
        for (std::size_t i = 0; i < gate_count; ++i) {
            batch.Evaluate(gates[i], first_gate + i, word);
        }
        for (std::size_t i = 0; i < output_count; ++i) {
            batch.StoreOutput(outputs[i], i, word);
        }
    }
}

__global__ void SimulateLevel(const AndGate* gates, const std::uint32_t* level_gates,
                              std::size_t first_gate, std::size_t task_count, DeviceBatch batch) {
    // Consecutive threads prefer consecutive words in the same gate's row.
    for (std::size_t task = ThreadIndex(); task < task_count; task += GridStride()) {
        const std::size_t gate = level_gates[task / batch.word_count];
        const std::size_t word = task % batch.word_count;
        batch.Evaluate(gates[gate], first_gate + gate, word);
    }
}

__global__ void GatherOutputs(const Literal* outputs, std::size_t task_count, DeviceBatch batch) {
    for (std::size_t task = ThreadIndex(); task < task_count; task += GridStride()) {
        const std::size_t output = task / batch.word_count;
        batch.StoreOutput(outputs[output], output, task % batch.word_count);
    }
}

// Each block stages a window of consecutive phases into shared memory: their
// level and PO offsets and, unless one level alone is wider than the buffer,
// their gates. Deep AIGs make each phase latency-bound, and the staging keeps
// global loads off that critical path.
constexpr std::size_t kWindowBytes = kWindowGates * sizeof(TiledGate) + 2 * (kWindowPhases + 1) * sizeof(std::uint32_t);

struct TiledProgram {
    const TiledGate* gates;
    const std::uint32_t* level_offsets;   // depth + 2 entries; phase depth + 1 has no gates.
    const TiledOutput* outputs;
    const std::uint32_t* output_offsets;  // depth + 2 entries.
    const std::uint32_t* windows;         // Window w covers phases [windows[w], windows[w + 1]).
    std::uint32_t window_count;
    std::uint32_t input_count;
    std::uint32_t slot_count;
};

struct TiledBatch {
    const PatternWord* inputs;  // PI-major rows of word_count words.
    PatternWord* outputs;       // PO-major rows of word_count words.
    PatternWord* scratch;       // Per-block slot regions when the slots do not fit in shared memory.
    std::size_t word_count;
    std::size_t tile_begin;
    std::size_t tile_end;
    PatternWord tail_mask;
    unsigned tile_shift;        // log2(words per tile).
};

// Slot s of a tile occupies words [s << tile_shift, (s + 1) << tile_shift) of the
// block's region, so consecutive threads touch consecutive words of one slot.
// Phase p evaluates gates [level_offsets[p - 1], level_offsets[p]) and gathers
// POs [output_offsets[p - 1], output_offsets[p]).
template <bool kSharedScratch>
__global__ void __launch_bounds__(1024) SimulateTiles(TiledProgram program, TiledBatch batch) {
    extern __shared__ PatternWord shared_words[];
    const unsigned shift = batch.tile_shift;
    const std::uint32_t lane_mask = (1u << shift) - 1;
    const std::uint32_t threads = blockDim.x;
    const std::size_t region_words = static_cast<std::size_t>(program.slot_count) << shift;
    PatternWord* const scratch = kSharedScratch ? shared_words : batch.scratch + blockIdx.x * region_words;
    auto* const window_gates = reinterpret_cast<TiledGate*>(shared_words + (kSharedScratch ? region_words : 0));
    auto* const window_levels = reinterpret_cast<std::uint32_t*>(window_gates + kWindowGates);
    std::uint32_t* const window_outputs = window_levels + kWindowPhases + 1;
    const auto read = [&](std::uint32_t literal, std::uint32_t lane) {
        return scratch[((literal >> 1) << shift) + lane] ^ (PatternWord{0} - (literal & 1u));
    };
    const auto evaluate = [&](const TiledGate& gate, std::uint32_t lane) {
        return read(gate.left, lane) & read(gate.right, lane);
    };

    for (std::size_t tile = batch.tile_begin + blockIdx.x; tile < batch.tile_end; tile += gridDim.x) {
        const std::size_t base = tile << shift;
        const std::uint32_t load_tasks = (program.input_count + 1) << shift;
        for (std::uint32_t task = threadIdx.x; task < load_tasks; task += threads) {
            const std::uint32_t slot = task >> shift;
            const std::size_t word = base + (task & lane_mask);
            scratch[task] = slot != 0 && word < batch.word_count ?
                batch.inputs[(slot - 1) * batch.word_count + word] : PatternWord{0};
        }

        for (std::uint32_t window = 0; window < program.window_count; ++window) {
            // The previous phase ended with a barrier, so the buffers are free.
            const std::uint32_t first_phase = program.windows[window];
            const std::uint32_t phases = program.windows[window + 1] - first_phase;
            for (std::uint32_t i = threadIdx.x; i <= phases; i += threads) {
                window_levels[i] = program.level_offsets[first_phase - 1 + i];
                window_outputs[i] = program.output_offsets[first_phase - 1 + i];
            }
            const std::uint32_t gate_base = program.level_offsets[first_phase - 1];
            const std::uint32_t window_gate_count = program.level_offsets[first_phase - 1 + phases] - gate_base;
            const bool staged = window_gate_count <= kWindowGates;
            if (staged) {
                for (std::uint32_t i = threadIdx.x; i < window_gate_count; i += threads) {
                    window_gates[i] = program.gates[gate_base + i];
                }
            }
            __syncthreads();
            const auto load_gate = [&](std::uint32_t gate) {
                return staged ? window_gates[gate - gate_base] : program.gates[gate];
            };

            for (std::uint32_t phase = 0; phase < phases; ++phase) {
                const std::uint32_t first = window_levels[phase];
                const std::uint32_t tasks = (window_levels[phase + 1] - first) << shift;
                std::uint32_t task = threadIdx.x;
                // Two independent gates per iteration overlap their reads. No slot is both
                // read and written within a phase, so the reordering is safe.
                for (; task + threads < tasks; task += 2 * threads) {
                    const TiledGate a = load_gate(first + (task >> shift));
                    const TiledGate b = load_gate(first + ((task + threads) >> shift));
                    const std::uint32_t lane_a = task & lane_mask;
                    const std::uint32_t lane_b = (task + threads) & lane_mask;
                    const PatternWord value_a = evaluate(a, lane_a);
                    const PatternWord value_b = evaluate(b, lane_b);
                    scratch[(a.out << shift) + lane_a] = value_a;
                    scratch[(b.out << shift) + lane_b] = value_b;
                }
                if (task < tasks) {
                    const TiledGate gate = load_gate(first + (task >> shift));
                    const std::uint32_t lane = task & lane_mask;
                    scratch[(gate.out << shift) + lane] = evaluate(gate, lane);
                }

                const std::uint32_t first_output = window_outputs[phase];
                const std::uint32_t output_tasks = (window_outputs[phase + 1] - first_output) << shift;
                for (std::uint32_t task = threadIdx.x; task < output_tasks; task += threads) {
                    const TiledOutput output = program.outputs[first_output + (task >> shift)];
                    const std::uint32_t lane = task & lane_mask;
                    const std::size_t word = base + lane;
                    if (word < batch.word_count) {
                        const PatternWord value = read(output.literal, lane);
                        batch.outputs[output.po * batch.word_count + word] =
                            word + 1 == batch.word_count ? value & batch.tail_mask : value;
                    }
                }
                // Also keeps the next tile's loads from overwriting slots still being read.
                __syncthreads();
            }
        }
    }
}

unsigned GridSize(std::size_t task_count) {
    const std::size_t blocks = task_count / kThreadsPerBlock + (task_count % kThreadsPerBlock != 0);
    return static_cast<unsigned>(std::min<std::size_t>(blocks, kMaxGridBlocks));
}

struct TiledConfig {
    unsigned shift = 0;
    unsigned threads = 0;
    std::size_t grid = 0;          // Resident blocks for one chunk.
    std::size_t shared_bytes = 0;  // Dynamic shared memory: staged metadata, plus slots when shared.
    bool shared = false;
};


}  // namespace

PinnedWords::PinnedWords(std::size_t count) {
    Resize(count);
}

PinnedWords::~PinnedWords() {
    if (data_) {
        (void)cudaFreeHost(data_);
    }
}

PinnedWords::PinnedWords(PinnedWords&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)),
      capacity_(std::exchange(other.capacity_, 0)) {}

PinnedWords& PinnedWords::operator=(PinnedWords&& other) noexcept {
    if (this != &other) {
        if (data_) {
            (void)cudaFreeHost(data_);
        }
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
        capacity_ = std::exchange(other.capacity_, 0);
    }
    return *this;
}

void PinnedWords::Resize(std::size_t count) {
    if (count > capacity_) {
        void* storage = nullptr;
        CheckCuda(cudaHostAlloc(&storage, CheckedProduct(count, sizeof(PatternWord)), cudaHostAllocDefault),
                  "cudaHostAlloc");
        if (data_) {
            (void)cudaFreeHost(data_);
        }
        data_ = static_cast<PatternWord*>(storage);
        capacity_ = count;
    }
    size_ = count;
}

class GpuSimulator::Impl {
public:
    explicit Impl(const AigCircuit& circuit)
        : first_gate_(static_cast<std::size_t>(circuit.input_count) + 1),
          gate_count_(circuit.gates.size()), output_count_(circuit.outputs.size()) {
        const auto start = Clock::now();
        constexpr std::uint32_t max_node_id = UINT32_MAX >> 1;
        if (circuit.input_count > max_node_id || gate_count_ > max_node_id - circuit.input_count) {
            throw std::invalid_argument("AIG node ID exceeds the literal encoding range");
        }
        auto schedule = MakeLevelSchedule(circuit, first_gate_);
        const auto tiled = MakeTiledProgram(circuit, first_gate_, schedule);
        level_offsets_ = schedule.offsets;
        PrepareTiledShape(tiled);

        CheckCuda(cudaGetDevice(&device_), "cudaGetDevice");
        int value = 0;
        CheckCuda(cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, device_), "query SM count");
        sm_count_ = static_cast<std::size_t>(value);
        CheckCuda(cudaDeviceGetAttribute(&value, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_),
                  "query shared memory per block");
        shared_limit_ = static_cast<std::size_t>(value);
        CheckCuda(cudaFuncSetAttribute(SimulateTiles<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, value),
                  "enable large shared memory for SimulateTiles");

        for (auto& queue : queues_) {
            queue.Create();
        }
        gates_.Reserve(gate_count_);
        output_literals_.Reserve(output_count_);
        level_gates_.Reserve(gate_count_);
        tiled_gates_.Reserve(tiled.gates.size());
        tiled_level_offsets_.Reserve(tiled.level_offsets.size());
        tiled_outputs_.Reserve(tiled.outputs.size());
        tiled_output_offsets_.Reserve(tiled.output_offsets.size());
        tiled_windows_.Reserve(tiled.windows.size());
        levelized_bytes_ = ByteSize(circuit.gates) + ByteSize(circuit.outputs) + ByteSize(schedule.gate_indices);
        tiled_bytes_ = ByteSize(tiled.gates) + ByteSize(tiled.level_offsets) + ByteSize(tiled.outputs) +
                       ByteSize(tiled.output_offsets) + ByteSize(tiled.windows);

        const auto stream = queues_[0].stream();
        try {
            Upload(gates_.data(), circuit.gates, stream);
            Upload(output_literals_.data(), circuit.outputs, stream);
            Upload(level_gates_.data(), schedule.gate_indices, stream);
            Upload(tiled_gates_.data(), tiled.gates, stream);
            Upload(tiled_level_offsets_.data(), tiled.level_offsets, stream);
            Upload(tiled_outputs_.data(), tiled.outputs, stream);
            Upload(tiled_output_offsets_.data(), tiled.output_offsets, stream);
            Upload(tiled_windows_.data(), tiled.windows, stream);
            CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize (circuit upload)");
        } catch (...) {
            (void)cudaStreamSynchronize(stream);
            throw;
        }
        tiled_program_ = {tiled_gates_.data(), tiled_level_offsets_.data(), tiled_outputs_.data(),
                          tiled_output_offsets_.data(), tiled_windows_.data(),
                          static_cast<std::uint32_t>(tiled.windows.size() - 1), circuit.input_count, tiled.slot_count};
        setup_ms_ = ElapsedMs(start);
    }

    GpuRunInfo Run(std::size_t pattern_count, const PatternWord* inputs, PatternWord* outputs, GpuKernel kernel) {
        if (kernel != GpuKernel::PatternOnly && kernel != GpuKernel::GatePattern && kernel != GpuKernel::Tiled) {
            throw std::invalid_argument("Unknown GPU simulation kernel");
        }
        const std::size_t words = PackedWordCount(pattern_count);
        const std::size_t input_words = CheckedProduct(first_gate_ - 1, words);
        const std::size_t output_words = CheckedProduct(output_count_, words);
        if ((input_words != 0 && inputs == nullptr) || (output_words != 0 && outputs == nullptr)) {
            throw std::invalid_argument("Missing host buffer for a nonempty batch");
        }

        GpuRunInfo info;
        if (output_words == 0) {
            return info;
        }
        const DeviceScope device(device_);
        CheckCuda(device.status(), "select CUDA device for the simulator");
        const std::size_t tail_bits = pattern_count % kPatternsPerWord;
        const PatternWord tail_mask = tail_bits == 0 ? ~PatternWord{0} : (PatternWord{1} << tail_bits) - 1;
        if (kernel == GpuKernel::Tiled) {
            RunTiled(words, inputs, outputs, tail_mask, info);
        } else {
            RunLevelized(kernel, words, inputs, outputs, tail_mask, info);
        }
        return info;
    }

    void set_tiled_options(const TiledOptions& options) {
        const std::size_t lanes = options.words_per_tile;
        if (lanes != 0 && (lanes & (lanes - 1)) != 0) {
            throw std::invalid_argument("Words per tile must be a power of two");
        }
        const unsigned threads = options.threads_per_block;
        if (threads != 0 && (threads % 32 != 0 || threads > 1024)) {
            throw std::invalid_argument("Threads per block must be a multiple of 32 up to 1024");
        }
        options_ = options;
        cached_words_ = 0;
    }

    int device() const noexcept { return device_; }
    double setup_ms() const noexcept { return setup_ms_; }
    std::size_t input_count() const noexcept { return first_gate_ - 1; }
    std::size_t output_count() const noexcept { return output_count_; }

private:
    void PrepareTiledShape(const TiledProgramHost& tiled) {
        slot_count_ = tiled.slot_count;
        max_phase_tasks_ = first_gate_;
        for (std::size_t phase = 1; phase < tiled.level_offsets.size(); ++phase) {
            max_phase_tasks_ = std::max({max_phase_tasks_,
                                         std::size_t{tiled.level_offsets[phase] - tiled.level_offsets[phase - 1]},
                                         std::size_t{tiled.output_offsets[phase] - tiled.output_offsets[phase - 1]}});
        }
    }

    // Occupancy-limited launch shape of one candidate, or no value if it cannot run.
    std::optional<TiledConfig> MakeTiledConfig(std::size_t words, std::size_t shift, bool shared, unsigned threads,
                                               std::size_t scratch_budget) const {
        const std::size_t region_words = static_cast<std::size_t>(slot_count_) << shift;
        if (region_words >= kMaxTiledIndex || (max_phase_tasks_ << shift) >= kMaxTiledIndex) {
            return std::nullopt;
        }
        const std::size_t region_bytes = region_words * sizeof(PatternWord);
        const std::size_t dynamic_bytes = (shared ? region_bytes : 0) + kWindowBytes;
        if (dynamic_bytes > shared_limit_) {
            return std::nullopt;
        }
        int per_sm = 0;
        CheckCuda(shared ?
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, SimulateTiles<true>, threads, dynamic_bytes) :
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, SimulateTiles<false>, threads, dynamic_bytes),
            "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
        std::size_t grid = std::min(CeilDiv(words, std::size_t{1} << shift), sm_count_ * static_cast<std::size_t>(per_sm));
        if (options_.max_blocks != 0) {
            grid = std::min(grid, options_.max_blocks);
        }
        if (!shared) {
            grid = std::min(grid, scratch_budget / region_bytes);
        }
        if (grid == 0) {
            return std::nullopt;
        }
        return TiledConfig{static_cast<unsigned>(shift), threads, grid, dynamic_bytes, shared};
    }

    void LaunchTiled(const TiledConfig& config, const TiledBatch& batch, unsigned blocks, cudaStream_t stream) const {
        if (config.shared) {
            SimulateTiles<true><<<blocks, config.threads, config.shared_bytes, stream>>>(tiled_program_, batch);
        } else {
            SimulateTiles<false><<<blocks, config.threads, config.shared_bytes, stream>>>(tiled_program_, batch);
        }
        CheckCuda(cudaGetLastError(), "launch SimulateTiles");
    }

    // Device time of one full-batch launch. Kernel time does not depend on the
    // simulated values, so the buffers need not hold a batch.
    double TimeTiled(const TiledConfig& config, std::size_t words) {
        const std::size_t tiles = CeilDiv(words, std::size_t{1} << config.shift);
        if (!config.shared) {
            scratch_.Reserve(CheckedProduct(config.grid, static_cast<std::size_t>(slot_count_) << config.shift));
        }
        const TiledBatch batch{inputs_.data(), outputs_.data(), scratch_.data(), words, 0, tiles,
                               ~PatternWord{0}, config.shift};
        const CudaQueue& queue = queues_[0];
        double best = std::numeric_limits<double>::infinity();
        // The first launch of a shape can pay for reconfiguring shared memory.
        for (int run = 0; run < 2; ++run) {
            queue.Record(kInputsReady);
            LaunchTiled(config, batch, static_cast<unsigned>(config.grid), queue.stream());
            queue.Record(kKernelsDone);
            CheckCuda(cudaStreamSynchronize(queue.stream()), "cudaStreamSynchronize (tiled tuning)");
            best = std::min(best, ElapsedBetween(queue.event(kInputsReady), queue.event(kKernelsDone)));
        }
        return best;
    }

    // Measures candidate configurations and keeps the fastest, once per batch size.
    // Tile widths span W / (8 SMs) to 4 W / SMs words: narrower tiles cost more
    // waves and wider ones idle SMs. The first stage tries each width and slot
    // placement at 256 threads; the second tries other block sizes around the best.
    TiledConfig ChooseTiled(std::size_t words, double& tune_ms) {
        if (cached_words_ == words) {
            return cached_config_;
        }
        const auto tune_start = Clock::now();
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CheckCuda(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
        const std::size_t scratch_budget = (free_bytes + scratch_.capacity() * sizeof(PatternWord)) / 2;

        const auto floor_log2 = [](std::size_t value) {
            std::size_t shift = 0;
            while ((std::size_t{2} << shift) <= value) {
                ++shift;
            }
            return shift;
        };
        const auto ceil_log2 = [](std::size_t value) {
            std::size_t shift = 0;
            while ((std::size_t{1} << shift) < value) {
                ++shift;
            }
            return shift;
        };
        std::size_t first_shift = floor_log2(std::max<std::size_t>(1, words / (8 * sm_count_)));
        std::size_t last_shift = std::min(ceil_log2(words), ceil_log2(std::max<std::size_t>(1, 4 * words / sm_count_)));
        if (options_.words_per_tile != 0) {
            first_shift = last_shift = ceil_log2(options_.words_per_tile);
        }
        std::vector<bool> placements;
        for (const bool shared : {true, false}) {
            if (options_.scratch == TiledScratch::Auto ||
                options_.scratch == (shared ? TiledScratch::Shared : TiledScratch::Global)) {
                placements.push_back(shared);
            }
        }
        const unsigned first_threads = options_.threads_per_block != 0 ? options_.threads_per_block : 256;

        std::vector<TiledConfig> candidates;
        for (std::size_t shift = first_shift; shift <= last_shift; ++shift) {
            for (const bool shared : placements) {
                if (const auto config = MakeTiledConfig(words, shift, shared, first_threads, scratch_budget)) {
                    candidates.push_back(*config);
                }
            }
        }
        if (candidates.empty()) {
            throw std::runtime_error("No tiled launch configuration fits this AIG on the device");
        }
        TiledConfig best = candidates.front();
        double best_ms = std::numeric_limits<double>::infinity();
        const auto consider = [&](const TiledConfig& config) {
            const double ms = TimeTiled(config, words);
            if (ms < best_ms) {
                best_ms = ms;
                best = config;
            }
        };
        if (candidates.size() > 1 || options_.threads_per_block == 0) {
            inputs_.Reserve(std::max<std::size_t>(CheckedProduct(first_gate_ - 1, words), 1));
            outputs_.Reserve(CheckedProduct(output_count_, words));
            for (const auto& config : candidates) {
                consider(config);
            }
        }
        if (options_.threads_per_block == 0) {
            const TiledConfig center = best;
            for (std::size_t shift = center.shift > first_shift ? center.shift - 1 : center.shift;
                 shift <= std::min<std::size_t>(center.shift + 1, last_shift); ++shift) {
                for (const unsigned threads : {64u, 128u, 512u, 1024u}) {
                    if (const auto config = MakeTiledConfig(words, shift, center.shared, threads, scratch_budget)) {
                        consider(*config);
                    }
                }
            }
        }
        cached_words_ = words;
        cached_config_ = best;
        tune_ms = ElapsedMs(tune_start);
        return best;
    }

    void RunLevelized(GpuKernel kernel, std::size_t words, const PatternWord* inputs, PatternWord* outputs,
                      PatternWord tail_mask, GpuRunInfo& info) {
        const std::size_t input_words = CheckedProduct(first_gate_ - 1, words);
        const std::size_t output_words = CheckedProduct(output_count_, words);
        const std::size_t value_words = CheckedProduct(first_gate_ + gate_count_, words);
        values_.Reserve(value_words);
        outputs_.Reserve(output_words);

        const DeviceBatch batch{values_.data(), outputs_.data(), words, tail_mask};
        const CudaQueue& queue = queues_[0];
        const auto stream = queue.stream();
        auto& timings = info.timings;
        try {
            queue.Record(kBegin);
            if (input_words != 0) {
                CheckCuda(cudaMemcpyAsync(batch.values + words, inputs, input_words * sizeof(PatternWord),
                                          cudaMemcpyHostToDevice, stream),
                          "cudaMemcpyAsync (host to device)");
            }
            queue.Record(kInputsReady);
            CheckCuda(cudaMemsetAsync(batch.values, 0, words * sizeof(PatternWord), stream),
                      "cudaMemsetAsync (constant node)");

            const auto launch_start = Clock::now();
            timings.kernel_launches = LaunchLevelized(kernel, batch, output_words);
            timings.host_launch_ms = ElapsedMs(launch_start);
            queue.Record(kKernelsDone);

            CheckCuda(cudaMemcpyAsync(outputs, batch.outputs, output_words * sizeof(PatternWord),
                                      cudaMemcpyDeviceToHost, stream),
                      "cudaMemcpyAsync (device to host)");
            queue.Record(kOutputsReady);
            const auto wait_start = Clock::now();
            CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize (simulation)");
            timings.host_wait_ms = ElapsedMs(wait_start);
        } catch (...) {
            // The caller's input and the result buffers must stay alive during queued copies.
            (void)cudaStreamSynchronize(stream);
            throw;
        }

        if (input_words != 0) {
            timings.h2d_ms = ElapsedBetween(queue.event(kBegin), queue.event(kInputsReady));
        }
        timings.kernel_ms = ElapsedBetween(queue.event(kInputsReady), queue.event(kKernelsDone));
        timings.d2h_ms = ElapsedBetween(queue.event(kKernelsDone), queue.event(kOutputsReady));
        timings.device_ms = ElapsedBetween(queue.event(kBegin), queue.event(kOutputsReady));
        timings.chunks = 1;
        info.launch.device_bytes = levelized_bytes_ + (value_words + output_words) * sizeof(PatternWord);
    }

    std::size_t LaunchLevelized(GpuKernel kernel, DeviceBatch batch, std::size_t output_words) const {
        const auto stream = queues_[0].stream();
        // The runtime's last error is thread-local and may predate this batch.
        (void)cudaGetLastError();
        if (kernel == GpuKernel::PatternOnly) {
            SimulatePatterns<<<GridSize(batch.word_count), kThreadsPerBlock, 0, stream>>>(
                gates_.data(), output_literals_.data(), first_gate_, gate_count_, output_count_, batch);
            CheckCuda(cudaGetLastError(), "launch SimulatePatterns");
            return 1;
        }

        // Stream ordering makes each level's results visible to the next level.
        for (std::size_t level = 1; level < level_offsets_.size(); ++level) {
            const std::size_t first = level_offsets_[level - 1];
            const std::size_t tasks = (level_offsets_[level] - first) * batch.word_count;
            SimulateLevel<<<GridSize(tasks), kThreadsPerBlock, 0, stream>>>(
                gates_.data(), level_gates_.data() + first, first_gate_, tasks, batch);
            CheckCuda(cudaGetLastError(), "launch SimulateLevel");
        }
        GatherOutputs<<<GridSize(output_words), kThreadsPerBlock, 0, stream>>>(
            output_literals_.data(), output_words, batch);
        CheckCuda(cudaGetLastError(), "launch GatherOutputs");
        return level_offsets_.size();
    }

    void RunTiled(std::size_t words, const PatternWord* inputs, PatternWord* outputs, PatternWord tail_mask,
                  GpuRunInfo& info) {
        const std::size_t input_count = first_gate_ - 1;
        const std::size_t input_words = CheckedProduct(input_count, words);
        const std::size_t output_words = CheckedProduct(output_count_, words);
        const TiledConfig config = ChooseTiled(words, info.timings.tune_ms);
        const std::size_t lanes = std::size_t{1} << config.shift;
        const std::size_t tiles = CeilDiv(words, lanes);
        const std::size_t region_words = static_cast<std::size_t>(slot_count_) << config.shift;

        // Chunks overlap copies with kernels, which needs page-locked host memory.
        // They are opt-in: on an RTX 4060 Laptop GPU under WSL2, four chunks never
        // beat one on the EPFL circuits, because each chunk fills fewer SMs per wave
        // of tiles and the copies gain little overlap.
        const bool pinned = (input_words == 0 || IsPinned(inputs)) && IsPinned(outputs);
        std::size_t chunks = 1;
        if (pinned && options_.max_chunks > 1) {
            chunks = std::min({options_.max_chunks, kMaxChunks, tiles});
        }
        const std::size_t tiles_per_chunk = CeilDiv(tiles, chunks);
        chunks = CeilDiv(tiles, tiles_per_chunk);
        const std::size_t grid = std::min(tiles_per_chunk, config.grid);

        inputs_.Reserve(std::max<std::size_t>(input_words, 1));
        outputs_.Reserve(output_words);
        const std::size_t scratch_words = config.shared ? 0 : CheckedProduct(chunks * grid, region_words);
        if (!config.shared) {
            scratch_.Reserve(scratch_words);
        }

        auto& timings = info.timings;
        const std::size_t pitch = words * sizeof(PatternWord);
        (void)cudaGetLastError();
        try {
            for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
                const CudaQueue& queue = queues_[chunk];
                const auto stream = queue.stream();
                const std::size_t tile_begin = chunk * tiles_per_chunk;
                const std::size_t tile_end = std::min(tiles, tile_begin + tiles_per_chunk);
                const std::size_t word_begin = tile_begin * lanes;
                const std::size_t width = (std::min(words, tile_end * lanes) - word_begin) * sizeof(PatternWord);

                // Timing events between pipelined steps would serialize the streams under
                // WDDM (Windows and WSL2), so a pipeline is timed only as a whole.
                if (chunk == 0) {
                    queue.Record(kBegin);
                } else {
                    queue.WaitFor(queues_[0].event(kBegin));
                }
                if (input_words != 0) {
                    CheckCuda(chunks == 1 ?
                        cudaMemcpyAsync(inputs_.data(), inputs, input_words * sizeof(PatternWord),
                                        cudaMemcpyHostToDevice, stream) :
                        cudaMemcpy2DAsync(inputs_.data() + word_begin, pitch, inputs + word_begin, pitch,
                                          width, input_count, cudaMemcpyHostToDevice, stream),
                        "cudaMemcpyAsync (host to device)");
                }
                if (chunks == 1) {
                    queue.Record(kInputsReady);
                }

                const TiledBatch batch{inputs_.data(), outputs_.data(),
                                       config.shared ? nullptr : scratch_.data() + chunk * grid * region_words,
                                       words, tile_begin, tile_end, tail_mask, config.shift};
                const unsigned blocks = static_cast<unsigned>(std::min(tile_end - tile_begin, grid));
                const auto launch_start = Clock::now();
                LaunchTiled(config, batch, blocks, stream);
                timings.host_launch_ms += ElapsedMs(launch_start);
                if (chunks == 1) {
                    queue.Record(kKernelsDone);
                }

                CheckCuda(chunks == 1 ?
                    cudaMemcpyAsync(outputs, outputs_.data(), output_words * sizeof(PatternWord),
                                    cudaMemcpyDeviceToHost, stream) :
                    cudaMemcpy2DAsync(outputs + word_begin, pitch, outputs_.data() + word_begin, pitch,
                                      width, output_count_, cudaMemcpyDeviceToHost, stream),
                    "cudaMemcpyAsync (device to host)");
                if (chunk != 0) {
                    queue.RecordDone();
                    queues_[0].WaitFor(queue.done());
                }
            }
            queues_[0].Record(kOutputsReady);
            // Queue 0 waits for every chunk.
            const auto wait_start = Clock::now();
            CheckCuda(cudaStreamSynchronize(queues_[0].stream()), "cudaStreamSynchronize (simulation)");
            timings.host_wait_ms = ElapsedMs(wait_start);
        } catch (...) {
            for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
                (void)cudaStreamSynchronize(queues_[chunk].stream());
            }
            throw;
        }

        const CudaQueue& queue = queues_[0];
        if (chunks == 1) {
            if (input_words != 0) {
                timings.h2d_ms = ElapsedBetween(queue.event(kBegin), queue.event(kInputsReady));
            }
            timings.kernel_ms = ElapsedBetween(queue.event(kInputsReady), queue.event(kKernelsDone));
            timings.d2h_ms = ElapsedBetween(queue.event(kKernelsDone), queue.event(kOutputsReady));
        }
        timings.device_ms = ElapsedBetween(queue.event(kBegin), queue.event(kOutputsReady));
        timings.kernel_launches = chunks;
        timings.chunks = chunks;
        info.launch = {tiled_bytes_ + (input_words + output_words + scratch_words) * sizeof(PatternWord),
                       lanes, grid, config.threads, slot_count_, config.shared};
    }

    const std::size_t first_gate_;
    const std::size_t gate_count_;
    const std::size_t output_count_;
    std::vector<std::size_t> level_offsets_;
    std::uint32_t slot_count_ = 0;
    std::size_t max_phase_tasks_ = 0;
    std::size_t levelized_bytes_ = 0;
    std::size_t tiled_bytes_ = 0;
    int device_ = 0;
    std::size_t sm_count_ = 0;
    std::size_t shared_limit_ = 0;
    double setup_ms_ = 0.0;
    TiledOptions options_;
    std::size_t cached_words_ = 0;
    TiledConfig cached_config_;
    std::array<CudaQueue, kMaxChunks> queues_;
    DeviceBuffer<AndGate> gates_;
    DeviceBuffer<Literal> output_literals_;
    DeviceBuffer<std::uint32_t> level_gates_;
    DeviceBuffer<TiledGate> tiled_gates_;
    DeviceBuffer<std::uint32_t> tiled_level_offsets_;
    DeviceBuffer<TiledOutput> tiled_outputs_;
    DeviceBuffer<std::uint32_t> tiled_output_offsets_;
    DeviceBuffer<std::uint32_t> tiled_windows_;
    TiledProgram tiled_program_{};
    DeviceBuffer<PatternWord> values_;
    DeviceBuffer<PatternWord> inputs_;
    DeviceBuffer<PatternWord> outputs_;
    DeviceBuffer<PatternWord> scratch_;
};

GpuSimulator::GpuSimulator(const AigCircuit& circuit) : impl_(std::make_unique<Impl>(circuit)) {}

GpuSimulator::~GpuSimulator() {
    const DeviceScope device(impl_->device());
    impl_.reset();
}

GpuBatchResult GpuSimulator::Run(const PackedBatch& inputs, GpuKernel kernel) {
    const auto start = Clock::now();
    const std::size_t words = PackedWordCount(inputs.pattern_count);
    if (inputs.words.size() != CheckedProduct(impl_->input_count(), words)) {
        throw std::invalid_argument("Packed input size does not match the AIG and pattern count");
    }
    GpuBatchResult result;
    result.outputs.pattern_count = inputs.pattern_count;
    result.outputs.words.resize(CheckedProduct(impl_->output_count(), words));
    auto info = impl_->Run(inputs.pattern_count, inputs.words.data(), result.outputs.words.data(), kernel);
    result.timings = info.timings;
    result.launch = info.launch;
    result.timings.wall_ms = ElapsedMs(start);
    return result;
}

GpuRunInfo GpuSimulator::Run(const PackedBatch& inputs, GpuKernel kernel, PackedBatch& outputs) {
    const auto start = Clock::now();
    const std::size_t words = PackedWordCount(inputs.pattern_count);
    if (inputs.words.size() != CheckedProduct(impl_->input_count(), words)) {
        throw std::invalid_argument("Packed input size does not match the AIG and pattern count");
    }
    outputs.pattern_count = inputs.pattern_count;
    outputs.words.resize(CheckedProduct(impl_->output_count(), words));
    auto info = impl_->Run(inputs.pattern_count, inputs.words.data(), outputs.words.data(), kernel);
    info.timings.wall_ms = ElapsedMs(start);
    return info;
}

GpuRunInfo GpuSimulator::Run(std::size_t pattern_count, const PatternWord* inputs, PatternWord* outputs,
                             GpuKernel kernel) {
    const auto start = Clock::now();
    auto info = impl_->Run(pattern_count, inputs, outputs, kernel);
    info.timings.wall_ms = ElapsedMs(start);
    return info;
}

void GpuSimulator::set_tiled_options(const TiledOptions& options) {
    impl_->set_tiled_options(options);
}

double GpuSimulator::setup_ms() const noexcept {
    return impl_->setup_ms();
}

}  // namespace aig_sim
