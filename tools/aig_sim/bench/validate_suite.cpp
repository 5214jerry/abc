// Checks every circuit of the benchmark suite with the reader that
// benchmark.cpp uses, and compares the three GPU kernels with a CPU
// bit-parallel reference on random patterns whose count leaves the last
// packed word partial.
//
//   nvcc -std=c++17 -O2 -arch=native -Isrc -Itools/aig_sim tools/aig_sim/gpu_sim.cu \
//       tools/aig_sim/bench/validate_suite.cpp -o build/aig_bench/validate_suite
//   build/aig_bench/validate_suite build/aig_bench/suite [PATTERNS]

#include "gpu_sim.h"

#include "misc/util/abc_namespaces.h"
#include "aig/miniaig/miniaig.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace aig_sim;
namespace fs = std::filesystem;

AigCircuit ReadCircuit(const fs::path& path) {
    auto filename = path.string();
    const std::unique_ptr<Mini_Aig_t, decltype(&Mini_AigStop)> aig(Mini_AigerRead(filename.data(), 0), Mini_AigStop);
    if (!aig || Mini_AigRegNum(aig.get()) != 0 || !Mini_AigIsNormalized(aig.get())) {
        throw std::runtime_error("not a normalized combinational binary AIGER file");
    }
    AigCircuit circuit;
    circuit.input_count = static_cast<std::uint32_t>(Mini_AigPiNum(aig.get()));
    int id = 0;
    Mini_AigForEachAnd(aig.get(), id) {
        circuit.gates.push_back({static_cast<Literal>(Mini_AigNodeFanin0(aig.get(), id)),
                                 static_cast<Literal>(Mini_AigNodeFanin1(aig.get(), id))});
    }
    Mini_AigForEachPo(aig.get(), id) {
        circuit.outputs.push_back(static_cast<Literal>(Mini_AigNodeFanin0(aig.get(), id)));
    }
    return circuit;
}

// Bit-parallel CPU reference: values[node * words + w].
PackedBatch Reference(const AigCircuit& circuit, const PackedBatch& inputs) {
    const std::size_t words = PackedWordCount(inputs.pattern_count);
    const std::size_t first_gate = std::size_t{1} + circuit.input_count;
    std::vector<PatternWord> values((first_gate + circuit.gates.size()) * words, 0);
    std::copy(inputs.words.begin(), inputs.words.end(), values.begin() + words);
    auto read = [&](Literal literal, std::size_t w) {
        const PatternWord value = values[(literal >> 1) * words + w];
        return (literal & 1) ? ~value : value;
    };
    for (std::size_t g = 0; g < circuit.gates.size(); ++g) {
        PatternWord* out = &values[(first_gate + g) * words];
        for (std::size_t w = 0; w < words; ++w) {
            out[w] = read(circuit.gates[g].left, w) & read(circuit.gates[g].right, w);
        }
    }
    const std::size_t tail = inputs.pattern_count % kPatternsPerWord;
    const PatternWord tail_mask = tail ? (PatternWord{1} << tail) - 1 : ~PatternWord{0};
    PackedBatch outputs;
    outputs.pattern_count = inputs.pattern_count;
    outputs.words.resize(circuit.outputs.size() * words);
    for (std::size_t o = 0; o < circuit.outputs.size(); ++o) {
        for (std::size_t w = 0; w < words; ++w) {
            outputs.words[o * words + w] = read(circuit.outputs[o], w) & (w + 1 == words ? tail_mask : ~PatternWord{0});
        }
    }
    return outputs;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: validate_suite SUITE_DIR [PATTERNS]\n";
        return 2;
    }
    const std::size_t patterns = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1000;
    std::vector<fs::path> files;
    for (const auto& entry : fs::recursive_directory_iterator(argv[1])) {
        if (entry.is_regular_file() && entry.path().extension() == ".aig") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());

    const struct {
        const char* name;
        GpuKernel kernel;
    } kernels[] = {{"pattern", GpuKernel::PatternOnly}, {"gate", GpuKernel::GatePattern}, {"tiled", GpuKernel::Tiled}};
    std::mt19937_64 rng(20261211);
    int failures = 0;
    for (const auto& file : files) {
        const std::string label = file.parent_path().filename().string() + "/" + file.stem().string();
        try {
            const AigCircuit circuit = ReadCircuit(file);
            PackedBatch inputs;
            inputs.pattern_count = patterns;
            inputs.words.resize(circuit.input_count * PackedWordCount(patterns));
            for (auto& word : inputs.words) {
                word = rng();
            }
            const PackedBatch expected = Reference(circuit, inputs);
            GpuSimulator simulator(circuit);
            std::string bad;
            for (const auto& k : kernels) {
                if (simulator.Run(inputs, k.kernel).outputs.words != expected.words) {
                    bad += std::string(bad.empty() ? "" : ",") + k.name;
                }
            }
            if (!bad.empty()) {
                ++failures;
                std::cout << "MISMATCH " << label << " (" << bad << ")\n";
            }
        } catch (const std::exception& error) {
            ++failures;
            std::cout << "ERROR " << label << ": " << error.what() << "\n";
        }
    }
    std::cout << files.size() - failures << " of " << files.size() << " circuits match the CPU reference on "
              << patterns << " patterns\n";
    return failures ? 1 : 0;
}
