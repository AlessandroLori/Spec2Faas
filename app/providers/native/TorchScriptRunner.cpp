// Generic CPU TorchScript tensor runtime. No benchmark-specific logic.
#include <torch/script.h>
#include <torch/version.h>
#include <ATen/Parallel.h>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>
#include <vector>
#include <cmath>

int main(int argc, char** argv) {
    try {
        std::locale::global(std::locale::classic());
        if (argc == 2 && std::string(argv[1]) == "--version") {
            std::cout << "torchscript-runner-v1 " << TORCH_VERSION << std::endl;
            return 0;
        }
        if (argc < 3 || argc > 10) throw std::runtime_error("Usage: torchscript-runner MODEL DIM [DIM ...]");
        std::vector<int64_t> shape;
        size_t count = 1;
        for (int i = 2; i < argc; ++i) {
            std::string arg(argv[i]); size_t end = 0;
            long long dim = std::stoll(arg, &end);
            if (end != arg.size() || dim <= 0 || dim > 16777216 || count > 16777216 / static_cast<size_t>(dim))
                throw std::runtime_error("Invalid tensor dimensions");
            count *= static_cast<size_t>(dim); shape.push_back(dim);
        }
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "IEEE float32 required");
        // amd64 image only; little-endian contiguous float32 inputs.
        at::set_num_threads(1);
        at::set_num_interop_threads(1);
        auto module = torch::jit::load(argv[1], torch::kCPU);
        module.eval();
        // Match the source runtime default: eval() alone does not disable autograd.
        std::cout << "READY" << std::endl;
        std::string path;
        while (std::getline(std::cin, path)) {
            if (path == "QUIT") return 0;
            if (path.empty() || path.size() > 4096) throw std::runtime_error("Invalid input tensor path");
            std::vector<float> data(count);
            std::ifstream input(path, std::ios::binary);
            if (!input.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(count * sizeof(float))) ||
                input.peek() != std::char_traits<char>::eof()) throw std::runtime_error("Incorrect input tensor byte count");
            auto tensor = torch::from_blob(data.data(), shape, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
            auto out = module.forward({tensor}).toTensor().to(torch::kCPU).to(torch::kFloat32).contiguous().view({-1});
            if (out.numel() > 16777216) throw std::runtime_error("Output tensor too large");
            const float* values = out.data_ptr<float>();
            std::cout << '[' << std::setprecision(std::numeric_limits<float>::max_digits10);
            for (int64_t i = 0; i < out.numel(); ++i) {
                if (!std::isfinite(values[i])) throw std::runtime_error("Nonfinite output tensor");
                if (i) std::cout << ',';
                std::cout << values[i];
            }
            std::cout << ']' << std::endl;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "TorchScript runtime: " << e.what() << std::endl;
        return 1;
    }
}
