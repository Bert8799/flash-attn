// Modified by Bert8799 on 2025-12-24
#include <pybind11/pybind11.h>
#include <torch/extension.h>

torch::Tensor forward_v1(torch::Tensor q, torch::Tensor k, torch::Tensor v);
torch::Tensor forward_v2(torch::Tensor q, torch::Tensor k, torch::Tensor v);

PYBIND11_MODULE(flash_attn, m) {
    m.def("forward_v1", &forward_v1, "Flash Attention V1 forward");
    m.def("forward_v2", &forward_v2, "Flash Attention V2 forward");
}