// Modified by Bert8799 on 2025-12-24
#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__
void forward_kernel(const float* Q, const float* K, const float* V, const int N, const int d,
                    const int Tc, const int Tr, const int Bc, const int Br, const float softmax_scale,
                    float* l, float *m, float* O) {
    int tx = threadIdx.x;
    int bx = blockIdx.x; int by = blockIdx.y;  // batch and head index

    // Offset into Q,K,V,O,l,m - different for each batch and head
    int qkv_offset = (bx * gridDim.y * N * d) + (by * N * d);  // gridDim.y = nh
    int lm_offset = (bx * gridDim.y * N) + (by * N);  // offset for l and m

    extern __shared__ float sram[];
    int qtile_size = Br * d;  // size of Qi
    int kvtile_size = Bc * d;  // size of Kj, Vj
    float* Qi = sram;
    float* Kj = &sram[qtile_size];
    float* Vj = &sram[qtile_size + kvtile_size];
    float* S = &sram[qtile_size + 2 * kvtile_size];

    for (int j =0; j < Tc; j++) {
        // Load Kj, Vj to SRAM
        for (int x = 0; x < d; x++) {
            Kj[(tx * d) + x] = K[qkv_offset + (kvtile_size * j) + (tx * d) + x];
            Vj[(tx * d) + x] = V[qkv_offset + (kvtile_size * j) + (tx * d) + x];
        }

        // since Bc = 32 threads per block, warp size = 32, no need to __syncthreads()
        // __syncthreads();

        for (int i = 0; i < Tr; i++) {
            // Load Qi to SRAM, l and m to registers
            for (int x = 0; x < d; x++) {
                Qi[(tx * d) + x] = Q[qkv_offset + (qtile_size * i) + (tx * d) + x];
            }

            // >>> Drawback here: load l and m from HBM >>>
            // Batch/Head offset + query block offset + thread offset
            float row_m_prev = m[lm_offset + (Br * i) + tx];
            float row_l_prev = l[lm_offset + (Br * i) + tx];

            // S = QK^T, row_m = rowmax(S)
            float row_m = -INFINITY;
            for (int y = 0; y < Bc; y++) {
                float sum = 0;
                for (int x = 0; x < d; x++) {
                    sum += Qi[(tx * d) + x] * Kj[(y * d) + x];
                }
                sum *= softmax_scale;
                S[(Bc * tx) + y] = sum;
                if (sum > row_m)
                    row_m = sum;
            }

            // P = exp(S - row_m), row_l = rowsum(P)
            float row_l = 0;
            for (int y = 0; y < Bc; y++) {
                S[(Bc * tx) + y] = __expf(S[(Bc * tx) + y] - row_m);
                row_l += S[(Bc * tx) + y];
            }

            // Compute new m and l
            float row_m_new = fmaxf(row_m, row_m_prev);
            float row_l_new = (__expf(row_m_prev - row_m_new) * row_l_prev) + (__expf(row_m - row_m_new) * row_l);
            
            // Write O, l, m to HBM
            for (int x = 0; x < d; x++) {
                // >>> Drawback here: read O from HBM >>>
                float o_prev = O[qkv_offset + (qtile_size * i) + (tx * d) + x];
                float pv = 0;  // Pij * Vj
                for (int y = 0; y < Bc; y++) {
                    pv += S[(Bc * tx) + y] * Vj[(y * d) + x];
                }
                // >>> Drawback here: write O back to HBM >>>
                O[qkv_offset + (qtile_size * i) + (tx * d) + x] = (1 / row_l_new) \
                    * ((row_l_prev * __expf(row_m_prev - row_m_new) * o_prev) \
                    + (__expf(row_m - row_m_new) * pv));
            }
            // >>> Drawback here: write l and m back to HBM >>>
            m[lm_offset + (Br * i) + tx] = row_m_new;
            l[lm_offset + (Br * i) + tx] = row_l_new;
        }
    }
}

torch::Tensor forward_v1(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    // block size can be determined at compile time
    // offical implementation which use a template kernel
    const int Bc = 32;  // block size for key/value
    const int Br = 32;  // block size for query

    // Q,K,V: (B, nh, N, d)
    const int B = Q.size(0);
    const int nh = Q.size(1);
    const int N = Q.size(2);
    const int d = Q.size(3);

    const int Tc = ceil((float) N / Bc);  // number of key/value blocks
    const int Tr = ceil((float) N / Br);  // number of query blocks

    const float softmax_scale = 1.0f / sqrtf((float) d);

    auto O = torch::zeros_like(Q);  // output
    auto l = torch::zeros({B, nh, N}); // normalizer
    auto m = torch::full({B, nh, N}, -INFINITY); // max logits
    torch::Device device(torch::kCUDA);
    l = l.to(device); m = m.to(device);

    // key/value tile + S + query tile in SRAM
    const int sram_size = (2 * Bc * d * sizeof(float)) + (Bc * Br * sizeof(float)) + (Br * d * sizeof(float));
    int max_sram_size;
    cudaDeviceGetAttribute(&max_sram_size, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
    printf("Max shared memory: %d, requested shared memory: %d\n", max_sram_size, sram_size);

    dim3 grid_dim(B, nh);  // batch_size x num_heads
    dim3 block_dim(Br);  // Br threads per block

    forward_kernel<<<grid_dim, block_dim, sram_size>>>(
        Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(),
        N, d, Tc, Tr, Bc, Br, softmax_scale,
        l.data_ptr<float>(), m.data_ptr<float>(), O.data_ptr<float>());
    return O;
}