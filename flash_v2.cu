// Modified by Bert8799 on 2025-12-24
#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__
void forward_kernel(const float* Q, const float* K, const float* V, const int N, const int d,
                    const int Tc, const int Tr, const int Bc, const int Br, const float softmax_scale,
                    float* O) {
    int tx = threadIdx.x;
    int bx = blockIdx.x; int by = blockIdx.y;  // batch and head index

    // Offset into Q,K,V,O,l,m - different for each batch and head
    int qkv_offset = (bx * gridDim.y * N * d) + (by * N * d);  // gridDim.y = nh

    extern __shared__ float sram[];
    int qotile_size = Br * d;  // size of Qi, Oi
    int kvtile_size = Bc * d;  // size of Kj, Vj
    float* Qi = sram;
    float* Oi = &sram[qotile_size];
    float* Kj = &sram[qotile_size * 2];
    float* Vj = &sram[qotile_size * 2 + kvtile_size];
    float* S  = &sram[qotile_size * 2 + kvtile_size * 2];

    for (int i = 0; i < Tr; i++) {
        // Load Qi, Oi to SRAM
        for (int x = 0; x < d; x++) {
            Qi[(tx * d) + x] = Q[qkv_offset + (qotile_size * i) + (tx * d) + x];
            Oi[(tx * d) + x] = 0.0f;  // initialize Oi to zero
        }

        float row_m_prev = -INFINITY;
        float row_l_prev = 0.0f;
        float row_m_new, row_l_new;

        for (int j = 0; j < Tc; j++) {
            // Load Kj, Vj to SRAM
            for (int x = 0; x < d; x++) {
                Kj[(tx * d) + x] = K[qkv_offset + (kvtile_size * j) + (tx * d) + x];
                Vj[(tx * d) + x] = V[qkv_offset + (kvtile_size * j) + (tx * d) + x];
            }
            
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

            // Compute m
            row_m_new = fmaxf(row_m, row_m_prev);

            // P = exp(S - row_m_new), row_l = rowsum(P)
            float row_l = 0;
            for (int y = 0; y < Bc; y++) {
                S[(Bc * tx) + y] = expf(S[(Bc * tx) + y] - row_m_new);
                row_l += S[(Bc * tx) + y];
            }

            // Compute l
            row_l_new = (__expf(row_m_prev - row_m_new) * row_l_prev) + row_l;
            
            // Update Oi
            for (int x = 0; x < d; x++) {
                float o_prev = Oi[(tx * d) + x];
                float pv = 0;  // Pij * Vj
                for (int y = 0; y < Bc; y++) {
                    pv += S[(Bc * tx) + y] * Vj[(y * d) + x];
                }
                Oi[(tx * d) + x] = (__expf(row_m_prev - row_m_new) * o_prev) + pv;
            }

            // Update row_m_prev and row_l_prev for next key/value block
            row_m_prev = row_m_new;
            row_l_prev = row_l_new;
        }
        for (int x = 0; x < d; x++) {
            // Write Oi to HBM
            O[qkv_offset + (qotile_size * i) + (tx * d) + x] = Oi[(tx * d) + x] / row_l_new;
        }
    }
}

torch::Tensor forward_v2(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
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

    // key/value tile + O + query tile in SRAM
    const int sram_size = (2 * Bc * d * sizeof(float)) + (Bc * Br * sizeof(float)) + (2 * Br * d * sizeof(float));
    int max_sram_size;
    cudaDeviceGetAttribute(&max_sram_size, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
    printf("Max shared memory: %d, requested shared memory: %d\n", max_sram_size, sram_size);

    dim3 grid_dim(B, nh);  // batch_size x num_heads
    dim3 block_dim(Br);  // Br threads per block

    forward_kernel<<<grid_dim, block_dim, sram_size>>>(
        Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(),
        N, d, Tc, Tr, Bc, Br, softmax_scale,
        O.data_ptr<float>());
    return O;
}