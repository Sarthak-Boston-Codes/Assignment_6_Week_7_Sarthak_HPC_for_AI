#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <math.h>

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { fprintf(stderr, "CUDA:%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1);} } while(0)

static inline int div_up(int a, int b){ return (a + b - 1)/b; }



__global__ void chunk_stats_and_partial_output(
    const float* __restrict__ Q, 
    const float* __restrict__ K, 
    const float* __restrict__ V, 
    float* mc_out,               
    float* sc_out,               
    float* oc_out,               
    int Sg, int Schunk, int D, int q_offset, int k_offset)
{
    int qidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (qidx >= Sg) return;
    const float inv_sqrt = 1.0f / sqrtf((float)D);
    const float* qptr = Q + qidx * D;
    float local_max = -1e30f;
    // compute max over scores for this chunk
    for (int k = 0; k < Schunk; ++k) {
        float s = 0.0f;
        const float* kptr = K + k * D;
        for (int d = 0; d < D; ++d) s += qptr[d] * kptr[d];
        s *= inv_sqrt;
        if (s > local_max) local_max = s;
    }
    mc_out[qidx] = local_max;
    // compute sum of exp and oc
    float sum_exp = 0.0f;
    // initialize oc slot
    float* oc_q = oc_out + qidx * D;
    for (int d = 0; d < D; ++d) oc_q[d] = 0.0f;
    for (int k = 0; k < Schunk; ++k) {
        float s = 0.0f;
        const float* kptr = K + k * D;
        for (int d = 0; d < D; ++d) s += qptr[d] * kptr[d];
        s *= inv_sqrt;
        float e = expf(s - local_max);
        sum_exp += e;
        const float* vptr = V + k * D;
        for (int d = 0; d < D; ++d) oc_q[d] += e * vptr[d];
    }
    sc_out[qidx] = sum_exp;
}

__global__ void scale_and_accumulate_output(
    float* out_running,   
    const float* oc_chunk, 
    float scale, int Sg, int D)
{
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= Sg) return;
    float* out_q = out_running + q * D;
    const float* oc_q = oc_chunk + q * D;
    for (int d = 0; d < D; ++d) out_q[d] = out_q[d] * scale + oc_q[d] * (1.0f);
}

int main(int argc, char** argv)
{
    int devcount = 0;
    CHECK(cudaGetDeviceCount(&devcount));
    if (devcount < 1) { fprintf(stderr,"No CUDA devices\n"); return 1; }

    int use_gpus = devcount;
    if (argc > 1) use_gpus = atoi(argv[1]);
    if (use_gpus < 1) use_gpus = 1;
    if (use_gpus > devcount) use_gpus = devcount;
    if (use_gpus > 8) use_gpus = 8;

    int S = 1024;
    int D = 64;
    if (argc > 2) S = atoi(argv[2]);
    if (argc > 3) D = atoi(argv[3]);

    int G = use_gpus;
    if (S % G != 0) { fprintf(stderr,"Warning: sequence length not divisible by GPUs; last chunk padded.\n"); }
    int Sg = div_up(S, G);
    int Schunk = Sg;

    size_t slice_bytes = (size_t)Sg * D * sizeof(float);
    size_t vec_bytes = (size_t)Sg * sizeof(float);

    float* h_Q = (float*)malloc((size_t)S * D * sizeof(float));
    float* h_K = (float*)malloc((size_t)S * D * sizeof(float));
    float* h_V = (float*)malloc((size_t)S * D * sizeof(float));
    float* h_O = (float*)malloc((size_t)S * D * sizeof(float));
    if (!h_Q || !h_K || !h_V || !h_O) { fprintf(stderr,"Host alloc fail\n"); return 1; }

    for (int i = 0; i < S * D; ++i) {
        h_Q[i] = sinf(i * 0.001f);
        h_K[i] = cosf(i * 0.002f);
        h_V[i] = tanhf(i * 0.003f);
    }

    float** d_Q = (float**)malloc(G * sizeof(float*));
    float** d_K = (float**)malloc(G * sizeof(float*));
    float** d_V = (float**)malloc(G * sizeof(float*));
    float** d_out = (float**)malloc(G * sizeof(float*));
    float** d_mc = (float**)malloc(G * sizeof(float*));
    float** d_sc = (float**)malloc(G * sizeof(float*));
    float** d_oc = (float**)malloc(G * sizeof(float*));

    int* gpu_for_chunk = (int*)malloc(G * sizeof(int));
    for (int g = 0; g < G; ++g) gpu_for_chunk[g] = g;

    for (int g = 0; g < G; ++g) {
        CHECK(cudaSetDevice(g));
        CHECK(cudaMalloc(&d_Q[g], slice_bytes));
        CHECK(cudaMalloc(&d_K[g], slice_bytes));
        CHECK(cudaMalloc(&d_V[g], slice_bytes));
        CHECK(cudaMalloc(&d_out[g], slice_bytes));
        CHECK(cudaMalloc(&d_mc[g], vec_bytes));
        CHECK(cudaMalloc(&d_sc[g], vec_bytes));
        CHECK(cudaMalloc(&d_oc[g], slice_bytes));
    }

    for (int g = 0; g < G; ++g) {
        int q_off = g * Sg;
        int copy_count = 0;
        for (int i = 0; i < Sg; ++i) {
            int src = q_off + i;
            for (int d = 0; d < D; ++d) {
                float valQ = 0.0f;
                float valK = 0.0f;
                float valV = 0.0f;
                if (src < S) {
                    valQ = h_Q[(src) * D + d];
                    valK = h_K[(src) * D + d];
                    valV = h_V[(src) * D + d];
                }
                h_Q[i * D + d] = valQ;
                h_K[i * D + d] = valK;
                h_V[i * D + d] = valV;
            }
            copy_count++;
        }
        CHECK(cudaSetDevice(g));
        CHECK(cudaMemcpy(d_Q[g], h_Q + g * Sg * D, slice_bytes, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_K[g], h_K + g * Sg * D, slice_bytes, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_V[g], h_V + g * Sg * D, slice_bytes, cudaMemcpyHostToDevice));
        CHECK(cudaMemset(d_out[g], 0, slice_bytes));
    }

    int block = 128;
    int grid = div_up(Sg, block);

    for (int g = 0; g < G; ++g) {
        CHECK(cudaSetDevice(g));
        CHECK(cudaMemset(d_mc[g], 0, vec_bytes));
        CHECK(cudaMemset(d_sc[g], 0, vec_bytes));
        CHECK(cudaMemset(d_oc[g], 0, slice_bytes));
    }

    float* host_mc = (float*)malloc(vec_bytes);
    float* host_sc = (float*)malloc(vec_bytes);
    float* host_oc = (float*)malloc(slice_bytes);
    float* host_out_running = (float*)malloc(slice_bytes);
    float* host_tmpK = (float*)malloc(slice_bytes);
    float* host_tmpV = (float*)malloc(slice_bytes);

    for (int step = 0; step < G; ++step) {
        for (int g = 0; g < G; ++g) {
            CHECK(cudaSetDevice(g));
            int chunk_owner = (g + step) % G;
            // compute stats and oc for this GPU
            if (chunk_owner != g) {
                int src = chunk_owner;
                int dst = g;
                int canAccess = 0;
                CHECK(cudaDeviceCanAccessPeer(&canAccess, dst, src));
                if (canAccess) {
                    CHECK(cudaMemcpyPeer(d_K[dst], dst, d_K[src], src, slice_bytes));
                    CHECK(cudaMemcpyPeer(d_V[dst], dst, d_V[src], src, slice_bytes));
                } else {
                    CHECK(cudaSetDevice(src));
                    CHECK(cudaMemcpy(host_tmpK, d_K[src], slice_bytes, cudaMemcpyDeviceToHost));
                    CHECK(cudaMemcpy(host_tmpV, d_V[src], slice_bytes, cudaMemcpyDeviceToHost));
                    CHECK(cudaSetDevice(dst));
                    CHECK(cudaMemcpy(d_K[dst], host_tmpK, slice_bytes, cudaMemcpyHostToDevice));
                    CHECK(cudaMemcpy(d_V[dst], host_tmpV, slice_bytes, cudaMemcpyHostToDevice));
                }
            }
            // compute chunk stats and partial output
            chunk_stats_and_partial_output<<<grid, block>>>(
                d_Q[g], d_K[g], d_V[g],
                d_mc[g], d_sc[g], d_oc[g],
                Sg, Schunk, D, g * Sg, ((g + step) % G) * Sg
            );
            CHECK(cudaGetLastError());
        }

        // sync all devices
        for (int g = 0; g < G; ++g) { CHECK(cudaSetDevice(g)); CHECK(cudaDeviceSynchronize()); }

        // For GPU, merge chunk stats 
        for (int g = 0; g < G; ++g) {
            CHECK(cudaSetDevice(g));
            CHECK(cudaMemcpy(host_mc, d_mc[g], vec_bytes, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(host_sc, d_sc[g], vec_bytes, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(host_oc, d_oc[g], slice_bytes, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(host_out_running, d_out[g], slice_bytes, cudaMemcpyDeviceToHost));
            // merge per query
            for (int q = 0; q < Sg; ++q) {
                float mc = host_mc[q];
                float sc = host_sc[q];
                float* oc = host_oc + q * D;
                float* out_r = host_out_running + q * D;
                static float init_m = -1e20f;
                static float init_s = 0.0f;
                // store running m,s in host arrays (reuse host_mc/host_sc for running values)
            }
            
        }

        // For each GPU g:
        for (int g = 0; g < G; ++g) {
            CHECK(cudaSetDevice(g));
            CHECK(cudaMemcpy(host_mc, d_mc[g], vec_bytes, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(host_sc, d_sc[g], vec_bytes, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(host_oc, d_oc[g], slice_bytes, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(host_out_running, d_out[g], slice_bytes, cudaMemcpyDeviceToHost));
            static float* running_m = NULL;
            static float* running_s = NULL;
            if (!running_m) {
                running_m = (float*)malloc(G * vec_bytes);
                running_s = (float*)malloc(G * vec_bytes);
                for (int gg = 0; gg < G; ++gg) {
                    for (int q = 0; q < Sg; ++q) { running_m[gg * Sg + q] = -1e20f; running_s[gg * Sg + q] = 0.0f; }
                }
            }
            for (int q = 0; q < Sg; ++q) {
                float prev_m = running_m[g * Sg + q];
                float prev_s = running_s[g * Sg + q];
                float mc = host_mc[q];
                float sc = host_sc[q];
                float* oc = host_oc + q * D;
                float* out_r = host_out_running + q * D;
                float new_m = prev_m > mc ? prev_m : mc;
                float alpha = expf(prev_m - new_m);
                float beta = expf(mc - new_m);
                float new_s = alpha * prev_s + beta * sc;
                for (int d = 0; d < D; ++d) {
                    out_r[d] = out_r[d] * alpha + oc[d] * beta;
                }
                running_m[g * Sg + q] = new_m;
                running_s[g * Sg + q] = new_s;
            }
            // copy back updated running out to device
            CHECK(cudaMemcpy(d_out[g], host_out_running, slice_bytes, cudaMemcpyHostToDevice));

            CHECK(cudaMemcpy(d_mc[g], running_m + g * Sg, vec_bytes, cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(d_sc[g], running_s + g * Sg, vec_bytes, cudaMemcpyHostToDevice));
        }
    }

    // After ring rotations, finalize by normalizing out by sum s
    for (int g = 0; g < G; ++g) {
        CHECK(cudaSetDevice(g));
        CHECK(cudaMemcpy(host_out_running, d_out[g], slice_bytes, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(host_sc, d_sc[g], vec_bytes, cudaMemcpyDeviceToHost)); // running s
        for (int q = 0; q < Sg; ++q) {
            float s = host_sc[q];
            float inv = (s == 0.0f) ? 0.0f : 1.0f / s;
            for (int d = 0; d < D; ++d) {
                host_out_running[q * D + d] *= inv;
            }
        }
        // copy final outputs back to host output
        int global_q_off = g * Sg;
        for (int q = 0; q < Sg; ++q) {
            int gq = global_q_off + q;
            if (gq < S) {
                for (int d = 0; d < D; ++d) {
                    h_O[gq * D + d] = host_out_running[q * D + d];
                }
            }
        }
    }

    // print  output
    printf("\nDistributed FlashAttention Forward Output Sample O[0..7]:\n");
    for (int i = 0; i < 8 && i < S * D; ++i) printf("%10.6f ", h_O[i]);
    printf("\n");

    // cleanup
    for (int g = 0; g < G; ++g) {
        CHECK(cudaSetDevice(g));
        cudaFree(d_Q[g]); cudaFree(d_K[g]); cudaFree(d_V[g]); cudaFree(d_out[g]);
        cudaFree(d_mc[g]); cudaFree(d_sc[g]); cudaFree(d_oc[g]);
    }
    free(h_Q); free(h_K); free(h_V); free(h_O);
    free(host_mc); free(host_sc); free(host_oc); free(host_out_running);
    free(host_tmpK); free(host_tmpV);
    return 0;
}
