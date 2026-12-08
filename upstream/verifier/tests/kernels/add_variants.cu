// Hand-written candidates for Out = X + Y, checked against cake-ir's f32_add (256 threads x 4).
// All entries share cake-ir's signature so Volta can bind the same arrays and params.
// Launch: block 256, grid ceil(numel / 1024). Expected verdicts are in tests/test_verdicts.py.
#include <stdint.h>

#define ARGS                                                                                    \
  const float *__restrict__ X, const float *__restrict__ Y, float *__restrict__ Out, int64_t N, \
      int64_t numel
#define BASE ((static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4)

// Correct: same computation as the reference.
extern "C" __global__ void add_ok(ARGS) {
  for (int lane = 0; lane < 4; ++lane) {
    const int64_t i = BASE + lane;
    if (i < numel) Out[i] = X[i] + Y[i];
  }
}

// Bug: off-by-one bound (<= instead of <); touches element numel when the last tile is partial.
extern "C" __global__ void add_off_by_one(ARGS) {
  for (int lane = 0; lane < 4; ++lane) {
    const int64_t i = BASE + lane;
    if (i <= numel) Out[i] = X[i] + Y[i];
  }
}

// Bug: wrong operator.
extern "C" __global__ void add_wrong_op(ARGS) {
  for (int lane = 0; lane < 4; ++lane) {
    const int64_t i = BASE + lane;
    if (i < numel) Out[i] = X[i] - Y[i];
  }
}

// Bug: wrong index into Y (reversed).
extern "C" __global__ void add_wrong_index(ARGS) {
  for (int lane = 0; lane < 4; ++lane) {
    const int64_t i = BASE + lane;
    if (i < numel) Out[i] = X[i] + Y[numel - 1 - i];
  }
}

// Bug: no tail guard; overruns the arrays unless numel is a multiple of 1024.
extern "C" __global__ void add_no_tail_guard(ARGS) {
  for (int lane = 0; lane < 4; ++lane) {
    const int64_t i = BASE + lane;
    Out[i] = X[i] + Y[i];
  }
}

// Correct: each thread stages its neighbour's X through shared memory, with a barrier.
extern "C" __global__ void add_smem_sync(ARGS) {
  __shared__ float tile[1024];
  const int partner = threadIdx.x ^ 1;
  const int64_t partner_base = (static_cast<int64_t>(blockIdx.x) * blockDim.x + partner) * 4;
  for (int lane = 0; lane < 4; ++lane) {
    const int64_t j = partner_base + lane;
    if (j < numel) tile[partner * 4 + lane] = X[j];
  }
  __syncthreads();
  for (int lane = 0; lane < 4; ++lane) {
    const int64_t i = BASE + lane;
    if (i < numel) Out[i] = tile[threadIdx.x * 4 + lane] + Y[i];
  }
}

// Bug: the same staging without the barrier (data race on shared memory).
extern "C" __global__ void add_smem_race(ARGS) {
  __shared__ float tile[1024];
  const int partner = threadIdx.x ^ 1;
  const int64_t partner_base = (static_cast<int64_t>(blockIdx.x) * blockDim.x + partner) * 4;
  for (int lane = 0; lane < 4; ++lane) {
    const int64_t j = partner_base + lane;
    if (j < numel) tile[partner * 4 + lane] = X[j];
  }
  for (int lane = 0; lane < 4; ++lane) {
    const int64_t i = BASE + lane;
    if (i < numel) Out[i] = tile[threadIdx.x * 4 + lane] + Y[i];
  }
}

// Bug outside CTA 0: every CTA after the first subtracts instead of adding.
extern "C" __global__ void add_wrong_after_cta0(ARGS) {
  for (int lane = 0; lane < 4; ++lane) {
    const int64_t i = BASE + lane;
    if (i < numel) Out[i] = blockIdx.x == 0 ? X[i] + Y[i] : X[i] - Y[i];
  }
}

// Bug only in the last CTA (which is CTA 0 only when the grid has one CTA).
extern "C" __global__ void add_wrong_last_cta(ARGS) {
  for (int lane = 0; lane < 4; ++lane) {
    const int64_t i = BASE + lane;
    if (i < numel) Out[i] = blockIdx.x == gridDim.x - 1 ? X[i] - Y[i] : X[i] + Y[i];
  }
}

// Bug: lanes 0-15 of each warp wait in __syncwarp() for lanes 16-31, which wait at __syncthreads()
// for lanes 0-15: neither barrier can complete.
extern "C" __global__ void add_split_barrier(ARGS) {
  if (threadIdx.x % 32 < 16) {
    __syncwarp();
  } else {
    __syncthreads();
  }
  for (int lane = 0; lane < 4; ++lane) {
    const int64_t i = BASE + lane;
    if (i < numel) Out[i] = X[i] + Y[i];
  }
}
