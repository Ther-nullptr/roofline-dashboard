// Host binding only. The included operator and device entry are emitted by CUTLASS Python.
#include <cuda_runtime.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include EVT_GENERATED
using Kernel = EVT_TYPE;

extern "C" int evt_launch(int m, int n, int k, int split, int sms,
                          const void *a, const void *w, const float *sa, const float *sw,
                          cutlass::bfloat16_t *out, void *workspace, size_t *bytes,
                          cudaStream_t stream, int query) {
#ifdef EVT_COLLECTIVE
  // CUTLASS owns the CollectiveBuilder, traced callbacks and launch policy.
  // Bind the two broadcasts of scale_output, with no source C.
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  static_assert(std::is_same_v<Gemm::ElementD, cutlass::bfloat16_t>);
  if (split != 1) return -1;
  Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm, {m,n,k,1},
      {static_cast<const Gemm::ElementA*>(a), {int64_t(k), cute::_1{}, int64_t(m)*k},
       static_cast<const Gemm::ElementB*>(w), {int64_t(k), cute::_1{}, int64_t(n)*k}},
      {{}, nullptr, {int64_t(n), cute::_1{}, int64_t(m)*n},
       out, {int64_t(n), cute::_1{}, int64_t(m)*n}}};
  args.epilogue.thread = {{{}, {sa, 1.f, {}}, {}}, {sw, 1.f, {}}, {}};
  args.hw_info.sm_count = sms;
  if (query) {
    auto rc = Gemm::can_implement(args);
    if (rc != cutlass::Status::kSuccess) return int(rc);
    *bytes = Gemm::get_workspace_size(args);
    return 0;
  }
  if (*bytes != Gemm::get_workspace_size(args)) return -2;
  auto rc = Gemm::can_implement(args);
  if (rc != cutlass::Status::kSuccess) return int(rc);
  Gemm gemm;
  return int(gemm(args, workspace, stream));
#else
  using Coord = cutlass::gemm::GemmCoord;
  using Status = cutlass::Status;
  // ABI of the traced expression D = (accum * scale_a) * scale_w.
  Kernel::FusionCallbacks::Arguments visitor{
    {{{}, {sa, 0.f, {}}, {}}, {sw, 0.f, {}}, {}},
    {out, {int64_t(n), cute::_1{}, cute::_0{}}}};
  Kernel::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, Coord(m,n,k), split,
                         visitor, a, w, nullptr, nullptr, int64_t(m)*k, int64_t(n)*k, 0, 0,
                         int64_t(k), int64_t(k), int64_t(0), int64_t(0));
  auto rc = Kernel::Base::can_implement(args);
  if (rc != Status::kSuccess) return int(rc);
  constexpr auto smem = sizeof(Kernel::SharedStorage);
  // One library per emitted operation, one visible CUDA device per process.
  static int occupancy = [] {
    int blocks = 0;
    if (cudaFuncSetAttribute(EVT_ENTRY, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             sizeof(Kernel::SharedStorage)) != cudaSuccess) return 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks, EVT_ENTRY, EVT_THREADS, sizeof(Kernel::SharedStorage)) != cudaSuccess) return 0;
    return blocks;
  }();
  if (!occupancy) return -1;
  Kernel::Params params(args, sms, occupancy);
#if EVT_STREAM
  size_t required = params.get_workspace_size();
  dim3 grid = params.get_grid_dims();
#else
  size_t required = 0;
  params.semaphore = nullptr;
  dim3 grid = Kernel::ThreadblockSwizzle{}.get_grid_shape(params.grid_tiled_shape);
#endif
  if (query) { *bytes = required; return 0; }
  if (*bytes != required) return -2;
#if EVT_STREAM
  rc = params.init_workspace(workspace, stream);
  if (rc != Status::kSuccess) return int(rc);
#endif
  void *argv[] = { &params };
  auto result = cudaLaunchKernel((const void*)EVT_ENTRY, grid, dim3(EVT_THREADS), argv, smem, stream);
  return result == cudaSuccess ? 0 : -int(result);
#endif
}
