// Frozen model baseline extracted from ada/backends/evt.cu. Never submitted for search.
// CUTLASS example 47 broadcast adapter. Both scales stay on device.
#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle_streamk.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>

namespace tb = cutlass::epilogue::threadblock;
using namespace cute;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Code = std::conditional_t<TYPE_ID == 1, int8_t, cutlass::int4b_t>;
constexpr int bits = cutlass::sizeof_bits<Code>::value;
constexpr auto rn = cutlass::FloatRoundStyle::round_to_nearest;
using CTA = cutlass::gemm::GemmShape<BM,BN,BK>;
using Warp = cutlass::gemm::GemmShape<BM/2,BN/2,BK>;
using Map = tb::OutputTileThreadLayout<CTA, Warp, float, 4>;
using Mul = tb::VisitorCompute<cutlass::multiplies, float, float, rn>;
using Output = tb::VisitorAuxStore<Map, cutlass::bfloat16_t, rn, Stride<int64_t,_1,_0>>;
using Scalar = tb::VisitorScalarBroadcast<float>;
using AScale = std::conditional_t<SCALAR, Scalar, tb::VisitorColBroadcast<Map,float,Stride<_1,_0,_0>>>;
using WScale = std::conditional_t<SCALAR, Scalar, tb::VisitorRowBroadcast<Map,float,Stride<_0,_1,_0>>>;
using First = tb::Sm80EVT<Mul, tb::VisitorAccFetch, AScale>;
using Final = tb::Sm80EVT<Output, tb::Sm80EVT<Mul, First, WScale>>;
using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
    Code, Row, cutlass::ComplexTransform::kNone, 128/bits,
    Code, Col, cutlass::ComplexTransform::kNone, 128/bits,
    float, Row, 4, int32_t, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    CTA, Warp, cutlass::gemm::GemmShape<16,8,256/bits>, Final,
    cutlass::gemm::threadblock::ThreadblockSwizzleStreamK, STAGES,
    cutlass::arch::OpMultiplyAddSaturate, 1>::GemmKernel;
using Op = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

template<class V> typename V::Arguments scale_args(const float* ptr) {
  if constexpr (std::is_same_v<V, Scalar>) {
    typename V::Arguments x{};
    x.scalar_ptrs[0] = ptr;
    return x;
  } else return {ptr, 0.0f, {}};
}

extern "C" int ada_evt(int m, int n, int k, int lda, int ldb, int ldd, int split,
                       const void* a, const void* w, void* d, void* scratch, size_t cap,
                       size_t* used, cudaStream_t stream, int run, int sms,
                       const float* sa, const float* sw) {
  if (split != 1) return -1;
  Final::Arguments visitors{
    {{{}, scale_args<AScale>(sa), {}}, scale_args<WScale>(sw), {}},
    {static_cast<cutlass::bfloat16_t*>(d), {int64_t(ldd), _1{}, _0{}}}};
  Op::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, {m,n,k}, 1, visitors,
                     a, w, nullptr, nullptr, int64_t(m)*lda, int64_t(n)*ldb, 0, 0,
                     int64_t(lda), int64_t(ldb), 0, 0, sms);
  auto rc = Op::can_implement(args);
  if (rc != cutlass::Status::kSuccess) return int(rc);
  *used = Op::get_workspace_size(args);
  if (*used > cap) return -2;
  if (!run) return 0;
  Op op;
  rc = op.initialize(args, scratch, stream);
  return rc == cutlass::Status::kSuccess ? int(op(stream)) : int(rc);
}
