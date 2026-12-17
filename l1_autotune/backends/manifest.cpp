// Everything launched here belongs to the registered Profiler library.
#include <cuda_runtime_api.h>
#include <cutlass/library/manifest.h>
#include <cutlass/library/handle.h>
#include <cutlass/library/singleton.h>
#include <sstream>
#include <string>
#include <vector>
namespace cl = cutlass::library;
using Status = cutlass::Status;

static const cl::Manifest* registry() {
    static cl::Manifest manifest;
    static auto rc = manifest.initialize();
    return rc == Status::kSuccess ? &manifest : nullptr;
}

// Require the same partial type and reduction that execute() will bind.
static const char* parallel_type(const cl::Operation* op) {
    if (op->description().kind != cl::OperationKind::kGemm) return "-";
    auto& d = static_cast<const cl::GemmDescription&>(op->description());
    using T = cl::NumericTypeID;
    const auto acc = d.tile_description.math_instruction.element_accumulator;
    if (d.A.element != d.B.element) return "-";
    const char* type = nullptr;
    if (d.A.element == T::kBF16 && d.D.element == T::kBF16 && acc == T::kF32) type = "BF16";
    if (d.D.element == T::kS32 && acc == T::kS32) {
        if (d.A.element == T::kS8) type = "INT8";
        if (d.A.element == T::kS4) type = "INT4";
    }
    if (!type) return "-";
    const cl::ReductionFunctionalKey key(cl::Provider::kCUTLASS,acc,acc,d.D.element,d.element_epilogue);
    auto& table = cl::Singleton::get().operation_table.reduction_operations;
    return table.count(key) && cl::find_gemm_operation_for_parallel_reduction(op) ? type : "-";
}

// Read-only inventory. Only a timed Profiler row can nominate an operation.
static std::string operation_route(const cl::Operation* op) {
    auto& base = op->description();
    using T = cl::NumericTypeID;
#ifdef HAS_BLOCK
    if (base.kind == cl::OperationKind::kBlockScaledGemm) {
        std::string name(base.name);
        if (name.find("ue4m3xf4") != std::string::npos && name.find("vs16") != std::string::npos)
            return "NVFP4:*";
        return "-";
    }
#endif
    if (base.kind != cl::OperationKind::kGemm) return "-";
    auto& d = static_cast<const cl::GemmDescription&>(base);
    if (d.gemm_kind != cl::GemmKind::kUniversal || d.A.element != d.B.element ||
        d.A.layout != cl::LayoutTypeID::kRowMajor || d.B.layout != cl::LayoutTypeID::kColumnMajor)
        return "-";
    const auto acc = d.tile_description.math_instruction.element_accumulator;
    const char* p = nullptr;
    if (d.A.element == T::kBF16 && d.D.element == T::kBF16 && acc == T::kF32) p = "BF16";
    else if (d.A.element == T::kS8 && d.D.element == T::kS32 && acc == T::kS32) p = "INT8";
    else if (d.A.element == T::kS4 && d.D.element == T::kS32 && acc == T::kS32) p = "INT4";
#ifdef HAS_FE4M3
    else if (d.A.element == T::kFE4M3 && d.D.element == T::kF32 && acc == T::kF32) p = "FP8";
#endif
    else if (d.A.element == T::kBF16 && d.D.element == T::kF32 && acc == T::kF32) return "-";
    else return "*:*";
    if (d.D.layout == cl::LayoutTypeID::kRowMajor) return std::string(p) + ":row";
    if (d.D.layout == cl::LayoutTypeID::kColumnMajor) return std::string(p) + ":column";
    return std::string(p) + ":*";
}

extern "C" const char* manifest_inventory() {
    auto* manifest = registry();
    if (!manifest) return nullptr;
    static std::string inventory;
    std::ostringstream rows;
    for (auto& op : manifest->operations()) {
        auto& d = op->description();
        if (d.provider != cl::Provider::kCUTLASS) continue;
        if (d.kind != cl::OperationKind::kGemm
#ifdef HAS_BLOCK
            && d.kind != cl::OperationKind::kBlockScaledGemm
#endif
        ) continue;
        auto& td = d.tile_description;
        auto& t = td.threadblock_shape;
        auto& w = td.warp_count;
        auto& inst = td.math_instruction.instruction_shape;
        int cm = 1, cn = 1, ck = 1;
#if defined(HAS_TD_CLUSTER) || defined(HAS_CLUSTER)
        // Preserve 0 for dynamic clusters so Python never assumes a 1x1x1 CTA grid.
        cm = td.cluster_shape.m();
        cn = td.cluster_shape.n();
        ck = td.cluster_shape.k();
#else
        if (std::string(d.name).rfind("cutlass3x_", 0) == 0) cm = cn = ck = 0;
#endif
        rows << d.name << '\t' << t.m() << '\t' << t.n() << '\t' << parallel_type(op.get())
             << '\t' << operation_route(op.get()) << '\t' << t.k() << '\t' << td.threadblock_stages
             << '\t' << w.m() << ',' << w.n() << ',' << w.k()
             << '\t' << inst.m() << ',' << inst.n() << ',' << inst.k()
             << '\t' << cm << ',' << cn << ',' << ck << '\n';
    }
    inventory = rows.str();
    return inventory.c_str();
}

static const cl::Operation* lookup(const char* name) {
    if (auto* manifest = registry())
        for (auto& op : manifest->operations())
            if (std::string(name) == op->description().name) return op.get();
    return nullptr;
}

#define CHECK(call) do { auto rc_ = (call); if (rc_ != Status::kSuccess) return int(rc_); } while (false)
template <class Args>
int execute(const cl::Operation* op, Args& a, const int* v, const void* x, const void* w,
            void* out, void* workspace, size_t* bytes, cudaStream_t stream, int query) {
    const int m=v[0], n=v[1], k=v[2], split=v[4];
    const bool transpose=v[3], parallel=v[5];
    if (parallel && v[6]) return -8;  // Stream-K owns its reduction.
    auto* gemm = parallel ? cl::find_gemm_operation_for_parallel_reduction(op) : op;
    if (!gemm) return -2;
    cl::GemmUniversalConfiguration c{};
    c.problem_size = a.problem_size = {transpose ? n : m, transpose ? m : n, k};
    c.lda = c.ldb = a.lda = a.ldb = k;
    c.ldc = c.ldd = a.ldc = a.ldd = v[16];
    // Profiler configures the split count separately from the true batch
    // count. A partition is never an extra matrix in our buffers.
    c.batch_count = split;
    a.batch_count = 1;
#ifdef HAS_STREAM_K
    a.split_k_slices = split;
#endif
    c.mode = parallel ? cl::GemmUniversalMode::kGemmSplitKParallel : cl::GemmUniversalMode::kGemm;
#ifdef HAS_CLUSTER
    a.cluster_shape = c.cluster_shape = {v[10],v[11],v[12]};
    a.cluster_shape_fallback = c.cluster_shape_fallback = {v[13],v[14],v[15]};
#endif
    a.A = transpose ? w : x;
    a.B = transpose ? x : w;
    a.C = out;
    a.D = parallel && !query ? workspace : out;
    a.batch_stride_A = int64_t(c.problem_size.m()) * k;
    a.batch_stride_B = int64_t(c.problem_size.n()) * k;
    a.batch_stride_C = a.batch_stride_D = int64_t(m) * n;
    a.sm_count = v[7];
    a.swizzle_size = v[8];
    a.raster_order = v[9] == 1 ? cl::RasterOrder::kAlongM :
                     v[9] == 2 ? cl::RasterOrder::kAlongN : cl::RasterOrder::kHeuristic;
    a.pointer_mode = cl::ScalarPointerMode::kHost;
    const int32_t i=1,j=0;
    const float f=1,g=0;
    bool fp = true;
    if (op->description().kind == cl::OperationKind::kGemm) {
        auto& d = static_cast<const cl::GemmDescription&>(op->description());
        fp = d.element_epilogue == cl::NumericTypeID::kF32;
        if (!fp && d.element_epilogue != cl::NumericTypeID::kS32) return -3;
    }
    a.alpha = fp ? static_cast<const void*>(&f) : &i;
    a.beta = fp ? static_cast<const void*>(&g) : &j;
    CHECK(gemm->can_implement(&c, &a));
    const size_t required = gemm->get_device_workspace_size(&c,&a);
    // Inspect the library's aligned partial-matrix count before requesting
    // parallel profiling. No launch or reduction is performed in this mode.
    if (query == 2 && parallel) { *bytes = required; return 0; }
    if (parallel && required != size_t(m)*n*split*sizeof(float)) return -4;
    if (query) { *bytes = required; return 0; }
    if (required != *bytes) return -5;
    std::vector<uint8_t> host(gemm->get_host_workspace_size(&c));
    CHECK(gemm->initialize(&c,host.data(),workspace,stream));
#ifdef HAS_INIT_ARGS
    CHECK(gemm->initialize_with_arguments(&a));
#endif
    CHECK(gemm->run(&a,host.data(),workspace,stream));
    if (parallel) {
        auto& d = static_cast<const cl::GemmDescription&>(op->description());
        const auto acc = d.tile_description.math_instruction.element_accumulator;
        const cl::ReductionFunctionalKey key(cl::Provider::kCUTLASS,acc,acc,d.D.element,d.element_epilogue);
        auto& table = cl::Singleton::get().operation_table.reduction_operations;
        auto it = table.find(key);
        if (it == table.end()) return -6;
        cl::ReductionConfiguration r{};
        r.problem_size = {m,n};
        r.partitions = split;
        r.partition_stride = int64_t(m)*n;
        r.ldw = r.lds = r.ldd = n;
        cl::ReductionArguments args{};
        args.workspace = workspace;
        args.source = args.destination = out;
        args.alpha = a.alpha;
        args.beta = a.beta;
        args.pointer_mode = a.pointer_mode;
        host.resize(it->second->get_host_workspace_size(&r));
        CHECK(it->second->initialize(&r,host.data(),nullptr,stream));
        CHECK(it->second->run(&args,host.data(),nullptr,stream));
    }
    return 0;
}

extern "C" int manifest_run(const char* name, const int* v, const void* x, const void* w,
                           const void* sx, const void* sw, void* out, void* scratch,
                           size_t* bytes, cudaStream_t stream, int query) {
    auto* op = lookup(name);
    if (!op) return -1;
    if (sx) {
#ifdef HAS_BLOCK
        cl::BlockScaledGemmArguments args{};
        args.SFA = sx;
        args.SFB = sw;
        args.runtime_input_datatype_a = args.runtime_input_datatype_b = cl::RuntimeDatatype::kE2M1;
        return execute(op,args,v,x,w,out,scratch,bytes,stream,query);
#else
        return -7;
#endif
    }
    cl::GemmUniversalArguments args{};
    return execute(op,args,v,x,w,out,scratch,bytes,stream,query);
}
