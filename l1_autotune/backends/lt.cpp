// Host-only cuBLASLt bridge. CustomFind is enabled only for Extended searches.
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdint>
#include <memory>
#include <vector>
#include <cstring>

namespace {
struct Plan {
    cublasLtHandle_t lt{};
    cublasLtMatmulDesc_t desc{};
    cublasLtMatrixLayout_t w{}, x{}, d{};
    cublasLtMatmulPreference_t pref{};
    bool integer{}, nv4{}, narrow{};
    cudaDataType_t input{}, output{}, scale{};
    cublasComputeType_t compute{};
    std::vector<cublasLtMatmulHeuristicResult_t> rows;
    cublasLtMatmulAlgo_t algo{};
    ~Plan() {
        if(pref) cublasLtMatmulPreferenceDestroy(pref);
        if(d) cublasLtMatrixLayoutDestroy(d);
        if(x) cublasLtMatrixLayoutDestroy(x);
        if(w) cublasLtMatrixLayoutDestroy(w);
        if(desc) cublasLtMatmulDescDestroy(desc);
        if(lt) cublasLtDestroy(lt);
    }
    cublasStatus_t scales(const void* sa, const void* sw) {
        if(!nv4) return CUBLAS_STATUS_SUCCESS;
        auto s = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sw, sizeof(sw));
        return s == CUBLAS_STATUS_SUCCESS ?
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sa, sizeof(sa)) : s;
    }
};
#define OK(call) do { auto rc = (call); if (rc != CUBLAS_STATUS_SUCCESS) return int(rc); } while (false)
}
extern "C" size_t lt_version(){return cublasLtGetVersion();}
extern "C" size_t lt_size(){return sizeof(cublasLtMatmulAlgo_t);}
extern "C" int lt_fast_accum(Plan* p, int* value) {
#if CUDART_VERSION >= 12000
    int8_t mode = 0;
    size_t written = 0;
    OK(cublasLtMatmulDescGetAttribute(p->desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM,
                                     &mode, sizeof(mode), &written));
    *value = int(mode);
#else
    *value = 0;
#endif
    return 0;
}
extern "C" void lt_close(Plan* p){delete p;}
extern "C" int lt_open(int precision, int m, int n, int k, size_t cap,
                       uint32_t x_align, uint32_t w_align, Plan** out) {
    auto p = std::make_unique<Plan>();
    p->integer = precision == 1 || precision == 2;
    p->nv4 = precision == 4;
    p->narrow = precision == 0;
    cudaDataType_t in = CUDA_R_16BF;
    if(precision == 1) in = CUDA_R_8I;
    if(precision == 2) in = CUDA_R_4I;
#if CUDART_VERSION >= 11080
    if(precision == 3) in = CUDA_R_8F_E4M3;
#else
    if(precision == 3) return CUBLAS_STATUS_NOT_SUPPORTED;
#endif
#if CUDART_VERSION >= 12080
    if(p->nv4) in = CUDA_R_4F_E2M1;
#else
    if(p->nv4) return CUBLAS_STATUS_NOT_SUPPORTED;
#endif
    auto dtype = p->integer ? CUDA_R_32I : (precision == 0 ? CUDA_R_16BF : CUDA_R_32F);
    p->input = in;
    p->output = dtype;
    p->compute = p->integer ? CUBLAS_COMPUTE_32I : CUBLAS_COMPUTE_32F;
    p->scale = p->integer ? CUDA_R_32I : CUDA_R_32F;
    OK(cublasLtCreate(&p->lt));
    OK(cublasLtMatmulDescCreate(&p->desc, p->compute, p->scale));
    cublasOperation_t t = CUBLAS_OP_T;
    OK(cublasLtMatmulDescSetAttribute(p->desc,CUBLASLT_MATMUL_DESC_TRANSA,&t,sizeof(t)));
    // D^T = W X^T. All layouts below are column-major aliases of row-major storage.
    OK(cublasLtMatrixLayoutCreate(&p->w,in,k,n,k));
    OK(cublasLtMatrixLayoutCreate(&p->x,in,k,m,k));
    OK(cublasLtMatrixLayoutCreate(&p->d,dtype,n,m,n));
#if CUDART_VERSION >= 12080
    if (p->nv4) {
        auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        OK(cublasLtMatmulDescSetAttribute(p->desc,CUBLASLT_MATMUL_DESC_A_SCALE_MODE,&mode,sizeof(mode)));
        OK(cublasLtMatmulDescSetAttribute(p->desc,CUBLASLT_MATMUL_DESC_B_SCALE_MODE,&mode,sizeof(mode)));
    }
#endif
#if CUDART_VERSION >= 12000
    if(precision == 3) {
#ifdef L1_AUTOTUNE_FP8_FAST
        int8_t fast = 1;
#else
        int8_t fast = 0;
#endif
        OK(cublasLtMatmulDescSetAttribute(p->desc,CUBLASLT_MATMUL_DESC_FAST_ACCUM,&fast,sizeof(fast)));
    }
#elif defined(L1_AUTOTUNE_FP8_FAST)
    return CUBLAS_STATUS_NOT_SUPPORTED;
#endif
    OK(cublasLtMatmulPreferenceCreate(&p->pref));
    OK(cublasLtMatmulPreferenceSetAttribute(p->pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&cap,sizeof(cap)));
    // W is operand A. C/D use a fresh CUDA allocation (the default 256-byte guarantee).
    OK(cublasLtMatmulPreferenceSetAttribute(p->pref,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,&w_align,sizeof(w_align)));
    OK(cublasLtMatmulPreferenceSetAttribute(p->pref,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,&x_align,sizeof(x_align)));
    if (p->narrow) {
        // An in-place or BF16 workspace reduction would round the partial sums.
        const uint32_t mask = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        OK(cublasLtMatmulPreferenceSetAttribute(p->pref,CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,&mask,sizeof(mask)));
    }
    *out = p.release();
    return 0;
}
extern "C" int lt_set_scales(Plan* p, const void* sa, const void* sw) {
    return int(p->scales(sa,sw));
}
extern "C" int lt_recommend(Plan* p, int count, const void* sa, const void* sw, int* n) {
    OK(p->scales(sa,sw));
    p->rows.resize(count);
    OK(cublasLtMatmulAlgoGetHeuristic(p->lt,p->desc,p->w,p->x,p->d,p->d,p->pref,count,p->rows.data(),n));
    return 0;
}
// Follow NVIDIA LtMatmulCustomFind using the SAME descriptors as Heuristic.
// Keep a single algorithm ID's combinations in memory. lt_check validates each.
extern "C" int lt_ids(Plan* p, int capacity, int* ids, int* count) {
    return int(cublasLtMatmulAlgoGetIds(p->lt,p->compute,p->scale,p->input,p->input,
                                        p->output,p->output,capacity,ids,count));
}
using Algo = cublasLtMatmulAlgo_t;
static int capability(const Algo& a, cublasLtMatmulAlgoCapAttributes_t key) {
    int value = 0;
    size_t bytes = 0;
    return cublasLtMatmulAlgoCapGetAttribute(&a,key,&value,sizeof(value),&bytes)
        == CUBLAS_STATUS_SUCCESS ? value : 0;
}
static std::vector<int> choices(const Algo& a, cublasLtMatmulAlgoCapAttributes_t key) {
    size_t bytes = 0;
    // -1 leaves a non-selectable field at its AlgoInit default.
    if (cublasLtMatmulAlgoCapGetAttribute(&a,key,nullptr,0,&bytes) != CUBLAS_STATUS_SUCCESS
            || !bytes) return {-1};
    std::vector<int> ids(bytes / sizeof(int));
    if (cublasLtMatmulAlgoCapGetAttribute(&a,key,ids.data(),bytes,&bytes) != CUBLAS_STATUS_SUCCESS)
        return {-1};
    return ids;
}
static bool set_option(Algo& a, cublasLtMatmulAlgoConfigAttributes_t key, int value) {
    return value == -1 || cublasLtMatmulAlgoConfigSetAttribute(&a,key,&value,sizeof(value))
        == CUBLAS_STATUS_SUCCESS;
}
extern "C" int lt_expand(Plan* p, int id, int* count) {
    Algo base{};
    p->rows.clear();
    OK(cublasLtMatmulAlgoInit(p->lt,p->compute,p->scale,p->input,p->input,p->output,p->output,id,&base));
    auto tiles = choices(base,CUBLASLT_ALGO_CAP_TILE_IDS);
    auto stages = choices(base,CUBLASLT_ALGO_CAP_STAGES_IDS);
    int swizzle = capability(base,CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT);
    int custom = capability(base,CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX);
    int mask = capability(base,CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK);
    bool split = capability(base,CUBLASLT_ALGO_CAP_SPLITK_SUPPORT);
    auto add = [&](const Algo& algo) {
        cublasLtMatmulHeuristicResult_t row{};
        row.algo = algo;
        row.state = CUBLAS_STATUS_SUCCESS;
        p->rows.push_back(row);
    };
    add(base);
    for (int tile : tiles) for (int stage : stages)
    for (int opt=0; opt<=custom; ++opt) for (int sw=0; sw<=swizzle; ++sw) {
        Algo a = base;
        if (!set_option(a,CUBLASLT_ALGO_CONFIG_TILE_ID,tile) ||
            !set_option(a,CUBLASLT_ALGO_CONFIG_STAGES_ID,stage) ||
            (custom && !set_option(a,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,opt)) ||
            (swizzle && !set_option(a,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,sw))) continue;
        add(a);
        if (!split) continue;
        for (int k : {2,3,4,5,6,8,12,16,24,32})
        for (auto scheme : {CUBLASLT_REDUCTION_SCHEME_INPLACE, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE,
                            CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE}) {
            if (!(mask & int(scheme)) || (p->narrow && scheme != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE))
                continue;
            Algo candidate = a;
            if (set_option(candidate,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,k) &&
                set_option(candidate,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,int(scheme))) add(candidate);
        }
    }
    *count = int(p->rows.size());
    return 0;
}
extern "C" int lt_custom(Plan* p, int* value) {
    size_t written = 0;
    return cublasLtMatmulAlgoConfigGetAttribute(&p->algo,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
                                                value,sizeof(*value),&written);
}
extern "C" int lt_check(Plan* p, int index, void* token, size_t* bytes, int* details) {
    if(index >= 0) {
        auto& result = p->rows.at(index);
        OK(result.state);
        p->algo = result.algo;
        std::memcpy(token,&p->algo,sizeof(p->algo));
    } else std::memcpy(&p->algo,token,sizeof(p->algo));
    cublasLtMatmulHeuristicResult_t verified{};
    OK(cublasLtMatmulAlgoCheck(p->lt,p->desc,p->w,p->x,p->d,p->d,&p->algo,&verified));
    OK(verified.state);
    *bytes = verified.workspaceSize;
    int i = 0;
    for (auto key : {CUBLASLT_ALGO_CONFIG_ID,CUBLASLT_ALGO_CONFIG_TILE_ID,CUBLASLT_ALGO_CONFIG_STAGES_ID,
                     CUBLASLT_ALGO_CONFIG_SPLITK_NUM,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME}) {
        size_t written = 0;
        auto rc = cublasLtMatmulAlgoConfigGetAttribute(&p->algo,key,&details[i],sizeof(int),&written);
        if (rc != CUBLAS_STATUS_SUCCESS) {
            if (p->narrow && (i == 3 || (i == 4 && details[3] > 1))) return int(rc);
            details[i] = -1;  // Optional reporting attribute, not a legality test.
        }
        ++i;
    }
    if (p->narrow && details[3] > 1 && details[4] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return -2;
    return 0;
}
extern "C" int lt_swizzle(Plan* p, int* value) {
    size_t written = 0;
    return cublasLtMatmulAlgoConfigGetAttribute(&p->algo,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
                                                value,sizeof(*value),&written);
}
extern "C" int lt_run(Plan* p, const void* x, const void* w, const void* sa, const void* sw, void* out,
                      void* scratch, size_t bytes, cudaStream_t stream) {
    OK(p->scales(sa,sw));
    const float one=1, zero=0;
    const int i=1,j=0;
    const void *a = p->integer ? (const void*)&i : (const void*)&one;
    const void *b = p->integer ? (const void*)&j : (const void*)&zero;
    return cublasLtMatmul(p->lt,p->desc,a,w,p->w,x,p->x,b,out,p->d,out,p->d,&p->algo,scratch,bytes,stream);
}
