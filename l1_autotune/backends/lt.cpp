// Host-only cuBLASLt bridge. Only Agent-guided Extended may enable CustomFind.
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdint>
#include <memory>
#include <vector>
#include <cstring>
#include <algorithm>
#include <map>
#include <string>
#include <unordered_set>

namespace {
using Algo = cublasLtMatmulAlgo_t;
struct Verified {
    Algo algo;
    int rank, details[5];
    size_t bytes;
};
struct Axis {
    cublasLtMatmulAlgoConfigAttributes_t field;
    std::vector<std::pair<int,int>> values; // value and optional Split-K reduction
};
struct Space {
    Algo base{};
    std::vector<Algo> seeds;
    std::vector<Axis> axes;
    size_t cursor{}, neighbors{}, product{1};
    int cap_errors{};
};
struct Plan {
    std::map<int, Space> spaces;
    cublasLtHandle_t lt{};
    cublasLtMatmulDesc_t desc{};
    cublasLtMatrixLayout_t w{}, x{}, d{};
    cublasLtMatmulPreference_t pref{};
    bool integer{}, nv4{}, narrow{};
    cudaDataType_t input{}, output{}, scale{};
    cublasComputeType_t compute{};
    size_t cap;
    std::vector<Verified> rows;
    std::unordered_set<std::string> seen;
    std::map<int, size_t> errors;
    int count, duplicates, over_limit;
    void reset() {
        rows.clear();
        errors.clear();
        count = duplicates = over_limit = 0;
    }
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
    p->cap = cap;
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
static int validate(Plan* p, size_t* bytes, int* details) {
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
// Both routes share one token set. Keep only legal rows for the current batch.
static void consider(Plan* p, const Algo& algo, int status = 0) {
    Verified row{algo, p->count++};
    p->algo = algo;
    if (!status) status = validate(p, &row.bytes, row.details);
    if (status) ++p->errors[status];
    else if (row.bytes > p->cap) ++p->over_limit;
    else if (!p->seen.emplace(reinterpret_cast<const char*>(&algo), sizeof(algo)).second)
        ++p->duplicates;
    else p->rows.push_back(row);
}
extern "C" int lt_counts(Plan* p, int* counts, void (*error)(int,size_t)) {
    counts[0] = p->count;
    counts[1] = p->duplicates;
    counts[2] = p->over_limit;
    for (const auto& item : p->errors) error(item.first,item.second);
    return int(p->rows.size());
}
extern "C" int lt_rank(Plan* p, int index) { return p->rows[index].rank; }
extern "C" int lt_recommend(Plan* p, int count, const void* sa, const void* sw, int* n) {
    p->reset();
    OK(p->scales(sa,sw));
    std::vector<cublasLtMatmulHeuristicResult_t> raw(count);
    OK(cublasLtMatmulAlgoGetHeuristic(p->lt,p->desc,p->w,p->x,p->d,p->d,p->pref,count,raw.data(),n));
    for (int i=0; i<*n; ++i) consider(p,raw[i].algo,raw[i].state);
    for (const auto& row : p->rows) p->spaces[row.details[0]].seeds.push_back(row.algo);
    return 0;
}
// Follow NVIDIA LtMatmulCustomFind using the SAME descriptors as Heuristic.
extern "C" int lt_ids(Plan* p, int capacity, int* ids, int* count) {
    return int(cublasLtMatmulAlgoGetIds(p->lt,p->compute,p->scale,p->input,p->input,
                                        p->output,p->output,capacity,ids,count));
}
// A zero-length list means leave the field alone. A query error is reported separately.
static void axes(Space& s, bool narrow) {
    auto scalar = [&](cublasLtMatmulAlgoCapAttributes_t key) {
        int value = 0;
        size_t n = 0;
        if (cublasLtMatmulAlgoCapGetAttribute(&s.base,key,&value,sizeof(value),&n)) {
            ++s.cap_errors;
            return 0;
        }
        return value;
    };
    auto list = [&](cublasLtMatmulAlgoCapAttributes_t key, cublasLtMatmulAlgoConfigAttributes_t field) {
        size_t n = 0;
        if (cublasLtMatmulAlgoCapGetAttribute(&s.base,key,nullptr,0,&n)) { ++s.cap_errors; return; }
        if (!n) return;
        std::vector<int> ids(n/sizeof(int));
        if (cublasLtMatmulAlgoCapGetAttribute(&s.base,key,ids.data(),n,&n)) { ++s.cap_errors; return; }
        Axis a{field};
        for (int id : ids) a.values.emplace_back(id,0);
        s.axes.push_back(std::move(a));
    };
    list(CUBLASLT_ALGO_CAP_TILE_IDS,CUBLASLT_ALGO_CONFIG_TILE_ID);
    list(CUBLASLT_ALGO_CAP_STAGES_IDS,CUBLASLT_ALGO_CONFIG_STAGES_ID);
    int custom = scalar(CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX);
    if (custom > 0) {
        Axis a{CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION};
        for (int i=0; i<=custom; ++i) a.values.emplace_back(i,0);
        s.axes.push_back(std::move(a));
    }
    if (scalar(CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT))
        s.axes.push_back({CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,{{0,0},{1,0}}});
    if (scalar(CUBLASLT_ALGO_CAP_SPLITK_SUPPORT)) {
        int mask = scalar(CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK);
        Axis a{CUBLASLT_ALGO_CONFIG_SPLITK_NUM,{{1,0}}};
        for (int k : {2,3,4,5,6,8,12,16,24,32})
        for (auto scheme : {CUBLASLT_REDUCTION_SCHEME_INPLACE, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE,
                            CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE}) {
            if ((mask & int(scheme)) && (!narrow || scheme == CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE))
                a.values.emplace_back(k,int(scheme));
        }
        if (a.values.size()>1) s.axes.push_back(std::move(a));
    }
    for (const auto& axis : s.axes) {
        s.product *= axis.values.size();
        s.neighbors += axis.values.size();
    }
    if (s.axes.empty()) s.product = 0; // only the unmodified AlgoInit token
}
static int init_space(Plan* p, int id, Space& s) {
    OK(cublasLtMatmulAlgoInit(p->lt,p->compute,p->scale,p->input,p->input,p->output,p->output,id,&s.base));
    axes(s,p->narrow);
    return 0;
}
// The cursor includes unchanged seed variations, which do not count as checks.
extern "C" size_t lt_checkpoint(Plan* p, int id, void (*emit)(const void*,size_t)) {
    const auto& s = p->spaces.at(id);
    emit(s.seeds.data(), s.seeds.size()*sizeof(Algo));
    emit(&s.base, sizeof(Algo));
    for (const auto& axis : s.axes) {
        emit(&axis.field, sizeof(axis.field));
        emit(axis.values.data(), axis.values.size()*sizeof(axis.values[0]));
    }
    return s.cursor;
}
extern "C" int lt_restore(Plan* p, int id, size_t cursor, const void* seeds, size_t bytes) {
    auto& s = p->spaces[id];
    OK(init_space(p,id,s));
    if (bytes % sizeof(Algo)) return -1;
    s.seeds.resize(bytes/sizeof(Algo));
    if (bytes) std::memcpy(s.seeds.data(),seeds,bytes);
    if (cursor >= 1+s.seeds.size()*s.neighbors+s.product) return -1;
    s.cursor = cursor;
    return 0;
}
extern "C" void lt_remember(Plan* p, const char* tokens, size_t bytes) {
    for (size_t i=0; i+sizeof(Algo)<=bytes; i+=sizeof(Algo))
        p->seen.emplace(tokens+i, sizeof(Algo));
}
// An ID-specific recommendation supplies a full seed, never a veto on AlgoInit.
extern "C" int lt_prepare(Plan* p, int id, int* cap_errors, int* limited) {
    auto& s = p->spaces[id];
    p->reset();
    *limited = -1;
    OK(init_space(p,id,s));
    *cap_errors = s.cap_errors;
    if (!s.seeds.empty()) return 0;
    auto mode = CUBLASLT_SEARCH_LIMITED_BY_ALGO_ID;
    *limited = cublasLtMatmulPreferenceSetAttribute(p->pref,CUBLASLT_MATMUL_PREF_SEARCH_MODE,&mode,sizeof(mode));
    if (*limited) return 0;
    cublasLtMatmulHeuristicResult_t raw[32]{};
    for (auto& r : raw) r.algo = s.base;
    int n = 0;
    *limited = cublasLtMatmulAlgoGetHeuristic(p->lt,p->desc,p->w,p->x,p->d,p->d,p->pref,32,raw,&n);
    if (!*limited) {
        for (int i=0; i<n; ++i) consider(p,raw[i].algo,raw[i].state);
        for (const auto& row : p->rows) p->spaces[row.details[0]].seeds.push_back(row.algo);
    }
    return 0;
}
static int apply(Algo& a, const Axis& axis, size_t i) {
    auto [value,scheme] = axis.values[i];
    OK(cublasLtMatmulAlgoConfigSetAttribute(&a,axis.field,&value,sizeof(value)));
    if (axis.field == CUBLASLT_ALGO_CONFIG_SPLITK_NUM)
        OK(cublasLtMatmulAlgoConfigSetAttribute(&a,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,&scheme,sizeof(scheme)));
    return 0;
}
// Visit AlgoInit, one-field variations of complete seeds, then the default Cartesian space.
// A cursor avoids materializing the product and lets the caller rotate among IDs.
extern "C" int lt_expand(Plan* p, int id, int limit) {
    p->reset();
    auto& s = p->spaces.at(id);
    const size_t neighbors = s.seeds.size()*s.neighbors;
    const size_t end = 1+neighbors+s.product;
    while (s.cursor<end && p->count<limit) {
        size_t pos = s.cursor++;
        if (!pos) { consider(p,s.base); continue; }
        --pos;
        const bool seeded = pos<neighbors;
        const Algo& origin = seeded ? s.seeds[pos/s.neighbors] : s.base;
        Algo a = origin;
        int rc = 0;
        if (seeded) {
            pos %= s.neighbors;
            for (const auto& axis : s.axes) {
                if (pos<axis.values.size()) { rc = apply(a,axis,pos); break; }
                pos -= axis.values.size();
            }
        } else {
            pos -= neighbors;
            for (auto it=s.axes.rbegin(); it!=s.axes.rend() && !rc; ++it) {
                size_t n = it->values.size();
                // Keep the original unsplit defaults when no reduction is requested.
                if (it->field!=CUBLASLT_ALGO_CONFIG_SPLITK_NUM || pos%n)
                    rc = apply(a,*it,pos%n);
                pos /= n;
            }
        }
        if (rc || std::memcmp(&a,&origin,sizeof(a))) consider(p,a,rc);
    }
    return s.cursor<end;
}
extern "C" int lt_custom(Plan* p, int* value) {
    size_t written = 0;
    return cublasLtMatmulAlgoConfigGetAttribute(&p->algo,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
                                                value,sizeof(*value),&written);
}
extern "C" int lt_check(Plan* p, int index, void* token, size_t* bytes, int* details) {
    if(index < 0) {
        std::memcpy(&p->algo,token,sizeof(p->algo));
        return validate(p,bytes,details);
    }
    const auto& row = p->rows[index];
    p->algo = row.algo;
    std::memcpy(token,&p->algo,sizeof(p->algo));
    std::memcpy(details,row.details,sizeof(row.details));
    *bytes = row.bytes;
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
