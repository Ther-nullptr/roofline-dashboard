"""Existing JIT templates from ada/backends/triton_ops.py, without the search code."""


def make_triton_kernel():
    # The blocked/grouped matmul follows Triton's upstream 03-matrix-multiplication tutorial.
    import triton

    global tl
    import triton.language as tl

    @triton.jit
    def matrix(
        a,
        w,
        c,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        LDA: tl.constexpr,
        LDW: tl.constexpr,
        LDC: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP: tl.constexpr,
        INTEGER: tl.constexpr,
        PERSISTENT: tl.constexpr = 0,
    ):
        grid_m = tl.cdiv(M, BM)
        grid_n = tl.cdiv(N, BN)
        num_tiles = grid_m * grid_n
        # Static program-to-tile assignment from Triton's persistent matmul
        # tutorial. A grid-sized stride makes the ordinary variant run one tile.
        for pid in tl.range(tl.program_id(0), num_tiles, PERSISTENT if PERSISTENT else num_tiles):
            group = pid // (GROUP * grid_n)
            first_row = group * GROUP
            rows_in_group = tl.minimum(grid_m - first_row, GROUP)
            pid_m = first_row + (pid % (GROUP * grid_n)) % rows_in_group
            pid_n = (pid % (GROUP * grid_n)) // rows_in_group
            rows = pid_m * BM + tl.arange(0, BM)
            columns = pid_n * BN + tl.arange(0, BN)
            k = tl.arange(0, BK)
            accumulator = tl.full((BM, BN), 0, tl.int32 if INTEGER else tl.float32)
            for base in range(tl.cdiv(K, BK)):
                depth = base * BK + k
                x = tl.load(
                    a + rows[:, None] * LDA + depth[None, :], (rows[:, None] < M) & (depth[None, :] < K), 0
                )
                y = tl.load(
                    w + columns[None, :] * LDW + depth[:, None],
                    (depth[:, None] < K) & (columns[None, :] < N),
                    0,
                )
                accumulator = tl.dot(x, y, accumulator)
            tl.store(
                c + rows[:, None] * LDC + columns[None, :],
                accumulator,
                (rows[:, None] < M) & (columns[None, :] < N),
            )

    return triton, matrix


def make_quant_kernels():
    # Row indexing and reductions follow the existing KV8 pack template in
    # thor_smoke/kernels/kv8_attention.py. The codecs here are signed integer RTN.
    import triton

    global tl
    import triton.language as tl

    global libdevice
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def amax(source, output, M: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        col = tl.arange(0, COLS)
        values = tl.load(source + row[:, None] * K + col[None, :], (row[:, None] < M) & (col[None, :] < K), 0)
        tl.store(output + row, tl.max(tl.abs(values), 1), row < M)

    @triton.jit
    def scale(
        maxima,
        output,
        M: tl.constexpr,
        LIMIT: tl.constexpr,
        BLOCK: tl.constexpr,
        MULTIPLY_RECIPROCAL: tl.constexpr,
    ):
        offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        maximum = tl.load(maxima + offset, offset < M, 0)
        if MULTIPLY_RECIPROCAL:
            divided = libdevice.mul_rn(maximum, 1.0 / LIMIT)
        else:
            divided = tl.div_rn(maximum, LIMIT)
        factor = tl.where(maximum == 0, 1.0, divided)
        tl.store(output + offset, factor, offset < M)

    @triton.jit
    def quantize_codes(
        source,
        scale,
        output,
        COUNT: tl.constexpr,
        K: tl.constexpr,
        LIMIT: tl.constexpr,
        SCALAR: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        values = tl.load(source + offset, offset < COUNT, 0).to(tl.float32)
        factor = tl.load(scale) if SCALAR else tl.load(scale + offset // K, offset < COUNT, 1)
        codes = libdevice.rint(values * tl.div_rn(1.0, factor))
        codes = tl.maximum(-LIMIT, tl.minimum(LIMIT, codes)).to(tl.int8)
        tl.store(output + offset, codes, offset < COUNT)

    @triton.jit
    def pack(codes, output, COUNT: tl.constexpr, BLOCK: tl.constexpr):
        offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        low = tl.load(codes + offset * 2, offset < COUNT, 0).to(tl.uint8) & 15
        high = (tl.load(codes + offset * 2 + 1, offset < COUNT, 0).to(tl.uint8) & 15) << 4
        tl.store(output + offset, low | high, offset < COUNT)

    return triton, amax, scale, quantize_codes, pack
