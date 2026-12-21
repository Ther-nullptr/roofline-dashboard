"""Triton templates for integer activation quantization."""


def make_quant_kernels():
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
