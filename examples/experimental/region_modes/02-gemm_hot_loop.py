# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Overlap GEMM with prefetching using two alternating buffers.

Follow the fx.copy and fx.gemm calls in tile_pair. Each stage computes one K tile
while loading the next. In tail the final stage skips all eight global loads.
"""

from types import SimpleNamespace

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.experimental import register_allocation as reg

BLOCK_M = 128
BLOCK_N = 128
BLOCK_K = 64
STAGES_A = 2

M, N, K = 4096, 4096, 4096


# Each MFMA updates c[m, n] from a[m, k] and b[buffer_index, n, k].
# The lds and buffer copy atoms move 128 bits per lane.
def tile_pair(v, mma, lds, buffer, stride_a, stride_b, k, *, last=False):
    """Compute K tiles k and k + 1. Only the final tile skips prefetching."""
    a, b, c = v.a, v.b, v.c
    k1 = fx.Int32(k + 1)
    offsets = [(k1 * stride_a, k1 * stride_b)]
    if not last:
        k2 = fx.Int32(k + 2)
        offsets.append((k2 * stride_a, k2 * stride_b))

    # This is a plain Python function. Its loops unroll while FlyDSL traces the kernel.
    with fx.region("tail" if last else "hot", mode="manual"):
        for stage in range(2):
            # Read A from LDS and B from registers while filling the other buffer pair.
            other = 1 - stage
            prefetch = stage < len(offsets)
            if prefetch:
                offset_a, offset_b = offsets[stage]

            # Start the first K half and get the LDS reads ahead of the MFMAs.
            fx.copy(lds, v.lds_src[stage, 0, 0], v.read_a[0, 0])
            fx.copy(lds, v.lds_src[stage, 1, 0], v.read_a[1, 0])
            fx.gemm(mma, c[0, 0], a[0, 0], b[stage, 0, 0], c[0, 0])
            fx.gemm(mma, c[0, 0], a[0, 1], b[stage, 0, 1], c[0, 0])
            fx.copy(lds, v.lds_src[stage, 2, 0], v.read_a[2, 0])
            fx.gemm(mma, c[0, 1], a[0, 0], b[stage, 1, 0], c[0, 1])
            fx.copy(lds, v.lds_src[stage, 3, 0], v.read_a[3, 0])
            fx.gemm(mma, c[1, 0], a[1, 0], b[stage, 0, 0], c[1, 0])
            fx.gemm(mma, c[0, 1], a[0, 1], b[stage, 1, 1], c[0, 1])

            # Interleave one global load and one LDS read with each row of MFMAs.
            for m in range(1, 8):
                if prefetch:
                    if m <= 4:
                        i = m - 1
                        fx.copy(buffer, v.global_a[i], v.copy_a[i], soffset=offset_a)
                    else:
                        i = m - 5
                        fx.copy(buffer, v.global_b[i], v.next_b[other, i], soffset=offset_b)

                if m < 4:
                    fx.gemm(mma, c[m, 0], a[m, 1], b[stage, 0, 1], c[m, 0])
                    fx.gemm(mma, c[m, 1], a[m, 0], b[stage, 1, 0], c[m, 1])
                else:
                    fx.gemm(mma, c[m, 1], a[m, 0], b[stage, 1, 0], c[m, 1])
                    fx.gemm(mma, c[m, 0], a[m, 1], b[stage, 0, 1], c[m, 0])

                half, row = divmod(m + 3, 8)
                fx.copy(lds, v.lds_src[stage, row, half], v.read_a[row, half])

                # Preserve the original GEMM's issue order at row boundaries.
                if m in (1, 3, 4):
                    fx.gemm(mma, c[m + 1, 0], a[m + 1, 0], b[stage, 0, 0], c[m + 1, 0])
                    fx.gemm(mma, c[m, 1], a[m, 1], b[stage, 1, 1], c[m, 1])
                else:
                    fx.gemm(mma, c[m, 1], a[m, 1], b[stage, 1, 1], c[m, 1])
                    row = (m + 1) % 8
                    step = 2 if m == 7 else 0
                    fx.gemm(mma, c[row, 0], a[row, step], b[stage, 0, step], c[row, 0])

            # Finish the second K half while writing A to the other LDS buffer.
            if prefetch:
                fx.copy(buffer, v.global_b[3], v.next_b[other, 3], soffset=offset_b)
            for m in range(6):
                fx.gemm(mma, c[m, 1], a[m, 2], b[stage, 1, 2], c[m, 1])
                fx.gemm(mma, c[m, 0], a[m, 3], b[stage, 0, 3], c[m, 0])
                if m < 5:
                    fx.copy(lds, v.lds_src[stage, m + 3, 1], v.read_a[m + 3, 1])
                if m < 4:
                    fx.gemm(mma, c[m + 1, 0], a[m + 1, 2], b[stage, 0, 2], c[m + 1, 0])
                    fx.gemm(mma, c[m, 1], a[m, 3], b[stage, 1, 3], c[m, 1])
                else:
                    fx.gemm(mma, c[m, 1], a[m, 3], b[stage, 1, 3], c[m, 1])
                    fx.gemm(mma, c[m + 1, 0], a[m + 1, 2], b[stage, 0, 2], c[m + 1, 0])
                if m >= 2:
                    fx.copy(lds, v.copy_a[m - 2], v.lds_dst[other, m - 2])

            fx.gpu.barrier()
            fx.gemm(mma, c[6, 1], a[6, 2], b[stage, 1, 2], c[6, 1])
            fx.gemm(mma, c[6, 0], a[6, 3], b[stage, 0, 3], c[6, 0])
            fx.gemm(mma, c[6, 1], a[6, 3], b[stage, 1, 3], c[6, 1])
            fx.gemm(mma, c[7, 0], a[7, 2], b[stage, 0, 2], c[7, 0])
            fx.gemm(mma, c[7, 1], a[7, 2], b[stage, 1, 2], c[7, 1])
            fx.gemm(mma, c[7, 0], a[7, 3], b[stage, 0, 3], c[7, 0])
            fx.gemm(mma, c[7, 1], a[7, 3], b[stage, 1, 3], c[7, 1])


# Starting VGPRs for the accumulators, A, double-buffered B and the copy of A.
VGPR_C, VGPR_A, VGPR_B, VGPR_COPY_A = 0, 64, 128, 160


def atom_views(
    thr_gA_k, thr_gB_k, thr_sA, thr_sA_s2r, copy_frag_A, frag_A, frag_B, frag_C, frag_A_retile, frag_B_retile
):
    """Prepare one-atom views for the two buffers before entering the K loop."""
    v = SimpleNamespace(
        a={}, b={}, c={}, lds_src={}, read_a={}, global_a={}, copy_a={}, global_b={}, lds_dst={}, next_b={}
    )
    for m in range(8):
        for kb in range(2):
            v.read_a[m, kb] = frag_A_retile[None, m, kb]
            for stage in range(2):
                # K half and stage first, then the row atom: the LDS address is one base plus a constant
                v.lds_src[stage, m, kb] = thr_sA_s2r[None, None, kb, stage][None, m]
        for k in range(4):
            v.a[m, k] = frag_A[None, m, (k % 2, k // 2)]
        for n in range(2):
            v.c[m, n] = frag_C[(None, 0), m, n]
    for n in range(2):
        for k in range(4):
            for stage in range(2):
                v.b[stage, n, k] = frag_B[None, n, (k % 2, k // 2), stage]
    for i in range(4):
        v.global_a[i] = thr_gA_k[None, i, 0, 0]
        v.copy_a[i] = copy_frag_A[None, i, 0]
        v.global_b[i] = thr_gB_k[None, i % 2, i // 2, 0]
        for stage in range(2):
            v.lds_dst[stage, i] = thr_sA[None, i, 0, stage]
            v.next_b[stage, i] = frag_B_retile[None, i % 2, i // 2, stage]
    return v


@flyc.kernel
def gemm_kernel(
    A: fx.Tensor,
    B: fx.Tensor,
    C: fx.Tensor,
    tiled_mma: fx.TiledMma,
    tiled_copy_g2s_A: fx.TiledCopy,
):
    tid = fx.thread_idx.x
    bid_x, bid_y, _ = fx.block_idx

    A = fx.rocdl.make_buffer_tensor(A, max_size=False)
    B = fx.rocdl.make_buffer_tensor(B, max_size=False)
    C = fx.rocdl.make_buffer_tensor(C, max_size=False)

    gA_k = fx.flat_divide(A, (BLOCK_M, BLOCK_K))[None, None, bid_x, None]  # (BM, BK, k)
    gB_k = fx.flat_divide(B, (BLOCK_N, BLOCK_K))[None, None, bid_y, None]  # (BN, BK, k)
    gC = fx.flat_divide(C, (BLOCK_M, BLOCK_N))[None, None, bid_x, bid_y]  # (BM, BN)

    thr_mma = tiled_mma.thr_slice(tid)
    thr_copy_g2s_A = tiled_copy_g2s_A.get_slice(tid)

    uni_copy_128b = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float16)
    buffer_copy_128b = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float16)
    buffer_copy_16b = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.Float16)

    thr_copy_s2r_A = fx.make_tiled_copy_A(buffer_copy_128b, tiled_mma).get_slice(tid)
    thr_copy_g2r_B = fx.make_tiled_copy_B(buffer_copy_128b, tiled_mma).get_slice(tid)
    thr_copy_r2g_C = fx.make_tiled_copy_C(buffer_copy_16b, tiled_mma).get_slice(tid)

    composed_layout_A = fx.make_composed_layout(
        fx.static(fx.SwizzleType.get(3, 3, 3)),
        fx.make_ordered_layout((BLOCK_M, BLOCK_K, STAGES_A), (1, 0, 2)),
    )
    sA = fx.make_view(fx.get_dyn_shared(fx.Float16), composed_layout_A)  # (BM, BK, STAGES_A)

    thr_gA_k = thr_copy_g2s_A.partition_S(gA_k)  # (VA, VM, VK, k)
    thr_sA = thr_copy_g2s_A.partition_D(sA)  # (VA, VM, VN, STAGES_A)

    thr_sA_s2r = thr_copy_s2r_A.partition_S(sA)  # (VA, VM, VK, STAGES_A)
    thr_gB_k = thr_copy_g2r_B.partition_S(gB_k)  # (VB, VN, VK, k)
    thr_gC = thr_copy_r2g_C.partition_S(gC)  # (VC, VM, VN)

    copy_frag_A = fx.make_fragment_like(thr_sA[None, None, None, 0])  # (VA, VM, VN)

    mma_frag_A = thr_mma.make_fragment_A(sA[None, None, 0])  # (VA, VM, VN)
    mma_frag_B = thr_mma.make_fragment_B(gB_k, stages=2)  # (VB, VM, VK, 2)
    mma_frag_C = thr_mma.make_fragment_C(gC)  # (VC, VM, VN)

    # Accumulators may move across the loop back edge.
    reg.register_place(mma_frag_C, reg.rocdl.VGPR32, start_idx=VGPR_C)
    reg.register_place(mma_frag_A, reg.rocdl.VGPR32, start_idx=VGPR_A)
    reg.register_place(mma_frag_B, reg.rocdl.VGPR32, start_idx=VGPR_B)
    reg.register_place(copy_frag_A, reg.rocdl.VGPR32, start_idx=VGPR_COPY_A)

    mma_frag_A_retile = thr_copy_s2r_A.retile(mma_frag_A)
    mma_frag_B_retile = thr_copy_g2r_B.retile(mma_frag_B)

    gA_k_stride = fx.get_scalar(gA_k.stride[2])
    gB_k_stride = fx.get_scalar(gB_k.stride[2])

    view = atom_views(
        thr_gA_k,
        thr_gB_k,
        thr_sA,
        thr_sA_s2r,
        copy_frag_A,
        mma_frag_A,
        mma_frag_B,
        mma_frag_C,
        mma_frag_A_retile,
        mma_frag_B_retile,
    )

    fx.copy(buffer_copy_128b, thr_gA_k[None, None, None, 0], copy_frag_A)
    fx.copy(buffer_copy_128b, thr_gB_k[None, None, None, 0], mma_frag_B_retile[None, None, None, 0])

    mma_frag_C.fill(0)

    fx.copy(uni_copy_128b, copy_frag_A, thr_sA[None, None, None, 0])
    fx.gpu.barrier()

    # The last pair prefetches only its second tile.
    for k_iter in range(0, K // BLOCK_K - 2, 2):
        tile_pair(view, tiled_mma, uni_copy_128b, buffer_copy_128b, gA_k_stride, gB_k_stride, k_iter)
    tile_pair(view, tiled_mma, uni_copy_128b, buffer_copy_128b, gA_k_stride, gB_k_stride, K // BLOCK_K - 2, last=True)

    mma_frag_C_f16 = fx.make_fragment_like(mma_frag_C, fx.Float16)
    mma_frag_C_retile = thr_copy_r2g_C.retile(mma_frag_C_f16)
    mma_frag_C_f16.store(mma_frag_C.load().to(fx.Float16))
    fx.copy(buffer_copy_16b, mma_frag_C_retile, thr_gC)


@flyc.jit
def preshuffle_gemm(
    A: fx.Tensor,
    B: fx.Tensor,
    C: fx.Tensor,
    stream: fx.Stream = fx.Stream(None),
):
    preshuffle_layout_B = fx.make_layout(((16, N // 16), (8, 4, K // 32)), ((8, 16 * K), (1, 8 * 16, 8 * 16 * 4)))
    preshuffle_B = fx.Tensor(fx.make_view(fx.get_iter(B), preshuffle_layout_B))

    val_per_thr = 8  # 16B / f16
    thrs_col = BLOCK_K // val_per_thr
    thrs_row = 256 // thrs_col

    tiled_copy_g2s_A = fx.make_tiled_copy(
        fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float16),
        fx.make_layout(((thrs_col, thrs_row), (1, val_per_thr)), ((thrs_row * val_per_thr, 1), (1, thrs_row))),
        fx.make_tile(thrs_row, BLOCK_K),
    )
    tiled_mma = fx.make_tiled_mma(
        fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 16, fx.Float16)),
        fx.make_layout((1, 4, 1), (0, 1, 0)),
        fx.make_tile(None, None, fx.make_layout((4, 4, 2), (1, 8, 4))),
    )

    gemm_kernel(A, preshuffle_B, C, tiled_mma, tiled_copy_g2s_A).launch(
        grid=(M // BLOCK_M, N // BLOCK_N, 1), block=(256, 1, 1), smem=32768, stream=stream
    )


def shuffle_weight(x: torch.Tensor, layout=(16, 16)) -> torch.Tensor:
    """``x`` in the order the preshuffled loads of B read it: tiles of ``layout`` rows by 16-byte columns.

    Here, not imported from the tests of the repository: the example runs from any folder.
    """
    rows, columns = layout
    width, per_load = columns * 2, 16 // x.element_size()
    tiles = x.view(-1, x.shape[-2] // rows, rows, x.shape[-1] // width, width // per_load, per_load)
    return tiles.permute(0, 1, 3, 4, 2, 5).contiguous().view(*x.shape)


def make_args(A, B, C):
    tA = flyc.from_dlpack(A).mark_layout_dynamic(leading_dim=1, divisibility=16)
    tC = flyc.from_dlpack(C).mark_layout_dynamic(leading_dim=1, divisibility=16)
    return tA, shuffle_weight(B, layout=(16, 16)), tC


def compile_demo():
    host = [torch.zeros(shape, dtype=torch.float16) for shape in ((M, K), (N, K), (M, N))]
    compiled = flyc.compile(preshuffle_gemm, *make_args(*host), compile_only=True)
    (report,) = compiled.region_reports().values()
    assert report["status"] == "ok", report["violations"]
    hot_region, tail_region = report["regions"]
    assert (hot_region["name"], tail_region["name"]) == ("hot", "tail")

    for region, expected_loads in ((hot_region, 16), (tail_region, 8)):
        assert region["mode"] == "manual" and region["order"]["result"] == "ok"
        ops = [inst["asm"] for inst in region["listing"]]
        loads = sum(op.startswith("buffer_load") for op in ops)
        mmas = sum(op.startswith("v_mfma") for op in ops)
        assert loads == expected_loads and mmas == 128
        print(f"{region['name']:4}  {loads:2} global loads, {mmas} MFMAs, {region['waits']} waits")
    return compiled


def run_demo(compiled) -> None:
    A = torch.randn(M, K, dtype=torch.float16).cuda()
    B = torch.randn(N, K, dtype=torch.float16).cuda()
    C = torch.zeros(M, N, dtype=torch.float16).cuda()
    compiled(*make_args(A, B, C), torch.cuda.current_stream())
    torch.testing.assert_close(C.float(), (A @ B.T).float(), atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    compiled = compile_demo()
    if torch.cuda.is_available():
        run_demo(compiled)
        print("Result correct: True")
    else:
        print("No device: compiled only.")
