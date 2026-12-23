# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""Move the A1 load across the first WMMA on gfx1250.

Each BF16 fragment needs two 128-bit loads per lane. The first WMMA uses
only A0 and B0, so both halves of A1 can move without changing the result.
The Python loop over B and the n == 0 check run at trace time.
Use the auto build of the late A1 order as the baseline for both manual schedules.
"""

from types import SimpleNamespace

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.runtime.device import get_rocm_arch


def auto_baseline(copy_atom, mma_atom, src, dst, a, b, c):
    with fx.region("tile", mode="auto"):
        fx.copy(copy_atom, src.A0_lo, dst.A0_lo)
        fx.copy(copy_atom, src.A0_hi, dst.A0_hi)

        for n in range(2):
            fx.copy(copy_atom, src.B_lo[n], dst.B_lo[n])
            fx.copy(copy_atom, src.B_hi[n], dst.B_hi[n])
            fx.gemm(mma_atom, c[0, n], a[0], b[n], c[0, n])
            if n == 0:
                fx.copy(copy_atom, src.A1_lo, dst.A1_lo)
                fx.copy(copy_atom, src.A1_hi, dst.A1_hi)
            fx.gemm(mma_atom, c[1, n], a[1], b[n], c[1, n])


def manual_a1_late(copy_atom, mma_atom, src, dst, a, b, c):
    with fx.region("tile", mode="manual"):
        fx.copy(copy_atom, src.A0_lo, dst.A0_lo)
        fx.copy(copy_atom, src.A0_hi, dst.A0_hi)

        for n in range(2):
            fx.copy(copy_atom, src.B_lo[n], dst.B_lo[n])
            fx.copy(copy_atom, src.B_hi[n], dst.B_hi[n])
            fx.gemm(mma_atom, c[0, n], a[0], b[n], c[0, n])
            if n == 0:  # Load A1 after the first WMMA.
                fx.copy(copy_atom, src.A1_lo, dst.A1_lo)
                fx.copy(copy_atom, src.A1_hi, dst.A1_hi)
            fx.gemm(mma_atom, c[1, n], a[1], b[n], c[1, n])


def manual_a1_early(copy_atom, mma_atom, src, dst, a, b, c):
    with fx.region("tile", mode="manual"):
        fx.copy(copy_atom, src.A0_lo, dst.A0_lo)
        fx.copy(copy_atom, src.A0_hi, dst.A0_hi)

        for n in range(2):
            fx.copy(copy_atom, src.B_lo[n], dst.B_lo[n])
            fx.copy(copy_atom, src.B_hi[n], dst.B_hi[n])
            if n == 0:  # Load A1 before the first WMMA.
                fx.copy(copy_atom, src.A1_lo, dst.A1_lo)
                fx.copy(copy_atom, src.A1_hi, dst.A1_hi)
            fx.gemm(mma_atom, c[0, n], a[0], b[n], c[0, n])
            fx.gemm(mma_atom, c[1, n], a[1], b[n], c[1, n])


def loads_before_wmma(compiled):
    (report,) = compiled.region_reports().values()
    (tile,) = report["regions"]
    assert tile["name"] == "tile" and tile["status"] == "ok"
    if tile["mode"] == "manual":
        assert tile["order"]["result"] == "ok" and tile["added"]["waits"] > 0

    loads = 0
    counts = []
    for entry in tile["listing"]:
        asm = entry["asm"]
        if asm.startswith("buffer_load"):
            assert asm.split()[0] == "buffer_load_b128"
            loads += 1
        elif asm.startswith("v_wmma"):
            assert asm.split()[0] == "v_wmma_f32_16x16x32_bf16"
            counts.append(loads)
    assert loads == 8 and len(counts) == 4
    return tile["mode"], counts


def compile_demo():
    a = torch.zeros(32, 32, dtype=torch.bfloat16)
    b = torch.zeros_like(a)
    c = torch.zeros(32, 32, dtype=torch.float32)
    auto = flyc.compile(build(auto_baseline), a, b, c, compile_only=True)
    mode, baseline = loads_before_wmma(auto)
    assert mode == "auto"

    print("gfx1250 buffer loads issued before each WMMA")
    print("Schedule          Loads           First WMMA vs auto")
    print(f"auto              {baseline}")
    manuals = []
    for label, schedule, expected in (
        ("manual, late A1", manual_a1_late, [4, 6, 8, 8]),
        ("manual, early A1", manual_a1_early, [6, 6, 8, 8]),
    ):
        manual = flyc.compile(build(schedule), a, b, c, compile_only=True)
        mode, counts = loads_before_wmma(manual)
        assert mode == "manual" and counts == expected
        print(f"{label:18}{str(counts):16}{counts[0] - baseline[0]:+d}")
        manuals.append(manual)
    return auto, manuals


def run_demo(auto, manuals) -> None:
    # Small integers give an exact FP32 reference.
    a = (torch.randn(32, 32) * 4).round().bfloat16().cuda()
    b = (torch.randn(32, 32) * 4).round().bfloat16().cuda()
    reference = a.float() @ b.float().T
    stream = torch.cuda.current_stream()
    auto_out = torch.full_like(reference, float("nan"))
    auto(a, b, auto_out, stream)
    torch.testing.assert_close(auto_out, reference, atol=0, rtol=0)
    for manual in manuals:
        manual_out = torch.full_like(reference, float("nan"))
        manual(a, b, manual_out, stream)
        torch.testing.assert_close(manual_out, auto_out, atol=0, rtol=0)
    print("Auto and both manual schedules match the FP32 reference exactly.")


def copy_views(A, B):
    """Slice each fragment into two 128-bit views before entering the region."""
    return SimpleNamespace(
        A0_lo=A[(None, 0), 0, 0],
        A0_hi=A[(None, 1), 0, 0],
        A1_lo=A[(None, 0), 1, 0],
        A1_hi=A[(None, 1), 1, 0],
        B_lo=(B[(None, 0), 0, 0], B[(None, 0), 1, 0]),
        B_hi=(B[(None, 1), 0, 0], B[(None, 1), 1, 0]),
    )


def build(schedule):
    if not get_rocm_arch().startswith("gfx1250"):
        raise RuntimeError("This WMMA example requires gfx1250.")

    @flyc.kernel
    def tile_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor):
        tid = fx.thread_idx.x
        A = fx.rocdl.make_buffer_tensor(A)
        B = fx.rocdl.make_buffer_tensor(B)
        C = fx.rocdl.make_buffer_tensor(C)
        mma_atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
        tiled_mma = fx.make_tiled_mma(mma_atom, fx.make_layout((1, 1, 1), (0, 0, 0)))
        copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
        copy_c = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        thr_mma = tiled_mma.thr_slice(tid)
        thr_copy_A = fx.make_tiled_copy_A(copy_atom, tiled_mma).get_slice(tid)
        thr_copy_B = fx.make_tiled_copy_B(copy_atom, tiled_mma).get_slice(tid)
        thr_copy_C = fx.make_tiled_copy_C(copy_c, tiled_mma).get_slice(tid)
        frag_A = thr_mma.make_fragment_A(A)
        frag_B = thr_mma.make_fragment_B(B)
        frag_C = thr_mma.make_fragment_C(C)
        src = copy_views(thr_copy_A.partition_S(A), thr_copy_B.partition_S(B))
        dst = copy_views(thr_copy_A.retile(frag_A), thr_copy_B.retile(frag_B))

        def operand(frag, i):
            # WMMA consumes both halves as a single vector.
            view = frag[None, i, 0]
            return fx.make_view(fx.get_iter(view), fx.coalesce(view.layout))

        a = operand(frag_A, 0), operand(frag_A, 1)
        b = operand(frag_B, 0), operand(frag_B, 1)
        frag_C.fill(0)
        c = {(m, n): frag_C[None, m, n] for m in range(2) for n in range(2)}
        schedule(copy_atom, mma_atom, src, dst, a, b, c)

        fx.copy(copy_c, thr_copy_C.retile(frag_C), thr_copy_C.partition_S(C), pred=None)

    @flyc.jit
    def launch(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        layout = fx.make_layout((32, 32), (32, 1))
        A = fx.Tensor(fx.make_view(fx.get_iter(A), layout))
        B = fx.Tensor(fx.make_view(fx.get_iter(B), layout))
        C = fx.Tensor(fx.make_view(fx.get_iter(C), layout))
        tile_kernel(A, B, C).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    return launch


if __name__ == "__main__":
    auto, manuals = compile_demo()
    if torch.cuda.is_available():
        run_demo(auto, manuals)
    else:
        print("No device: compiled only.")
