"""PKIR -> NKI lowering; the Trainium backend of `nomad.lowering.lower` (contract §6).

`lower(doc, device)` returns a `LoweredNkiKernel`: generated NKI Python in `.source`, plus
`build()` / `simulate()` / `compile_neff()`. v0.1 covers the tiled-GEMM region only -- the same
region `nomad.lowering.cuda.tiled_gemm` covers -- so that one PKIR document lowers on both
backends. Reductions, transcendentals and RMSNorm (contract §9) arrive with the v0.2 constructs.

Importing this package does **not** import `nki`: source generation and `lower()` work on a plain
CPU checkout, and only `build()`, `simulate()` and `compile_neff()` need the Neuron toolchain.
"""

from __future__ import annotations

from nomad.lowering.nki.tiled_gemm import (
    TRN2,
    LoweredNkiKernel,
    NkiGemmRegion,
    NkiTarget,
    emit,
    find_neuronx_cc,
    lower,
    match,
)

__all__ = [
    "TRN2",
    "LoweredNkiKernel",
    "NkiGemmRegion",
    "NkiTarget",
    "emit",
    "find_neuronx_cc",
    "lower",
    "match",
]
