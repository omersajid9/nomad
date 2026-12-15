"""Running a lowered NKI kernel on real Trainium silicon — the second G4 oracle (blockers §B1).

`nomad.lowering.nki.kernel.LoweredNkiKernel.simulate` runs a region through `nki.simulate`, a CPU
model of the NeuronCore. That is the oracle the proposal requires and the only one a machine with no
accelerator can have. This module adds the *other* oracle: compile the same generated source with
`neuronx-cc` and execute the resulting NEFF on an attached NeuronCore through `nrtpy`, the Neuron
Runtime's Python binding.

Three rules shape everything here.

1. **A simulated run and a device run are never interchangeable.** `DeviceOracle` only ever reports
   `execution: "device"`, `LoweredNkiKernel.simulate` only ever backs `execution: "cpu-simulator"`,
   and `DeviceOracle` contains no fallback to the simulator: if the silicon refuses the kernel, that
   is a failure to report, not a number to substitute.
2. **A host with no device keeps working.** Nothing at import time touches `nki`, `nrtpy` or
   `/dev/neuron*`; `probe_device()` answers `available=False` with a reason instead of raising, and
   the caller stays on `nki.simulate`.
3. **"Available" is proven, not inferred.** `probe_device()` only establishes that the pieces are
   present. `selfcheck()` goes further and actually compiles and executes a two-element `nl.exp`
   kernel on the device, because the ways this host can fail *after* every static check passes are
   real and were observed: a `libnrt` older than the NEFF the installed `neuronx-cc` emits reports
   `NRT_UNSUPPORTED_NEFF_VERSION` at load time, long after `import nki.runtime` succeeded. Only
   `selfcheck()` is strong enough to decide that the device oracle may be preferred.

### What the host needs

The `nki` wheel does not bundle the Neuron Runtime. Device execution additionally needs:

* the `nrtpy` wheel (`pip install nrtpy --extra-index-url=https://pip.repos.neuron.amazonaws.com`),
  which is *not* a declared dependency of `nki`;
* `libnrt.so.1` on the dynamic loader path (`LD_LIBRARY_PATH`), from `aws-neuronx-runtime-lib`;
* a `libnrt` at least as new as the NEFF feature set `neuronx-cc` emits;
* `/dev/neuron*` and the `neuron` kernel module.

`docs/neuron-runbook.md` §7 records the exact versions this was established with.
"""

from __future__ import annotations

import importlib
import os
import platform
import tempfile
from dataclasses import dataclass, field
from glob import glob
from pathlib import Path
from typing import Any

from nomad.lowering.common import LoweringError
from nomad.lowering.nki.kernel import find_neuronx_cc

__all__ = [
    "DEVICE_EXECUTION",
    "DEVICE_NODES",
    "SIMULATOR_EXECUTION",
    "DeviceOracle",
    "DeviceStatus",
    "probe_device",
    "selfcheck",
]

#: `provenance.execution` for a number that came off a NeuronCore.
DEVICE_EXECUTION = "device"
#: `provenance.execution` for a number that came off `nki.simulate`, i.e. the CPU.
SIMULATOR_EXECUTION = "cpu-simulator"

#: Glob the Neuron driver exposes one node per attached NeuronDevice under.
DEVICE_NODES = "/dev/neuron*"

#: Env var that makes `nki.jit` run on the CPU simulator. When it is on, no device claim is honest,
#: so `probe_device()` refuses rather than quietly producing a simulated number labelled `device`.
SIMULATOR_ENV = "NKI_SIMULATOR"
#: Logical NeuronCore degree. The compiler and the runtime must agree, or the NEFF fails to load;
#: `nki` defaults to 1, so pin the runtime to 1 as well unless the caller already chose.
LNC_ENV = "NEURON_LOGICAL_NC_CONFIG"

#: The selfcheck kernel's shape. Two partitions by one free element: the smallest tile that is still
#: a legal `nl.load`/`nl.store` pair, so the check times a compile, not a kernel.
_SELFCHECK_SHAPE = (2, 1)
#: `exp` on the Tensor/Vector engines is a hardware approximation, so the selfcheck asserts an
#: engineering tolerance rather than equality -- `nki.simulate` is the path that returns 0.0 error.
_SELFCHECK_TOLERANCE = 1e-3


@dataclass(frozen=True)
class DeviceStatus:
    """Whether this host can execute a NKI kernel on silicon, and the evidence either way.

    `reason` is the specific failing condition in the caller's own words when `available` is False,
    and `None` when it is True. `detail` is what was observed while deciding -- device nodes,
    package versions, the error text a failing step produced -- and is recorded beside any number
    this oracle produces so a reader can tell which silicon, and which runtime, it came off.
    """

    available: bool
    reason: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"available": self.available, "reason": self.reason, "detail": dict(self.detail)}


def _simulator_forced() -> bool:
    value = os.environ.get(SIMULATOR_ENV, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _package_version(name: str) -> str | None:
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:  # pragma: no cover - stdlib since 3.8
        return None
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _observed() -> dict[str, Any]:
    """The host facts the decision is made on, recorded whichever way the decision goes."""
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "device_nodes": sorted(glob(DEVICE_NODES)),
        "ld_library_path": os.environ.get("LD_LIBRARY_PATH", ""),
        "nki": _package_version("nki"),
        "nrtpy": _package_version("nrtpy"),
        "neuronx_cc": _package_version("neuronx-cc"),
        "neuronx_cc_path": find_neuronx_cc(),
        LNC_ENV: os.environ.get(LNC_ENV),
        SIMULATOR_ENV: os.environ.get(SIMULATOR_ENV),
    }


def probe_device() -> DeviceStatus:
    """The static half of the question: are the device, the driver and the runtime binding present?

    Cheap, side-effect free (beyond importing `nrtpy`), and deliberately *not* sufficient to select
    the device oracle -- see `selfcheck()`. Never raises: a host with no accelerator gets
    `available=False` and a reason.
    """
    detail = _observed()
    if detail["system"] != "Linux" or detail["machine"] not in {"x86_64", "amd64"}:
        return DeviceStatus(
            False,
            f"the Neuron Runtime ships only for amd64 Linux; this host is "
            f"{detail['system']} {detail['machine']}",
            detail,
        )
    if not detail["device_nodes"]:
        return DeviceStatus(
            False,
            f"no {DEVICE_NODES} node: no NeuronDevice is attached, or the neuron driver is not "
            "loaded",
            detail,
        )
    if _simulator_forced():
        return DeviceStatus(
            False,
            f"{SIMULATOR_ENV} is set, so `nki` runs on the CPU simulator; no result from this "
            "process may be labelled a device result",
            detail,
        )
    if detail["neuronx_cc_path"] is None:
        return DeviceStatus(
            False,
            "neuronx-cc was not found on PATH, beside this interpreter, or under NEURON_HOME; a "
            "NEFF cannot be built, so nothing can be loaded onto the device",
            detail,
        )
    try:
        importlib.import_module("nki")
    except ImportError as exc:
        return DeviceStatus(False, f"the `nki` package is not importable ({exc})", detail)
    # `nki.runtime` re-exports `nrtpy`, which links `libnrt.so.1`. Both the missing wheel and the
    # missing shared object surface here, and they are different fixes, so keep the real text.
    try:
        importlib.import_module("nki.runtime")
    except ImportError as exc:
        return DeviceStatus(
            False,
            f"nki.runtime (the Neuron Runtime binding) is not importable ({exc}); install the "
            "`nrtpy` wheel and put libnrt.so.1 on LD_LIBRARY_PATH",
            detail,
        )
    return DeviceStatus(True, None, detail)


_SELFCHECK: DeviceStatus | None = None


def selfcheck(*, refresh: bool = False) -> DeviceStatus:
    """Prove device execution by doing it: compile and run a tiny `nl.exp` on a NeuronCore.

    This is the condition under which a caller may prefer the device oracle. `probe_device()` alone
    is not: a `libnrt` older than the NEFF the installed `neuronx-cc` emits passes every static
    check and then fails at `nrt_load` with `NRT_UNSUPPORTED_NEFF_VERSION`. Running one real kernel
    is the only check that covers the compiler/runtime pair as actually installed.

    Cached per process -- the answer cannot change under a fixed environment, and the compile costs
    tens of seconds. Returns `available=False` carrying the real error text; never raises.
    """
    global _SELFCHECK
    if _SELFCHECK is not None and not refresh:
        return _SELFCHECK
    status = probe_device()
    if not status.available:
        _SELFCHECK = status
        return status
    detail = dict(status.detail)
    try:
        error = _run_selfcheck_kernel(detail)
    except Exception as exc:  # a runtime/compiler failure is an answer, not a crash
        detail["selfcheck_error"] = f"{type(exc).__name__}: {' '.join(str(exc).split())}"[:600]
        _SELFCHECK = DeviceStatus(
            False,
            "a NKI kernel could not be executed on this host's NeuronDevice: "
            f"{detail['selfcheck_error']}",
            detail,
        )
        return _SELFCHECK
    if error > _SELFCHECK_TOLERANCE:
        detail["selfcheck_max_abs_err"] = error
        _SELFCHECK = DeviceStatus(
            False,
            f"the device selfcheck kernel ran but returned max |err| {error:.4g} against numpy, "
            f"over the {_SELFCHECK_TOLERANCE:.0e} tolerance; this runtime is not trustworthy",
            detail,
        )
        return _SELFCHECK
    detail["selfcheck_max_abs_err"] = error
    _SELFCHECK = DeviceStatus(True, None, detail)
    return _SELFCHECK


def _pin_lnc() -> None:
    """Pin the runtime's LNC degree to the 1 that `nki` compiles for, unless the caller chose."""
    os.environ.setdefault(LNC_ENV, "1")


def _run_selfcheck_kernel(detail: dict[str, Any]) -> float:
    """Compile and execute `exp` over a 2x1 fp32 tile on the device; return max |err| vs numpy."""
    import nki
    import nki.language as nl
    import numpy as np

    _pin_lnc()

    @nki.jit
    def nomad_device_selfcheck(a):
        out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
        nl.store(out, nl.exp(nl.load(a)))
        return out

    operand = np.full(_SELFCHECK_SHAPE, 0.5, dtype=np.float32)
    with tempfile.TemporaryDirectory(prefix="nomad_nki_selfcheck_") as work:
        compiled = _compile(nomad_device_selfcheck, {"a": operand}, Path(work) / "selfcheck.neff")
        detail["selfcheck_neff_bytes"] = Path(compiled.neff_path).stat().st_size
        outputs = _execute(compiled, {"a": operand})
    produced = np.asarray(outputs[0], dtype=np.float32)
    return float(np.abs(produced - np.exp(operand)).max())


def _compile(kernel: Any, inputs: dict[str, Any], out: Path, *, target: str = "trn2") -> Any:
    """`neuronx-cc` -> NEFF for one `@nki.jit` callable traced at `inputs`. Raises `L-COMPILE`."""
    try:
        from nki.compiler._baremetal_driver import compile_kernel_to_neff_baremetal
        from nki.compiler.ncc_driver import CompileOptions
    except ImportError as exc:
        raise LoweringError(
            "L-COMPILE", "", f"the NKI compiler driver is not importable ({exc})"
        ) from exc
    compiler = find_neuronx_cc()
    if compiler is None:
        raise LoweringError(
            "L-COMPILE",
            "",
            "neuronx-cc was not found on PATH, beside this interpreter, or under NEURON_HOME",
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    options = CompileOptions(
        target=target,
        lnc=1,
        output_path=str(out.resolve()),
        neuronx_cc_path=compiler,
        verbose=False,
    )
    try:
        return compile_kernel_to_neff_baremetal(kernel, inputs, options)
    except LoweringError:
        raise
    except Exception as exc:
        detail = " ".join(str(exc).split())[:300]
        raise LoweringError("L-COMPILE", "", f"neuronx-cc failed: {detail}") from exc


def _execute(compiled: Any, inputs: dict[str, Any]) -> tuple[Any, ...]:
    """Load the NEFF onto a NeuronCore and run it once. Raises `L-DEVICE` on a runtime failure."""
    from nki.compiler.ncc_driver import Device

    outputs = compiled.prepare_outputs()
    try:
        compiled.execute(inputs, outputs, device=Device.TRAINIUM)
    except LoweringError:
        raise
    except Exception as exc:
        detail = " ".join(str(exc).split())[:300]
        raise LoweringError(
            "L-DEVICE", "", f"the Neuron Runtime refused the NEFF: {detail}"
        ) from exc
    return tuple(outputs[spec.name] for spec in compiled.output_specs if spec is not None)


def _as_numpy(value: Any) -> Any:
    """A G4 case hands over torch CPU tensors; the NEFF tracer and `nrtpy` want numpy."""
    import numpy as np

    detach = getattr(value, "detach", None)
    if detach is not None:  # torch.Tensor
        value = detach().cpu().numpy()
    return np.ascontiguousarray(value)


class DeviceOracle:
    """A `LoweredNkiKernel` that executes on a NeuronCore instead of in `nki.simulate`.

    Wraps rather than subclasses, so the lowering keeps one and only one meaning for `simulate()`.
    Every attribute the differential harness reads off a lowered artifact -- `source`, `function`,
    `inputs`, `meta`, `region` -- is delegated to the wrapped kernel, so this is a drop-in candidate
    for `nomad.difftest.groups.run_group_nki`.

    `simulate` is an **alias for `execute`**, not a simulation: `run_group_nki` looks the candidate
    up under that name, and the name is the only thing shared. Nothing this class returns is ever
    labelled `cpu-simulator`; the caller records `provenance.execution = "device"` for it.

    One NEFF is compiled per distinct (shape, dtype) signature and cached for the process, because
    G4 and G5 walk the same shape bindings and a NEFF is shape-specialized.
    """

    def __init__(self, kernel: Any, *, core_id: int = 0, target: str | None = None) -> None:
        self.kernel = kernel
        self.core_id = int(core_id)
        meta = getattr(kernel, "meta", None) or {}
        self.target = str(target or meta.get("nki_target") or "trn2")
        self._compiled: dict[tuple[Any, ...], Any] = {}
        self._workdir: Path | None = None

    def __getattr__(self, name: str) -> Any:
        # Only reached for attributes this class does not define, so `simulate`/`execute`/
        # `benchmark` always resolve on this class, never on the wrapped kernel.
        kernel = self.__dict__.get("kernel")
        if kernel is None:  # pragma: no cover - `kernel` is bound first in __init__
            raise AttributeError(name)
        return getattr(kernel, name)

    @property
    def execution(self) -> str:
        """What a number produced through this object is: silicon, always."""
        return DEVICE_EXECUTION

    def _names(self, count: int) -> tuple[str, ...]:
        """The generated entry point's parameter names, which key the NEFF's input tensors.

        Resolved through `nomad.difftest.groups.kernel_inputs`, the same reader the differential
        harness uses to check this candidate's arity -- a second, independent reader could agree
        with the arity check and still bind the positional arguments to the wrong names. Imported
        inside the method so importing this module does not pull the differential harness in.
        """
        from nomad.difftest.groups import kernel_inputs

        names = kernel_inputs(self.kernel) or ()
        if len(names) != count:
            raise LoweringError(
                "L-DEVICE",
                "",
                f"the generated entry {getattr(self.kernel, 'function', '?')!r} declares "
                f"{len(names)} parameters but was called with {count} arguments",
            )
        return names

    def _for(self, inputs: dict[str, Any]) -> Any:
        key = tuple((name, array.shape, str(array.dtype)) for name, array in inputs.items())
        cached = self._compiled.get(key)
        if cached is not None:
            return cached
        if self._workdir is None:
            self._workdir = Path(tempfile.mkdtemp(prefix="nomad_nki_device_"))
        name = f"{getattr(self.kernel, 'name', 'kernel')}_{len(self._compiled)}.neff"
        compiled = _compile(self.kernel.build(), inputs, self._workdir / name, target=self.target)
        self._compiled[key] = compiled
        return compiled

    def _bind(self, args: tuple[Any, ...]) -> dict[str, Any]:
        arrays = [_as_numpy(arg) for arg in args]
        return dict(zip(self._names(len(arrays)), arrays, strict=True))

    def execute(self, *args: Any) -> Any:
        """Run the region on a NeuronCore over `args` and return its output(s).

        Mirrors `LoweredNkiKernel.simulate`'s signature and return shape so the two are
        interchangeable *as candidates* -- and only as candidates. There is no simulator fallback:
        a device failure raises `LoweringError('L-DEVICE', ...)`.
        """
        _pin_lnc()
        inputs = self._bind(args)
        outputs = _execute(self._for(inputs), inputs)
        return outputs[0] if len(outputs) == 1 else outputs

    #: `run_group_nki` reads the candidate off this attribute. See the class docstring: this is the
    #: device path under the name the harness looks for, not a simulated one.
    simulate = execute

    def benchmark(self, *args: Any, warmup: int = 5, iterations: int = 20) -> dict[str, Any]:
        """Measured on-device latency for one shape, in milliseconds.

        `nrtpy` times the NEFF on the device itself across `iterations` runs after `warmup`, so the
        number excludes host dispatch. Returns the mean plus the spread it was drawn from, because a
        mean with no spread is not a measurement anyone can check.
        """
        _pin_lnc()
        inputs = self._bind(args)
        compiled = self._for(inputs)
        try:
            result = compiled.benchmark(warmup=warmup, iterations=iterations, **inputs)
        except LoweringError:
            raise
        except Exception as exc:
            detail = " ".join(str(exc).split())[:300]
            raise LoweringError("L-DEVICE", "", f"on-device benchmark failed: {detail}") from exc
        if result.latency is None:  # pragma: no cover - benchmark() always fills it
            raise LoweringError("L-DEVICE", "", "the device benchmark returned no latency")
        row: dict[str, Any] = {
            "kernel_ms": result.latency * 1e3,
            "iterations": result.benchmark_iterations,
            "warmup": result.benchmark_warmup,
        }
        for key, value in (
            ("kernel_ms_min", result.latency_min),
            ("kernel_ms_max", result.latency_max),
            ("kernel_ms_std", result.latency_std),
        ):
            row[key] = None if value is None else value * 1e3
        mac_count = getattr(getattr(compiled, "bir", None), "mac_count", None)
        if mac_count:
            # A measured achieved rate: the MAC count is the compiler's static count for this NEFF
            # and the time came off the device. Not a peak, and not compared to one -- `trn2.yaml`
            # declares no `cost.peak_flops` (blockers §B9), so no utilization figure is claimed.
            row["mac_count"] = int(mac_count)
            row["achieved_flops"] = (2.0 * int(mac_count)) / result.latency
        return row
