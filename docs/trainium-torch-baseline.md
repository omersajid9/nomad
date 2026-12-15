# A torch baseline on Trainium: what it took, and what it costs to compare

Sec.5.3 reported `speedup: null` for every trn2 timing row. The stated reason was that
`torch-neuronx` was not installed and so there was no device-side baseline to divide by. That
reason is now **wrong on its first clause and right on its second, for a different reason**. This
file records both, because the first is a fact about this host and the second is a fact about
measurement that does not go away once the package is installed.

## 1. torch does run on a NeuronCore here

It does now. The working combination on this node is:

```text
python            3.12
torch             2.13.0+cpu
torch-neuronx     2.13.3.0.1907+a64e62ea3.dev
torch-xla         not required
```

`torch-neuronx` registers a **native** device, so the baseline is ordinary torch:

```python
import torch, torch_neuronx  # the import is what registers `neuron`

x = torch.randn(128, 1024, dtype=torch.float16, device="neuron")
w = torch.randn(3072, 1024, dtype=torch.float16, device="neuron")
y = x @ w.t()  # runs on the NeuronCore
```

`torch.accelerator.current_accelerator()` returns `neuron`, `torch_neuronx.synchronize()` is the
sync primitive, and `torch._dynamo.list_backends()` includes a `neuron` backend, so
`torch.compile(fn, backend="neuron")` is also available. Both arms are therefore measurable, and
Sec.5.3's "not installed" clause no longer describes the tree.

Required environment, all three parts:

```text
PATH=<env>/bin:/opt/aws/neuron/bin:...     # neuronx-cc is invoked by posix_spawn; see §2.4
LD_LIBRARY_PATH=/opt/aws/neuron/lib
TORCH_DEVICE_BACKEND_AUTOLOAD=0
```

## 2. Three installs that failed first, and why each one failed

Worth recording because each failure was a different layer, and the first two look identical from
the outside (`ImportError` on `torch_neuronx/_C.so`).

### 2.1 The resolver quietly pulled CUDA

`pip install torch==2.9.0 torch-xla torch-neuronx` resolved, downloaded ~1.5 GB of
`nvidia-*-cu12` wheels and `triton`, and was killed partway through `Installing collected
packages:`. The exit status seen afterwards was `0` because it belonged to a trailing `echo`, not
to pip -- so "exit 0" and "`No module named 'torch'`" were both true at once. The fix is upstream's
flag, not a longer timeout:

```text
uv pip install --torch-backend cpu --index https://pip.repos.neuron.amazonaws.com \
    --index-strategy unsafe-best-match --constraint <lock>
```

With `--torch-backend cpu` the same install finished in **8.5 s**. There is no GPU on this node, so
every one of those CUDA wheels was going to be dead weight.

### 2.2 The newest `torch-neuronx` needs a newer runtime than this host has

`torch-neuronx==2.13.3.1.53673+12cb4e6` -- the version in upstream's tested lock -- fails with:

```text
ImportError: .../torch_neuronx/_C.so: undefined symbol: nrta_tensor_cast, version NRT_3.0.0
```

This is a **runtime-library** mismatch, not a Python one. Upstream's container installs
`aws-neuronx-runtime-lib 2.36.8.0`; this host has `2.34.10.0`:

```text
/opt/aws/neuron/lib/libnrt.so.1 -> libnrt.so.2.34.10.0
```

The subtlety that makes this confusing: our `libnrt` **does** export the `NRT_3.0.0` version tag,
so the tag is not the discriminator. `2.36.8.0` added `nrta_tensor_cast` *under the existing tag*.
Checking the tag alone would say the host is new enough; only `objdump -T | grep nrta_tensor_cast`
says it is not.

### 2.3 The older `torch-neuronx` needs a newer glibc than this host has

Dropping to the other public build, `2.13.3.0.283+dc70ffa`, moves the failure one layer down:

```text
ImportError: /lib/x86_64-linux-gnu/libm.so.6: version `GLIBC_2.43' not found
```

This host is glibc **2.39** (`Ubuntu GLIBC 2.39-0ubuntu8.8`); upstream builds on `ubuntu:26.04`,
which ships 2.43. So of the two builds the public index offers for torch 2.13, one is too new for
our runtime and the other is too new for our libc. Neither can be made to work by installing
Python packages, which is the whole reason upstream ships a container.

The build that does work, `2.13.3.0.1907+a64e62ea3.dev`, is **not on the public index**. It was
already present in a pre-existing environment on this machine, and the project environment was
built by cloning that environment rather than by resolving it from a requirements file. Anyone
reproducing this on a different host should expect to need the container instead.

### 2.4 `posix_spawn failed: No such file or directory`

Not a missing file in any obvious sense: `torch-neuronx` shells out to `neuronx-cc`, and that
binary lives in the environment's own `bin/`. Running with a hand-set `PATH` that omitted it
produced this error at the first device op. Note also that `NEURON_CC_FLAGS=--cache_dir=...` is
rejected by this compiler version (`NCC_EARG002`); leave it unset.

## 3. `torch.compile` needs `dynamic=False`, and fails loudly elsewhere

With the default dynamic-shape behaviour, the second distinct shape makes dynamo recompile with
symbolic dimensions and hand the Neuron compiler `f16[?,?]`, which it rejects:

```text
[NCC_EMOD025] Dynamic shape is not supported: instruction 'parameter' has shape 'f16[?,?]'.
```

The failure does **not** surface on the arm that caused it. It poisons the process, and the next
*device tensor allocation* raises -- in our first sweep the traceback pointed at `torch.randn` for
an unrelated shape, several measurements later. `experiments/trn2_device/torch_baseline.py` passes
`dynamic=False`, calls `torch._dynamo.reset()` before each compile arm, and runs one shape per
process so that a poisoned interpreter cannot cost us the other bindings.

## 4. The comparison is biased, and it is biased *against* our conclusion

This is the part that survives the package problem, and it is why `speedup` stays null in
`g5_timing.csv` even now.

The two numbers are not measured the same way:

| quantity | measured by | includes host dispatch? |
| --- | --- | --- |
| `kernel_ms` in `g5_timing.csv` | `nrtpy`, timing the NEFF on the device | **no** |
| `torch_baseline.csv` latencies | host `perf_counter` + `torch_neuronx.synchronize()` | **yes** |

Dividing one by the other would credit us with exactly the overhead we excluded from our own side
and left in theirs. So the two live in separate files and no ratio is written into
`g5_timing.csv`.

For the comparison we *do* draw, the direction of the bias is what makes it safe. Our number
excludes dispatch (favouring us); the torch number includes it (disfavouring torch); and torch is
still far faster. A bias that runs against the conclusion cannot have produced it. That argument
would collapse if the gap were a few tens of percent -- dispatch is a real cost at these sizes --
but it does not collapse at the observed margin.

What we are **not** entitled to say from these numbers is anything about how NOMAD's kernel would
place if it were tuned. It is not tuned; Sec.5.3 already says it is written to be checkable rather
than fast, and this measurement is evidence for that sentence, not against it.

## 5. Reproducing

```text
# one shape per process; see §3
for s in M128-K1024-N3072 M1000-K1000-N3000 M1-K64-N64; do
  PATH=.conda/nomad-trn-torch/bin:/opt/aws/neuron/bin:$PATH \
  LD_LIBRARY_PATH=/opt/aws/neuron/lib TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  .conda/nomad-trn-torch/bin/python experiments/trn2_device/torch_baseline.py --shapes "$s"
done
```

The environment that can *lower* NKI (`.conda/nomad-nki`, nki 0.8.0, torch 2.15) and the
environment that can run `torch-neuronx` (torch 2.13) cannot be the same interpreter, because the
only loadable `torch-neuronx` build pins torch 2.13. That is why this is a separate script from
`run_device_gates.py` rather than another arm inside it.
