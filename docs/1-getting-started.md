# 1. Getting started

## What you need
- Linux, Python 3 with NumPy, and GCC. This is enough for the CPU.
- For an NVIDIA GPU: its driver and `clang` (versions 18 and 21 were tested). The CUDA toolkit is **not** needed.

## Install
Install the package with pip. This adds `import nova` and the `nova` command.

**From the release:** on the [release page](https://github.com/BAHLOULMostafa/nova/releases/tag/v1.0.0), under "Assets", download
`nova_arrays-1.0.0-py3-none-any.whl`, then:

```
python3 -m venv nova-env && source nova-env/bin/activate     # optional: a separate environment
pip install nova_arrays-1.0.0-py3-none-any.whl
nova --version
```

Or in one step: `pip install https://github.com/BAHLOULMostafa/nova/releases/download/v1.0.0/nova_arrays-1.0.0-py3-none-any.whl`.
Once version 1.0.0 is on PyPI: `pip install nova-arrays`.

To get the examples, benchmarks and tests too, take the source code and install it in place:

```
git clone https://github.com/BAHLOULMostafa/nova.git
cd nova
pip install -e .
```

Without installing, work in the Nova folder, or add the folder to Python's path:

```python
import sys; sys.path.insert(0, "/path/to/nova")
```

## Your first program
Create a file `first.nova`:

```nova
// Make an image brighter, then keep the values between 0 and 1.
kernel brighter(a: Gpu[f32, H, W], k: f32, out: mut Gpu[f32, H, W]) {
    out[y, x] = min(a[y, x] * k, 1.0)
}
pipeline brighten(img: Gpu[f32, H, W], k: f32, out: mut Gpu[f32, H, W]) {
    brighter(img, k, out)
}
```

- A **kernel** is one step: it says how to calculate **one** value of the result. Nova runs it for every position.
- A **pipeline** connects kernels. You call pipelines from Python.
- `H` and `W` are sizes. Nova learns them from the arrays you pass.
- `mut` marks an output.

Check it:

    python3 nova.py check first.nova

## Run it from Python

```python
import numpy as np, nova

brighten = nova.load("first.nova")["brighten"]
img = np.random.rand(480, 640).astype(np.float32)
out = np.zeros_like(img)
brighten(img, 1.5, out)          # the result is written into out
```

The first call compiles the program, which takes a few seconds. Compiled code is kept in a cache, so later runs start quickly.

## Run it on the GPU

```python
import nova_gpu
gpu = nova_gpu.Gpu()
fast = nova_gpu.GpuPipeline(gpu, nova.load("first.nova")["brighten"].P)
fast(img, 1.5, out)              # copies to the GPU, calculates, copies back
```

The `Gpu` in `Gpu[f32, H, W]` doesn't force the GPU: the same program also runs on the CPU, as above.

Next: [2. The language](2-language.md)
