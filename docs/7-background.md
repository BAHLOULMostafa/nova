# 7. Background

Why Nova exists, how it relates to CUDA and other tools, and what is in the repository.

## Why we built it
Fast code for graphics cards (GPUs) is usually hard to write:

- **Writing it by hand (CUDA) is slow and risky.** A small mistake, such as reading past the end of an array or two threads writing to the same place, gives wrong results or a crash, often without a clear error.
- **Simple code is slow.** Written step by step, as in NumPy, each step reads and writes the whole array again. Merging the steps by hand makes the code fast, but hard to read and change.
- **The fastest settings depend on the machine.** Block sizes and the choice of what to merge differ from one computer and one array size to another.

Nova was built to remove these three problems:

1. **You write short, simple steps**, each saying how to calculate one value.
2. **Nova checks them before they run**: no reading outside an array, no two threads writing to the same place, no mixed number types.
3. **Nova makes them fast**: it merges the steps and times many versions on your own computer, for the CPU and for NVIDIA GPUs.

It is meant for work that repeats the same calculation over large arrays, such as:
- **images**: preparing photos for AI models, filters, edge detection
- **AI**: operations such as softmax, layer normalization and linear layers inside PyTorch. In the future this could help to train AI models and to run them (prediction); see [what is measured and what is missing](6-speed.md#what-nova-could-do-for-ai-and-llm-training)
- **maps and terrain (geospatial)**: slope and hillshade from elevation data

Nova is not meant to replace Python, NumPy or PyTorch. It does the heavy calculation, and Python does everything else.

**How to use it:** see the [documentation](README.md).

**Status:** experimental. The CPU mode is tested. The CUDA kernels have run correctly on four real GPUs (Quadro T2000, Quadro RTX 3000, RTX 4090 and A100).

```
kernel to_float(a: Gpu[u8, H, W], out: mut Gpu[f32, H, W]) {
    out[y, x] = f32(a[y, x]) / 255.0
}
kernel blur_x(a: Gpu[f32, H, W], out: mut Gpu[f32, H, W]) {
    out[y, x] = (sum(k in -2..3) a.edge[y, x + k]) * 0.2
}
pipeline soften(img: Gpu[u8, H, W], out: mut Gpu[f32, H, W]) {
    let t: Gpu[f32, H, W]
    to_float(img, t)
    blur_x(t, out)
}
```

## Is Nova better than CUDA?

Not in general. Nova turns short, simple code into GPU code that beat straightforward hand-written CUDA in image tests, and beat cuBLAS 12.0 at 7 of 11 matrix sizes on a Quadro T2000.
It can't beat CUDA itself, because Nova's GPU code runs on the same NVIDIA system. An expert with enough time could write CUDA code that is as fast as Nova's, or faster.

- **Where Nova is better:** you write a few simple lines, and Nova creates and tests many fast versions. It also checks for out-of-range indexes and data races before running.
- **Where CUDA is better:** it can do much more, because Nova only does array calculations. CUDA is also proven on many GPUs, while Nova is experimental and has been tested on four.
- The hand-written image code didn't use all the expert tricks that Nova uses, so that comparison is a bit easy for Nova. The numbers are in [6. Speed](6-speed.md#gpu-speed).

## Why it is used from Python

Nova does the heavy calculation. Python loads the data, starts Nova and uses the result.
The calculation itself runs as compiled machine code, so Python adds only a small fixed cost to each call.
NumPy (C), PyTorch (C++ and CUDA), OpenCV (C++) and Polars (Rust) follow the same idea.

The main difference is that those libraries mostly offer functions compiled in advance, and a chain of NumPy operations
normally runs one step at a time. Nova compiles *your* code, so it can merge the steps.

Python is optional when running a program: `nova.py emit` prints plain C that other languages can call.
The compiler itself is written in Python.

## Related tools

Nova's ideas are not new, and these projects are far more mature:

| Tool | What it is |
|---|---|
| Numba | Compiles Python functions |
| JAX, `torch.compile` | Merge and compile AI operations for CPU and GPU |
| Taichi | A parallel language inside Python, for CPU and GPU |
| Triton | GPU code in a Python style |
| Halide, Futhark, Mojo | Separate languages for fast array or GPU code |

Nova's focus is small, simple code that is checked for data races and out-of-range indexes before it runs.
Its speed has been compared with Numba, JAX, Taichi and Triton (see [6. Speed](6-speed.md)), but not with `torch.compile`, Halide, Futhark or Mojo.

## Files

| File | Purpose |
|---|---|
| `nova.py` | The compiler, tuner and command line |
| `matmul_gen.py` | The matrix multiplication engine |
| `gpu_kernels.py` | Generates the fast GPU code |
| `gpu_matmul.py` | The matrix multiplication engine for GPUs |
| `nova_gpu.py` | Runs pipelines on an NVIDIA GPU through the driver, without the CUDA toolkit |
| `nova_tiles.py` | Runs pipelines part by part, for data larger than memory, and finds out how far each result looks |
| `examples/` | Example programs by topic (see [`examples/README.md`](../examples/README.md)), including one that is rejected |
| `docs/` | How to use the language |
| `website/` | The project website (published with GitHub Pages by `.github/workflows/pages.yml`); its pictures come from `examples/gallery.py`, its documentation pages from `docs/` (`website/build_docs.py`), its speed chart from `paper/results/` |
| `tests/` | Automatic checks |
| `bench/` | Speed comparisons |
| `nova_emulate.h` | Runs the generated CUDA code on a CPU, for testing only |
| `pyproject.toml` | The package description, for `pip install` (it adds the `nova` command) |
| `paper/` | The article, its LaTeX source and the raw benchmark results (CC BY 4.0, see [`paper/README.md`](../paper/README.md)) |
| `nova_include/` | Two small headers the GPU code is compiled with, instead of the CUDA toolkit's |
| `.github/workflows/release.yml` | Builds, checks and publishes a release when a version tag is pushed |
| `.github/workflows/tests.yml` | Runs the CPU tests on every push |
| `LICENSE-THIRD-PARTY.md` | Third-party code, data and tools, and their licenses |
| `CHANGELOG.md` | What each version contains |
