# 3. Using Nova from Python

## On the CPU

```python
import nova
prog = nova.load("examples/image.nova")      # checks the whole file
edges = prog["edges"]                        # one pipeline
edges(rgb, out)                              # NumPy arrays; outputs are arguments too
```

- Arrays must be NumPy arrays with the exact element type (`np.float32` for `f32`, `np.uint8` for `u8`, ...) and stored in one piece (`np.ascontiguousarray`).
- Single values (such as `k: f32`) are passed as Python numbers.
- A wrong type or shape raises a `TypeError` before anything runs.

## Tuning: find the fastest version
Nova can try many versions (which steps to merge, number of threads, row bands) and keep the fastest for your sizes:

```python
edges.tune(rgb, out)        # takes some seconds
edges(rgb, out)             # now uses the fastest version
```

From the command line: `python3 nova.py tune examples/image.nova edges H=1080 W=1920`

To tune only once, keep the result for later runs of your program:

```python
edges.tune(rgb, out, save=True)     # the first time: tunes and saves. Later: reads the result, without timing anything
```

- A result is used only for the same program, the same sizes and the same computer (or GPU). If one of them changes, Nova tunes again.
- `save="new"` tunes again and replaces the result, for example when the computer was busy the first time.
- `nova.py tune ... --save` saves it from the command line, for the CPU.
- Results are small JSON files (`*.tune.json`) in the cache folder: `~/.cache/nova`, or the folder in `NOVA_CACHE`. You can delete them at any time.

## On an NVIDIA GPU

```python
import nova_gpu
gpu = nova_gpu.Gpu()                                     # one per program is enough
fast = nova_gpu.GpuPipeline(gpu, prog["edges"].P)
fast.tune(rgb, out)                                      # optional
fast(rgb, out)                                           # copies in, calculates, copies out
```

Copies are slow. To keep the data on the GPU between calls, use `bind`:

```python
with fast.bind(rgb, out) as b:
    b.upload()              # copy the inputs once
    for _ in range(100):
        b.run()             # only the calculation
    b.download()            # copy the outputs back into out
```

If you change `rgb` in Python, call `b.upload()` again.

### Faster copies
Copying often takes much longer than the calculation. Two things help, best first:

1. **Copy once.** Put several steps in one pipeline, or use `bind` as above.
2. **Use arrays from `gpu.array`.** They are normal NumPy arrays, in memory that the GPU reads and writes directly ("pinned" memory):

```python
gpu = nova_gpu.Gpu()
fast = nova_gpu.GpuPipeline(gpu, edges.P)
rgb = gpu.array((3, 1080, 1920))         # float32 zeros; another type: gpu.array(shape, "u2")
out = gpu.array((1080, 1920))
rgb[:] = my_image                        # fill it like any array
fast(rgb, out)
```

Time for one call, copies included, 4096 x 4096 cells, Quadro T2000, median of 21 calls in ms (2026-12-31, with a browser open):

| Work | New output arrays | Normal arrays, used again | `gpu.array`, used again | Calculation only |
|---|---|---|---|---|
| Slope and hillshade | 41.1 | 27.9 | **21.2** | 1.2 |
| TRI | 24.2 | 19.2 | **14.3** | 0.8 |
| NDVI | 25.5 | 19.4 | **14.4** | 0.8 |

- The time to make these arrays and to fill them is not included. **Make them once and use them many times**; for a single call they don't help.
- The computer can't move this memory to disk, so don't use most of your memory for it.

## Data larger than memory
`by_tiles` runs a pipeline part by part. It takes the same arguments as a call, but they can be memory-mapped files or GeoTIFF files:

```python
import nova
from nova_tiles import Raster                            # needs GDAL for Python (python3-gdal)
tri = nova.load("examples/geo.nova")["tri_map"]
with Raster("dem.tif") as z, Raster.create("tri.tif", like=z) as out:
    tri.by_tiles(z, out)
```

- **You don't set an overlap.** Nova reads from the program how far each result looks, and the parts overlap by that much.
- **The result is the same as in one piece.** Only sums of decimals that are put together from several parts can differ in the last digits.
- **Statistics by zone and histograms** (`+=`, `max=`, `min=`) are put together from the parts.
- **Nova refuses what can't be cut**, and says why: for example a step that uses the row number `y` as a value, or one that reads `a.edge[2*y, x]`. Sums over a whole row need whole rows.
- `memory=2**30` says about how many bytes the parts may use (1 GB if you don't say). `tile={"H": 1024, "W": 1024}` sets the parts yourself.
- Any object works that has a `shape` and a `dtype`, and gives and takes NumPy arrays for `a[y0:y1, x0:x1]`, such as `np.load("z.npy", mmap_mode="r")`.
- It also works on a `GpuPipeline`, for data larger than the GPU's memory.
- An input and an output may not be the same file.

## With PyTorch tensors
A `GpuPipeline` also accepts float32 PyTorch tensors that are already on the GPU. Nothing is copied, and the call only starts the work, like PyTorch's own operations:

```python
import torch
soft = nova_gpu.GpuPipeline(gpu, nova.load("examples/ai.nova")["softmax"].P)
x = torch.randn(4096, 768, device="cuda")
y = torch.empty_like(x)
soft(x, y)
```

Tensors must be stored in one piece (`.contiguous()`), and an output may not share memory with an input.
For training, `examples/torch_softmax.py`, `examples/torch_layer_norm.py` and `examples/torch_linear.py` show how to give a pipeline gradients.

## The command line

| Command | What it does |
|---|---|
| `python3 nova.py check FILE` | Checks a program and explains every error |
| `python3 nova.py emit FILE` | Prints the C code (add `-t cuda` for GPU code) |
| `python3 nova.py tune FILE PIPELINE N=...` | Finds the fastest CPU version for these sizes. `--save` keeps it for `tune(..., save=True)` |

The C code from `emit` can be called from other languages too.

## Where compiled code is kept
In a cache folder, `~/.cache/nova`. Set `NOVA_CACHE=/some/folder` to choose another, for example on a disk with more space. The folder must be yours: Nova runs the code in it, so it refuses a folder that other users can change.

Next: [4. Safety checks and errors](4-safety.md)
