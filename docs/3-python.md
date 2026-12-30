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
| `python3 nova.py tune FILE PIPELINE N=...` | Finds the fastest CPU version for these sizes |

The C code from `emit` can be called from other languages too.

## Where compiled code is kept
In a cache folder, `~/.cache/nova`. Set `NOVA_CACHE=/some/folder` to choose another, for example on a disk with more space. The folder must be yours: Nova runs the code in it, so it refuses a folder that other users can change.

Next: [4. Safety checks and errors](4-safety.md)
