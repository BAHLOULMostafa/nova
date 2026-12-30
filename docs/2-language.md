# 2. The language

A Nova file has **kernels** (single steps) and **pipelines** (chains of steps). Comments start with `//`.

## Types

| Type | Meaning |
|---|---|
| `f32`, `f64` | Decimal numbers, 32 or 64 bits |
| `i32` | Whole numbers, 32 bits |
| `u8` | Whole numbers from 0 to 255, for example image pixels. Convert them before doing arithmetic |
| `i16`, `u16` | Whole numbers, 16 bits: -32768 to 32767, or 0 to 65535 (for example elevation or sensor data). Storage only, like `u8` |
| `f16`, `bf16` | Decimal numbers, 16 bits (half precision and "brain float", as used in AI). Storage only: convert with `f32(...)` to calculate, and back with `f16(...)` |
| `Gpu[f32, H, W]` | An array in GPU memory: element type, then 1 to 3 sizes |
| `Cpu[u8, H, W]` | An array in normal memory. Only pipelines can use it, with `upload` and `download` |
| `mut Gpu[...]` | An array that is written. Arrays without `mut` are read-only |

A size is a name (`N`, `H`, `W`, ...) or a fixed number (`Gpu[f32, 3, H, W]`). All arrays that use the same name must have the same size there.

## Kernels
A kernel writes one or more outputs. The names on the left (`y`, `x` below) are its **positions**: Nova runs the kernel once for every position.

```nova
kernel scale(a: Gpu[f32, H, W], k: f32, out: mut Gpu[f32, H, W]) {
    out[y, x] = a[y, x] * k
}
```

- Use `let` for a helper value: `let d = a[y, x] - 0.5`.
- A kernel can write several outputs, but all with the same positions in the same order:

```nova
kernel split(a: Gpu[f32, N], low: mut Gpu[f32, N], high: mut Gpu[f32, N]) {
    let v = a[i]
    low[i] = min(v, 0.0)
    high[i] = max(v, 0.0)
}
```

- You can read other positions, such as `a[y, x + 1]`, as long as Nova can prove that the position is inside the array (see below).
- Positions and sizes are `i32` values, so `f32(x)` or `f32(W)` can be used in a calculation.

## Expressions

| Kind | Examples |
|---|---|
| Arithmetic | `a + b`, `a - b`, `a * b`, `a / b`, `i % 2`, `-a` |
| Comparisons and logic | `a < b`, `a == b`, `a != b`, `p && q`, `p \|\| q`, `!p` |
| Choice | `if a[i] > 0.0 { a[i] } else { 0.0 }` |
| Functions | `min(a, b)`, `max(a, b)`, `abs(a)`, `sqrt(a)`, `exp(a)`, `log(a)`, `sin(a)`, `cos(a)`, `atan2(y, x)`, `floor(a)`, `pow(a, b)` |
| Conversions | `f32(v)`, `f64(v)`, `i32(v)`, `u8(v)`, `i16(v)`, `u16(v)`, `f16(v)`, `bf16(v)`. Whole-number results are kept inside their range, NaN gives 0, and decimals are cut toward 0. Decimal results round to the nearest value (ties to even), exactly like NumPy and PyTorch |

Rules that prevent mistakes:
- Numbers of different types are never mixed silently: write `f32(n) * 0.5`, not `n * 0.5`, when `n` is an `i32`.
- Whole numbers can only be divided by a positive constant, such as `i / 2`. This rules out division by zero.

## Sums, maximums and minimums
`sum(k in A..B) expr` adds the values for `k = A, A+1, ..., B-1`. `max(k in A..B)` and `min(k in A..B)` work the same way.

```nova
kernel totals(x: Gpu[f32, N, K], s: mut Gpu[f32, N], top: mut Gpu[f32, N]) {
    s[i] = sum(k in 0..K) x[i, k]
    top[i] = max(k in 0..K) x[i, k]
}
```

- The start is a number. The end is a number or a size, and then the start must be 0.
- A long sum (over a whole row, for example) is calculated once for every result. Put it in its own kernel and use the result in the next one, as softmax does in `examples/ai.nova`.

## Borders: `.edge`
Near the border, a neighbour such as `a[y, x + 1]` can be outside the array. Nova refuses it. Write `a.edge[...]` to use the nearest value inside the array:

```nova
kernel blur(a: Gpu[f32, H, W], out: mut Gpu[f32, H, W]) {
    out[y, x] = (sum(k in -2..3) a.edge[y, x + k]) * 0.2
}
```

## Adding to calculated places: `+=`, `max=`, `min=`
Some work writes to a place that is calculated from the data: a point cloud turned into a raster, statistics by zone, a histogram.
Write `out[r, c] += v`, `out[r, c] max= v` or `out[r, c] min= v`:

```nova
// The highest point and the number of points in each cell of a grid
kernel grid(p: Gpu[f32, N, 3], cell: f32, top: mut Gpu[f32, H, W], n: mut Gpu[i32, H, W]) {
    let r = i32(floor(-p[i, 1] / cell))
    let c = i32(floor(p[i, 0] / cell))
    top[r, c] max= p[i, 2]
    n[r, c] += 1
}
```

- Nova runs such a kernel once for every position of the arrays it reads at plain positions: here once for every `i` of `p`.
- Many threads may add to the same place at once. Nova makes this safe: on the CPU each thread adds to its own copy (or uses atomic operations, if the copies would be large), and on the GPU it uses atomic operations.
- The outputs start at 0 for `+=`, at minus infinity for `max=` and at plus infinity for `min=`.
- **A place outside the array is skipped.** Points outside the grid are simply left out. To leave out other values, send them outside on purpose: `ground[if i32(cls[i]) == 2 { r } else { -1 }, c] min= p[i, 2]`.
- `max=` and `min=` never choose NaN, and `-0` counts as smaller than `+0`, so the result does not depend on the order. Sums of whole numbers are exact. Sums of decimals are rounded in an order that depends on the threads, like every parallel sum: add `f32` values into an `f64` output when that matters.
- The outputs must be `f32`, `f64` or `i32`. A kernel with `+=`, `max=` or `min=` can't also write its own positions with `=`, and can't read the arrays it adds to: read them in the next kernel.

See `examples/lidar.nova` (rasters from LiDAR points) and `examples/zonal.nova` (statistics by zone, histograms).

## Pipelines
A pipeline lists the steps in order. Temporary arrays are declared with `let name: type`.

```nova
kernel blur_x(a: Gpu[f32, H, W], out: mut Gpu[f32, H, W]) {
    out[y, x] = (sum(k in -2..3) a.edge[y, x + k]) * 0.2
}
kernel blur_y(a: Gpu[f32, H, W], out: mut Gpu[f32, H, W]) {
    out[y, x] = (sum(k in -2..3) a.edge[y + k, x]) * 0.2
}
pipeline blur(img: Gpu[f32, H, W], out: mut Gpu[f32, H, W]) {
    let t: Gpu[f32, H, W]
    blur_x(img, t)
    blur_y(t, out)
}
```

- Every temporary must be written before it is read, and every array is written only once.
- Nova decides by itself which temporaries really need memory. It merges the other steps, and tries many versions when you tune.

## CPU arrays: `upload` and `download`
When a pipeline takes `Cpu[...]` arrays, it copies them itself:

```nova
kernel to_float(a: Gpu[u8, H, W], out: mut Gpu[f32, H, W]) {
    out[y, x] = f32(a[y, x]) / 255.0
}
pipeline prepare(img: Cpu[u8, H, W], result: mut Cpu[f32, H, W]) {
    let g = upload(img)
    let f: Gpu[f32, H, W]
    to_float(g, f)
    download(f, result)
}
```

Most programs don't need this: from Python, `GpuPipeline` already copies NumPy arrays (see [3. Using Nova from Python](3-python.md)).

## 16-bit numbers
Read and write 16 bits, calculate in 32 bits. This halves the memory traffic, which is often the limit on a GPU:

```
kernel scale(a: Gpu[f16, N], out: mut Gpu[f16, N]) {
    out[i] = f16(f32(a[i]) * 0.5)
}
```

From Python, pass NumPy `float16` arrays, `ml_dtypes.bfloat16` arrays, or PyTorch `float16`/`bfloat16` tensors.

## Limits of this prototype
- Arrays have at most 3 dimensions.
- No loops written by hand and no functions of your own. A computed position can only be added to (`out[h[i]] += ...`, `max=`, `min=`), not overwritten with `=`.
- Loops have a fixed length (`sum(k in 0..K)`), not one read from the data.
- 16-bit numbers are for storage: no arithmetic, comparison or sum directly on them, no 16-bit literals (write `f16(1.0)`) and no 16-bit single values. NumPy needs the `ml_dtypes` package for `bf16` arrays.

Next: [3. Using Nova from Python](3-python.md)
