# 4. Safety checks and errors

Nova checks a program before it runs, so whole groups of bugs can't happen. Every error names the line and usually suggests a fix:

    python3 nova.py check examples/unsafe.nova

## What Nova refuses

| Mistake | Example | Fix |
|---|---|---|
| Reading outside an array | `out[i] = a[i + 1]` | `a.edge[i + 1]`, or make the output smaller |
| Two positions writing the same place (data race) | `out[0] = a[i]` | Write `out[i]`: every position writes its own place |
| Reading an output while other positions write it | `out[i] = out[i + 1]` | Use two kernels with a temporary |
| Mixing number types | `out[i] = a[i] + i` | `a[i] + f32(i)` |
| Dividing a whole number by a value that could be 0 | `i / n` | Divide by a positive constant, or convert to `f32` first |
| Arrays of different sizes | `two(x, y, o)` with `x: [N]`, `y: [M]` | Use the same size name |
| A temporary read before it is written, or written twice | | Change the order of the steps |
| A CPU array in a kernel | `kernel k(a: Cpu[...], ...)` | Take `Gpu[...]`, and use `upload` in the pipeline |

## What Nova does not check
- Whole numbers that grow too large wrap around (`i32` overflow).
- Rounding of decimal numbers: `f32` has about 7 correct digits. Use `f64` when you need more.
- When you call the C code from `nova.py emit` yourself, you must pass buffers of the right size. From Python, every call is checked.

Next: [5. Examples](5-examples.md)
