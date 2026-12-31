"""Runs Nova pipelines on an NVIDIA GPU through the driver library (libcuda.so.1). The CUDA toolkit is not needed, only clang.

    import nova, nova_gpu
    gpu = nova_gpu.Gpu()
    edges = nova_gpu.GpuPipeline(gpu, nova.load("examples/image.nova")["edges"].P)
    edges.tune(rgb, out)                         # optional: find the fastest version for this size
    edges(rgb, out)                              # copy in, calculate, copy out
    with edges.bind(rgb, out) as b:              # or keep the arrays on the GPU
        b.upload(); b.run(); b.run(); b.download()
    softmax(x, y)                                # x and y may also be PyTorch tensors on the GPU: no copies, and no waiting, as in PyTorch

If cuBLAS is already installed, tune() also tries it for matrix multiplications. Gpu(cublas=False) turns that off.

exp, log, sin, cos and pow are Nova's own versions (nova_include/math_stub.h), so NVIDIA's math library is not needed.
"""
import concurrent.futures, ctypes, functools, hashlib, json, os, shutil, statistics, subprocess, sys, tempfile, time, weakref
import gpu_kernels, nova
STUBS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nova_include")
U64, PTR = ctypes.c_uint64, ctypes.c_void_p
BLOCKS = {1: [(64, 1, 1), (128, 1, 1), (256, 1, 1), (512, 1, 1)],
          2: [(32, 8, 1), (128, 2, 1), (64, 4, 1), (16, 16, 1), (256, 1, 1), (32, 32, 1), (8, 8, 1)]}
BLOCKS[3] = BLOCKS[2]

# Without a CUDA toolkit, newer clang versions (seen with 21) start from an old PTX version that has no __shfl_xor_sync.
# This asks for PTX 6.0 or newer; clang still raises it by itself when the GPU needs more.
PTX_FEATURE = "--cuda-feature=+ptx60"

class GpuError(RuntimeError): pass

def compile_ptx(code, arch):
    """CUDA source -> PTX text, using clang and the small stub headers in tests/."""
    stubs = {out: open(os.path.join(STUBS, src)).read() for out, src in (("cuda_runtime.h", "cuda_stub.h"), ("math.h", "math_stub.h"))}
    cmd = ["clang++", "-x", "cuda", "--cuda-device-only", f"--cuda-gpu-arch={arch}", "-nocudainc", "-nocudalib", "-Wno-unknown-cuda-version", PTX_FEATURE, "-O3", "-S"]
    path = os.path.join(nova.cache_dir(), hashlib.sha256("\0".join([*cmd, code, *stubs.values()]).encode()).hexdigest()[:24] + ".ptx")
    if not os.path.exists(path):
        if not shutil.which("clang++"): raise GpuError("clang++ is needed to compile GPU code")
        with tempfile.TemporaryDirectory() as tmp:
            for n, text in {**stubs, "k.cu": code}.items():
                with open(os.path.join(tmp, n), "w") as f: f.write(text)
            r = subprocess.run([*cmd, "-I", tmp, tmp + "/k.cu", "-o", tmp + "/k.ptx"], capture_output=True, text=True)
            if r.returncode: raise GpuError("clang could not compile the GPU code:\n" + r.stderr[:3000])
            shutil.copy(tmp + "/k.ptx", f"{path}.{os.getpid()}"); os.replace(f"{path}.{os.getpid()}", path)
    with open(path) as f: return f.read()

def source(P, cfg, wide=False):
    """Returns the code, the launches (name, work, block, argument names, is the block fixed) and whether the code uses 32-bit indexes."""
    if cfg.get("simple"):
        l = []; code = nova.emit_cuda(P, cfg["plan"], head=False, launches=l); narrow = False
        l = [(n, lambda num, w=w: tuple(map(num, w)), b, a, False) for n, w, b, a in l]
    else:
        r = gpu_kernels.emit(P, cfg, wide)
        if r is None: raise GpuError(f"this version doesn't fit the program: {cfg}")
        code, l, narrow = r
    return nova.CUDA_HEAD + nova.HELPERS + 'extern "C" {\n' + code + "\n}\n", l, narrow and not wide
def precompile(gpu, jobs, workers=4):
    """Compile many (pipeline, config) pairs at the same time. GpuPipeline then finds them in the cache."""
    codes = set()
    for P, cfg in jobs:
        try: codes.add(source(P, cfg)[0])
        except nova.TooBig: pass
    with concurrent.futures.ThreadPoolExecutor(min(workers, os.cpu_count() or 1)) as ex: list(ex.map(lambda c: compile_ptx(c, gpu.arch), codes))

class Cublas:
    """NVIDIA's matrix library. It is optional and never installed by Nova. It works in the same GPU context and queue as Nova's kernels."""
    def __init__(self, gpu, lib):
        self.lib, self.h = lib, PTR(); v = ctypes.c_int(); self.gpu = gpu
        self.check(lib.cublasCreate_v2(ctypes.byref(self.h))); self.check(lib.cublasGetVersion_v2(self.h, ctypes.byref(v))); self.version = v.value
        self.keep = {"cublas_f32": (lib.cublasSgemm_v2, ctypes.c_float(1), ctypes.c_float(0)), "cublas_f64": (lib.cublasDgemm_v2, ctypes.c_double(1), ctypes.c_double(0))}
    def check(self, rc):
        if rc: raise GpuError(f"cuBLAS failed with status {rc}")
    def function(self, name): return functools.partial(self.prepare, *self.keep[name])
    def prepare(self, gemm, one, zero, args):
        """Like Gpu.prepare. cuBLAS stores matrices by column, so it calculates the same thing with a and b swapped."""
        n, k, m, a, b, c = args; I, r = ctypes.c_int, ctypes.byref; n, k, m = I(n.value), I(k.value), I(m.value)
        go = functools.partial(gemm, self.h, I(0), I(0), m, n, k, r(one), b, m, a, k, r(zero), c, m)
        def start():
            rc = go()
            if rc: self.check(rc)
        return start

def free_pinned(lib, ctx, p):
    """Runs whenever Python drops the array, in any thread, so it leaves that thread's current context as it was."""
    if lib.cuCtxPushCurrent_v2(ctx): return
    lib.cuMemFreeHost(PTR(p)); lib.cuCtxPopCurrent_v2(ctypes.byref(PTR()))

class Gpu:
    """One GPU: memory, compiled modules and kernel launches."""
    def __init__(self, device=0, cublas=True):
        self.want_cublas, self.device = cublas, device; self.stream = PTR()       # stream: the queue for new work, normally the default one
        try: self.lib = ctypes.CDLL("libcuda.so.1")
        except OSError as e: raise GpuError(f"the NVIDIA driver library was not found: {e}")
        self.call("cuInit", ctypes.c_uint(0))
        dev, v, name = ctypes.c_int(), ctypes.c_int(), ctypes.create_string_buffer(100)
        self.call("cuDeviceGet", ctypes.byref(dev), ctypes.c_int(device))
        self.call("cuDeviceGetName", name, ctypes.c_int(100), dev); self.name = name.value.decode()
        def attr(k): self.call("cuDeviceGetAttribute", ctypes.byref(v), ctypes.c_int(k), dev); return v.value
        self.arch = f"sm_{attr(75)}{attr(76)}"           # compute capability, major and minor
        self.time_limit = bool(attr(17))                 # the display driver may stop kernels that run for seconds
        # The device's main context is the one that PyTorch, JAX and others use too, so their arrays can be used directly.
        flags, active = ctypes.c_uint(), ctypes.c_int(); self.ctx = PTR(); self.call("cuDevicePrimaryCtxGetState", dev, ctypes.byref(flags), ctypes.byref(active))
        if not active.value: self.call("cuDevicePrimaryCtxSetFlags_v2", dev, ctypes.c_uint(1))       # 1: wait actively, for accurate times
        self.call("cuDevicePrimaryCtxRetain", ctypes.byref(self.ctx), dev); self.call("cuCtxSetCurrent", self.ctx)
    def call(self, fn, *args):
        rc = getattr(self.lib, fn)(*args)
        if rc:
            s = ctypes.c_char_p(); self.lib.cuGetErrorName(rc, ctypes.byref(s))
            raise GpuError(f"{fn} failed: {s.value.decode() if s.value else rc}")
    @functools.cached_property
    def cublas(self):
        """The cuBLAS library, or None if it is not installed or doesn't work with this driver. Loaded on first use."""
        for name in ("libcublas.so.12", "libcublas.so.13", "libcublas.so.11") if self.want_cublas else ():
            try: return Cublas(self, ctypes.CDLL(name))
            except (OSError, AttributeError, GpuError): pass
    def alloc(self, size): p = U64(); self.call("cuMemAlloc_v2", ctypes.byref(p), ctypes.c_size_t(size)); return p.value
    def free(self, p): self.call("cuMemFree_v2", U64(p))
    def array(self, shape, dtype="f4"):
        """A NumPy array of zeros in memory that the GPU reads and writes directly (pinned memory). Use it like any other array; copies to and from the GPU are faster.
        Making one is slow, so make it once and use it many times. The computer can't move this memory to disk, so don't take most of it. It is freed with its last view."""
        import numpy as np
        dt = np.dtype(dtype); shape = tuple(shape) if hasattr(shape, "__iter__") else (shape,); size = dt.itemsize
        for n in shape: size *= int(n)
        if not shape or min(shape) < 1: raise ValueError(f"every size must be at least 1, not {shape}")
        p = PTR(); self.call("cuCtxSetCurrent", self.ctx); self.call("cuMemHostAlloc", ctypes.byref(p), ctypes.c_size_t(size), ctypes.c_uint(0))
        mem = (ctypes.c_ubyte * size).from_address(p.value); weakref.finalize(mem, free_pinned, self.lib, self.ctx, p.value).atexit = False       # views keep `mem` alive
        a = np.frombuffer(mem, np.uint8).view(dt).reshape(shape); a[...] = 0; return a
    def fill(self, p, byte, size): self.call("cuMemsetD8_v2", U64(p), ctypes.c_ubyte(byte), ctypes.c_size_t(size))
    def upload(self, p, a): self.call("cuMemcpyHtoD_v2", U64(p), PTR(a.ctypes.data), ctypes.c_size_t(a.nbytes))
    def download(self, a, p): self.call("cuMemcpyDtoH_v2", PTR(a.ctypes.data), U64(p), ctypes.c_size_t(a.nbytes))
    def sync(self): self.call("cuCtxSynchronize")
    def use_stream(self, handle):
        """Put new work in this queue (a CUDA stream), 0 for the default one."""
        if (self.stream.value or 0) == handle: return
        self.stream.value = handle or None
        if "cublas" in self.__dict__ and self.cublas: self.cublas.check(self.cublas.lib.cublasSetStream_v2(self.cublas.h, self.stream))
    def module(self, ptx):
        m = PTR(); log = ctypes.create_string_buffer(8192)
        opts = (ctypes.c_int * 2)(5, 6); vals = (PTR * 2)(ctypes.cast(log, PTR), PTR(len(log)))     # error text and its size
        try: self.call("cuModuleLoadDataEx", ctypes.byref(m), ctypes.c_char_p(ptx.encode()), ctypes.c_uint(2), opts, vals)
        except GpuError as e: raise GpuError(f"{e}\n{log.value.decode(errors='replace')}")
        return m
    def unload(self, m): self.call("cuModuleUnload", m)
    def function(self, m, name): f = PTR(); self.call("cuModuleGetFunction", ctypes.byref(f), m, name.encode()); return f
    def max_threads(self, f):
        if callable(f): return 2**31       # a library function, which chooses its own blocks
        v = ctypes.c_int(); self.call("cuFuncGetAttribute", ctypes.byref(v), ctypes.c_int(0), f); return v.value
    def prepare(self, f, work, block, args):
        """Returns a function that starts a kernel on enough blocks to cover `work` = (x, y, z). `args` are ctypes values. It does not wait."""
        if callable(f): return f(args)
        grid = [min((w + b - 1) // b, 65535 if i else 2**31 - 1) for i, (w, b) in enumerate(zip(work, block))]      # the kernels loop over the rest along y and z
        ps = (PTR * len(args))(*[ctypes.addressof(a) for a in args])
        go = functools.partial(self.lib.cuLaunchKernel, f, *map(ctypes.c_uint, (*grid, *block, 0)), self.stream, ps, None)
        def start(keep=args):
            if go(): self.call("cuLaunchKernel", *go.args)       # repeat a failed launch to report the error
        return start
    def launch(self, f, work, block, args): self.prepare(f, work, block, args)()

def current_stream(torch, device):
    """The CUDA queue that PyTorch uses now on this GPU, 0 for the default one."""
    try:
        if torch._C._cuda_getCurrentStream(device)[0] == 0: return 0        # much quicker than the public function below
    except (AttributeError, TypeError): pass
    return torch.cuda.current_stream(device).cuda_stream
TORCH = {"f32": "float32", "f64": "float64", "i32": "int32", "u8": "uint8", "i16": "int16", "u16": "uint16", "f16": "float16", "bf16": "bfloat16"}
def as_json(config): return json.loads(json.dumps({**config, "plan": sorted(config["plan"])}))       # as it comes back from a file: tuples become lists
class GpuPipeline:
    """A pipeline compiled for the GPU. config: see gpu_kernels.py. simple=True uses the plain code of nova.emit_cuda with the given plan."""
    def __init__(self, gpu, P, plan=None, simple=False, config=None):
        self.gpu, self.P, self.block = gpu, P, None; self.mods = {}; self.bound = {}; self.kinds = None; self.last = None
        if config is None:
            if simple or plan is not None: config = dict(plan=nova.default_plan(P) if plan is None else frozenset(plan), **(dict(simple=True) if simple else dict(unroll=4)))
            else: config = gpu_kernels.default(P)
        self.set(config)
    def set(self, config, block=None): self.forget(); self.config, self.plan, self.block = config, frozenset(config["plan"]), block; self.launches, self.fns, self.narrow = self.build(False); self.max_threads = min(map(self.gpu.max_threads, self.fns)); return self
    def build(self, wide):
        code, launches, narrow = source(self.P, self.config, wide); key = hashlib.sha256(code.encode()).digest(); lib = [l[0].startswith("cublas_") for l in launches]
        if any(lib) and not self.gpu.cublas: raise GpuError("this version needs cuBLAS, which is not available")
        if not all(lib) and key not in self.mods: self.mods[key] = self.gpu.module(compile_ptx(code, self.gpu.arch))
        return launches, [self.gpu.cublas.function(l[0]) if c else self.gpu.function(self.mods[key], l[0]) for l, c in zip(launches, lib)], narrow
    def fits(self, block):
        """Large kernels need many registers, and then the GPU cannot run its largest blocks."""
        return block[0] * block[1] * block[2] <= self.max_threads
    def usable(self): return all(l[2][0]*l[2][1]*l[2][2] <= self.gpu.max_threads(f) for l, f in zip(self.launches, self.fns))
    def blocks(self):
        """Block sizes to try. Only plain steps have a choice; None means the built-in size."""
        free = [l for l in self.launches if not l[4]]
        return [b for b in (BLOCKS[1] if all(l[2][1:] == (1, 1) for l in free) else BLOCKS[2]) if self.fits(b)] if free else [None]
    def forget(self):
        """Free the temporaries that calls with GPU tensors keep for the next call."""
        if self.bound: self.gpu.sync()
        self.last = None
        while self.bound: self.bound.popitem()[1].close()
    def close(self):
        self.forget()
        for m in self.mods.values(): self.gpu.unload(m)
        self.mods = {}
    def bind(self, *args, guard=0): return Bound(self, args, guard)
    def on_tensors(self, args, block=None):
        """Run directly on PyTorch tensors that are on this GPU. Like PyTorch, this only starts the work and doesn't wait for it."""
        P, torch, gpu = self.P, sys.modules["torch"], self.gpu
        T = torch.Tensor; same = tuple((a.data_ptr(), a.shape, a.stride(), a.dtype, a.is_neg(), a.requires_grad) if isinstance(a, T) else a for a in args)
        if self.last is not None and self.last[0] == same and block is None:
            # the same arguments as the last call: the checks were done then, so only start the work
            _, b, outs = self.last; stream = current_stream(torch, gpu.device)
            if b.last_stream == stream:
                torch.autograd.graph.increment_version([args[i] for i in outs])
                if not stream: return b.start()
                gpu.use_stream(stream)
                try: return b.start()
                finally: gpu.use_stream(0)
        self.last = None
        if len(args) != len(P.params): raise TypeError(f"{P.name} takes {len(P.params)} arguments")
        if self.kinds is None: self.kinds = [(n, t, None if isinstance(t, str) else getattr(torch, TORCH[t.elem])) for n, t in P.params.items()]
        ptr, ends, outs, shapes = {}, {}, [], []
        for (n, t, dtype), a in zip(self.kinds, args):
            if dtype is None: continue
            if not isinstance(a, torch.Tensor) or not a.is_cuda: raise TypeError(f"'{n}' must be a tensor on the GPU, like the other arrays")
            if a.get_device() != gpu.device: raise TypeError(f"'{n}' is on another GPU")
            if a.dtype != dtype or a.dim() != len(t.dims): raise TypeError(f"'{n}' must be a tensor matching {t}, not {a.dtype} with shape {tuple(a.shape)}")
            if not a.is_contiguous() or a.is_neg(): raise TypeError(f"'{n}' must be contiguous; call .contiguous() first")
            if t.mut:
                if a.requires_grad: raise TypeError(f"'{n}' is an output, so it can't require gradients")
                outs.append((n, a))
            shapes.append(a.shape); p = ptr[n] = a.data_ptr(); ends[n] = p + a.nbytes
        for n, _ in outs:
            p, e = ptr[n], ends[n]
            for m, q in ptr.items():
                if p < ends[m] and q < e and n != m: raise TypeError(f"output '{n}' overlaps '{m}'")
        key = tuple(shapes); b = self.bound.get(key); stream = current_stream(torch, gpu.device)
        if b is None:
            dims = {}; it = iter(shapes)
            for n, t, dtype in self.kinds:
                if dtype is not None: nova.fit_shape(dims, n, t, next(it))
            gpu.call("cuCtxSetCurrent", gpu.ctx)
            if len(self.bound) >= 8: gpu.sync(); self.bound.pop(next(iter(self.bound))).close()       # keep the temporaries of 8 shapes
            b = self.bound[key] = Bound(self, args, 0, dims, ptr); b.last_stream = stream
        elif b.last_stream != stream: gpu.sync(); b.last_stream = stream         # the temporaries may still be in use in another queue
        vals = b.vals
        for (n, t, dtype), a in zip(self.kinds, args):
            if n in vals: vals[n].value = a if dtype is None else ptr[n]
        torch.autograd.graph.increment_version([a for _, a in outs])       # so PyTorch notices if a value that it still needs was overwritten
        if block is None: self.last = (same, b, [i for i, (n, t, d) in enumerate(self.kinds) if d is not None and t.mut])
        if not stream: return b.start(block)
        gpu.use_stream(stream)
        try: b.start(block)
        finally: gpu.use_stream(0)
    def __call__(self, *args, block=None):
        if any(hasattr(a, "is_cuda") for a in args): return self.on_tensors(args, block)
        with self.bind(*args) as b: b.upload(); b.run(block); b.download()
    def by_tiles(self, *args, memory=2**30, tile=None, log=None):
        """Like a call, but part by part, for data larger than the GPU's memory or the computer's: np.memmap arrays or nova_tiles.Raster files. The result is the same; see nova_tiles.py."""
        import nova_tiles; free = ctypes.c_size_t(); self.gpu.call("cuMemGetInfo_v2", ctypes.byref(free), ctypes.byref(ctypes.c_size_t()))
        nova_tiles.by_tiles(self, args, min(memory, 3*0.8*free.value), tile, log)        # only one of the three parts in memory is on the GPU
    def saved_tuning(self, args):
        return nova.Saved(self.P, nova.sizes(self.P, args), source(self.P, gpu_kernels.default(self.P))[0], {"gpu": self.gpu.name, "arch": self.gpu.arch, "cublas": bool(self.gpu.cublas)})
    def use_saved(self, found, todo):
        """Use settings from a file, if they are among the versions the tuner tries. True if so."""
        try: (config, block), seconds = found
        except (ValueError, TypeError): return False
        c = next((c for c in todo if as_json(c) == config), None)
        if c is None: return False
        self.set(c); block = block and tuple(block)
        if not self.usable() or (block and block not in self.blocks()): return False
        self.block, self.time = block, seconds; return True
    def tune(self, *args, log=None, configs=None, save=False):
        """Time many versions on these arguments, check that each gives the same result as the first, and keep the fastest.
        save=True: use the result of an earlier run for this program, these sizes and this GPU; if there is none, tune and save it. save="new": tune again and save."""
        if save and configs: raise ValueError("save works only when the tuner tries all versions, so not together with configs")
        file = self.saved_tuning(args) if save else None; self.from_file = False
        if file and save != "new":
            found = file.read(); before = self.config, self.block
            if found and self.use_saved(found, gpu_kernels.configs(self.P, bool(self.gpu.cublas))): self.from_file, self.tried = True, 0; return self
            self.set(*before)
        import numpy as np
        def copy(a):
            a = a.detach().cpu()
            return a.view(sys.modules["torch"].int16).numpy().view(nova.np_dtype("bf16")) if str(a.dtype) == "torch.bfloat16" else a.numpy()       # NumPy has no bf16 of its own
        args = [np.ascontiguousarray(copy(a)) if hasattr(a, "is_cuda") else a for a in args]       # tensors: tune on a copy
        todo = configs or gpu_kernels.configs(self.P, bool(self.gpu.cublas)); precompile(self.gpu, [(self.P, c) for c in todo]); seen = []; old = {n: a.copy() for (n, t), a in zip(self.P.params.items(), args) if not isinstance(t, str) and t.mut}; ref = None
        def clock(b, bl): t = time.perf_counter(); b.run(bl); return time.perf_counter() - t
        def close(a, r):
            tol = {"bfloat16": 2**-7, "float16": 2**-9}.get(str(r.dtype), 1e-4)        # 16-bit numbers have only 3 or 4 correct digits, so the order of adding shows
            a, r = a.astype("f8"), r.astype("f8"); return np.allclose(a, r, rtol=tol, atol=tol*max(1, np.abs(r[np.isfinite(r)]).max(initial=0)), equal_nan=True)
        for c in todo:
            p = GpuPipeline(self.gpu, self.P, config=c)
            try:
                if not p.usable(): continue
                try: b = p.bind(*args)
                except GpuError as e:
                    if "OUT_OF_MEMORY" in str(e): continue       # this version needs more GPU memory than is free (for example column sums in slices): try the others
                    raise
                with b:
                    b.upload(); b.run(); b.download(); res = [b.args[n].copy() for n in b.outs]; ref = ref or res
                    if not all(map(close, res, ref)): raise GpuError(f"internal error: this version gives a different result: {c}")
                    s = min(clock(b, None) for _ in range(4)); seen.append((s, len(seen), c, None)); log and log(c, None, s)
            finally: p.close()
        for _, _, c, _ in sorted(seen, key=lambda x: x[0])[:6]:                       # other block sizes, only for the most promising versions
            p = GpuPipeline(self.gpu, self.P, config=c)
            with p.bind(*args) as b:
                b.upload(); b.run()
                for bl in p.blocks():
                    if bl: s = min(clock(b, bl) for _ in range(4)); seen.append((s, len(seen), c, bl)); log and log(c, bl, s)
            p.close()
        order = sorted(seen, key=lambda x: x[0]); best = order[:4]; best += [x for x in order[4:] if x[2].get("mm") == "cublas"][:0 if any(x[2].get("mm") == "cublas" for x in best) else 1]     # cuBLAS always reaches the final
        times = [[] for _ in best]      # the finalists take turns; one is loaded at a time to save memory
        for _ in range(3):
            for (_, _, c, bl), t in zip(best, times):
                p = GpuPipeline(self.gpu, self.P, config=c)
                with p.bind(*args) as b:
                    b.upload(); new = []
                    for _ in range(4): b.run(bl)             # the first calls after loading are slower
                    while len(new) < 5 or (sum(new) < .005 and len(new) < 200): new.append(clock(b, bl))
                    t += new
                p.close()
        i = min(range(len(best)), key=lambda i: statistics.median(times[i])); self.set(best[i][2], best[i][3]); self.time, self.tried = statistics.median(times[i]), len(seen)
        if file: file.write([as_json(self.config), self.block], self.time)
        for n, a in old.items(): dict(zip(self.P.params, args))[n][...] = a
        return self

class Bound:
    """A pipeline with its GPU memory. guard: extra bytes around every array, to detect writes outside it."""
    FILL = 0xA5
    def __init__(self, pipe, args, guard=0, dims=None, given=()):        # given: the names of arrays that are already on the GPU
        self.pipe, self.gpu, self.guard, P = pipe, pipe.gpu, guard, pipe.P; self.mem, self.size = {}, {}
        dims = dims or nova.match(P, args); self.args = dict(zip(P.params, args))
        for d, v in dims.items():
            if not 1 <= v <= 2**30: raise GpuError(f"size {d}={v} is out of range")
        num = lambda d: dims[d] if d in dims else int(d)
        vals = {d: ctypes.c_int64(v) for d, v in dims.items()}
        vals.update({n: nova.CT[t](self.args[n]) for n, t in P.params.items() if isinstance(t, str)}); self.steps = []; self.vals = vals
        launches, fns, narrow = pipe.launches, pipe.fns, pipe.narrow; self.ready = {}
        for t in P.arr.values():
            size = 1
            for d in t.dims: size *= num(d)
            if narrow and size >= 2**31 - 2**21: launches, fns, narrow = pipe.build(True)       # too large for 32-bit indexes
        try:
            for f, (_, work, block, names, fixed) in zip(fns, launches):
                for n in names:
                    if n in vals: continue
                    if isinstance(n, gpu_kernels.Scratch):
                        size = max(1, n.size(num)) * ctypes.sizeof(nova.CT[n.elem]); p = self.mem[n.name] = self.gpu.alloc(size + 2*guard); self.size[n.name] = size; vals[n] = U64(p + guard)
                        if guard: self.gpu.fill(p, self.FILL, size + 2*guard)
                        continue
                    if isinstance(n, int): vals[n] = ctypes.c_int64(n); continue
                    if n in given: vals[n] = U64(); continue
                    t = P.arr[n]; size = ctypes.sizeof(nova.CT[t.elem])
                    for d in t.dims: size *= num(d)
                    self.mem[n] = gpu_ptr = self.gpu.alloc(size + 2*guard); self.size[n] = size
                    if guard: self.gpu.fill(gpu_ptr, self.FILL, size + 2*guard)
                    vals[n] = U64(gpu_ptr + guard)
                self.steps.append((f, work(num), block, [vals[n] for n in names], fixed))
        except BaseException: self.close(); raise
        self.ins = [n for n in self.mem if n in P.params and not P.params[n].mut]; self.outs = [n for n in self.mem if n in P.params and P.params[n].mut]
    def upload(self):
        for n in self.ins: self.gpu.upload(self.mem[n] + self.guard, self.args[n])
    def run(self, block=None):
        """Calculate and wait until the GPU is done."""
        self.start(block); self.gpu.sync()
    def start(self, block=None):
        block = block or self.pipe.block
        if block not in self.ready: self.ready[block] = [self.gpu.prepare(f, work, default if fixed or not block else block, args) for f, work, default, args, fixed in self.steps]
        for start in self.ready[block]: start()
    def download(self):
        for n in self.outs: self.gpu.download(self.args[n], self.mem[n] + self.guard)
    def guards_ok(self):
        import numpy as np
        g = np.empty(self.guard, np.uint8)
        for n, p in self.mem.items():
            for at in (p, p + self.guard + self.size[n]):
                self.gpu.download(g, at)
                if (g != self.FILL).any(): return False
        return True
    def close(self):
        for p in self.mem.values(): self.gpu.free(p)
        self.mem = {}
    def __enter__(self): return self
    def __exit__(self, *_): self.close()
