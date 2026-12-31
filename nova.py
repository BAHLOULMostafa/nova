#!/usr/bin/env python3
"""Nova: a small language for safe, fast array calculations on CPUs and GPUs.

  nova.py check FILE                 check the program, print errors
  nova.py emit  FILE [-t c|cuda]     print the generated code
  nova.py tune  FILE PIPELINE N=.. [M=..] [--save]   try many versions, show the fastest; --save: keep it for tune(..., save=True) in Python

  nova.py --version                  print the version

From Python:  nova.load(FILE)[PIPELINE](input_array, 0.5, output_array)
"""
__version__ = "1.0.1"
import matmul_gen
import ctypes, functools, hashlib, itertools, json, os, re, subprocess, sys, time

# ---------------------------------------------------------------- errors
class NovaError(Exception):
    def __init__(self, msg, pos=None, help=None):
        super().__init__(msg); self.msg, self.pos, self.help = msg, pos, help
    def show(self, src, name="program"):
        out = f"error: {self.msg}"
        if self.pos is not None:
            line = src.count("\n", 0, self.pos) + 1
            start = src.rfind("\n", 0, self.pos) + 1
            text = src[start:].split("\n", 1)[0]
            out += f"\n  --> {name}:{line}:{self.pos-start+1}\n   | {text}\n   | {' '*(self.pos-start)}^"
        if self.help: out += f"\n   = help: {self.help}"
        return out

class TooBig(Exception): pass

# ---------------------------------------------------------------- lexer and parser
TOK = re.compile(r"\s+|//[^\n]*|(?P<num>\d+\.\d+(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+|\d+)|(?P<id>[A-Za-z_]\w*)"
                 r"|(?P<op>\.\.|==|!=|<=|>=|&&|\|\||[-+*/%<>=!(){}\[\],.:])")
KEYWORDS = {"kernel", "pipeline", "let", "mut", "if", "else", "sum", "in"}
ELEMS = {"f32": "float", "f64": "double", "i32": "int32_t", "u8": "uint8_t", "i16": "int16_t", "u16": "uint16_t", "f16": "uint16_t", "bf16": "uint16_t"}
FLOATS = ("f32", "f64")                       # types for calculating with decimals
HALF = ("f16", "bf16")                        # 16-bit decimals, stored as their bits; convert them to f32 to calculate
STORE = ("u8", "i16", "u16") + HALF           # storage types: no arithmetic on them, convert first
SCALARS = ("f32", "f64", "i32", "u8")         # types a single value can have
INT_RANGE = {"u8": (0, 2**8), "i16": (-2**15, 2**15), "u16": (0, 2**16), "i32": (-2**31, 2**31)}
SIZE = {"f32": 4, "f64": 8, "i32": 4, "u8": 1, "i16": 2, "u16": 2, "f16": 2, "bf16": 2}
# Names that would clash with C or CUDA in the generated code.
RESERVED = set("""auto break case char const continue default do double enum extern float for goto int long register return short
signed sizeof static struct switch typedef union unsigned void volatile while inline restrict asm bool true false class new delete
this template typename private public protected operator namespace using try catch throw friend virtual and or not xor malloc free
main NULL blockIdx blockDim threadIdx gridDim dim3 int8_t int16_t int32_t int64_t uint8_t uint16_t uint32_t uint64_t size_t uintptr_t
fabs fabsf minf maxf fmaf rintf sqrtf expf logf sinf cosf floorf powf atan2f linux unix M_PI INFINITY NAN HUGE_VAL""".split())
FUNCS = {"min": 2, "max": 2, "abs": 1, "sqrt": 1, "exp": 1, "log": 1, "sin": 1, "cos": 1, "floor": 1, "pow": 2, "atan2": 2}

REDUCE = {"sum": "sum", "max": "rmax", "min": "rmin"}      # sum(k in 0..N), max(k in 0..N) and min(k in 0..N)

class E:
    """Expression node."""
    __slots__ = ("op", "a", "val", "ty", "pos")
    def __init__(self, op, a=(), val=None, pos=None):
        self.op, self.a, self.val, self.pos, self.ty = op, list(a), val, pos, None

class ArrT:
    def __init__(self, loc, elem, dims, mut): self.loc, self.elem, self.dims, self.mut = loc, elem, dims, mut
    def __str__(self): return f"{self.loc}[{self.elem}, {', '.join(map(str, self.dims))}]"

class Fn:
    def __init__(self, kind, name, params, body, pos):
        self.kind, self.name, self.params, self.body, self.pos = kind, name, params, body, pos

class Parser:
    def __init__(self, src):
        self.t, i = [], 0
        while i < len(src):
            m = TOK.match(src, i)
            if not m: raise NovaError(f"unexpected character {src[i]!r}", i)
            if m.lastgroup: self.t.append((m.lastgroup, m.group(), i))
            i = m.end()
        self.t.append(("eof", "end of file", len(src))); self.i = 0
    @property
    def cur(self): return self.t[self.i]
    def at(self, s): return self.cur[1] == s and self.cur[0] != "eof"
    def eat(self, s):
        if self.at(s): self.i += 1; return True
        return False
    def need(self, s):
        if not self.eat(s): raise NovaError(f"expected '{s}', found '{self.cur[1]}'", self.cur[2])
    def ident(self):
        k, v, p = self.cur
        if k != "id" or v in KEYWORDS: raise NovaError(f"expected a name, found '{v}'", p)
        if v.startswith("nv_") or "__" in v: raise NovaError("names can't start with 'nv_' or contain '__'", p)
        if v in RESERVED: raise NovaError(f"'{v}' is a reserved name", p, "choose another name")
        self.i += 1; return v
    def listof(self, f, end):
        r = []
        while not self.at(end):
            r.append(f())
            if not self.eat(","): break
        self.need(end); return r

    def program(self):
        fns = {}
        while self.cur[0] != "eof":
            pos = self.cur[2]
            kind = self.cur[1]
            if kind not in ("kernel", "pipeline"): raise NovaError("expected 'kernel' or 'pipeline'", pos)
            self.i += 1; name = self.ident()
            if name in fns or name in FUNCS or name in ELEMS or name in ("upload", "download"):
                raise NovaError(f"the name '{name}' is already used", pos)
            self.need("("); params = {}
            for n, t, p in self.listof(self.param, ")"):
                if n in params: raise NovaError(f"two parameters are named '{n}'", p)
                params[n] = t
            self.need("{"); body = []
            while not self.eat("}"): body.append(self.kstmt() if kind == "kernel" else self.pstmt())
            fns[name] = Fn(kind, name, params, body, pos)
        return fns
    def param(self):
        p = self.cur[2]; n = self.ident(); self.need(":"); return n, self.type(), p
    def dim(self):
        k, v, p = self.cur
        if k == "num":
            self.i += 1
            if not v.isdigit() or not 1 <= int(v) <= 2**30: raise NovaError("a size must be a whole number from 1 to 2^30", p)
            return int(v)
        return self.ident()
    def type(self):
        p = self.cur[2]; mut = self.eat("mut"); n = self.ident()
        if n in ELEMS:
            if mut: raise NovaError("a single value can't be 'mut'", p)
            if n not in SCALARS: raise NovaError(f"a single value can't be {n}", p, "use f32 or i32; only arrays can be " + ", ".join(t for t in ELEMS if t not in SCALARS))
            return n
        if n not in ("Gpu", "Cpu"): raise NovaError(f"unknown type '{n}'", p, "use " + ", ".join(ELEMS) + ", Gpu[...] or Cpu[...]")
        self.need("["); ep = self.cur[2]; el = self.ident()
        if el not in ELEMS: raise NovaError(f"unknown element type '{el}'", ep)
        self.need(","); dims = self.listof(self.dim, "]")
        if not 1 <= len(dims) <= 3: raise NovaError("arrays have 1 to 3 dimensions in this prototype", p)
        return ArrT(n, el, dims, mut)
    def kstmt(self):
        p = self.cur[2]
        if self.eat("let"):
            n = self.ident(); self.need("="); return ("let", n, self.expr(), p)
        n = self.ident(); self.need("["); idx = self.listof(self.expr, "]")
        for sym, op in (("+", "sum"), ("max", "rmax"), ("min", "rmin")):      # out[r, c] += v, max= v, min= v: many threads may add to one place
            if self.at(sym) and self.t[self.i+1][1] == "=": self.i += 2; return ("acc", n, idx, op, self.expr(), p)
        self.need("="); return ("write", n, idx, self.expr(), p)
    def pstmt(self):
        p = self.cur[2]
        if self.eat("let"):
            n = self.ident()
            if self.eat(":"): return ("temp", n, self.type(), p)
            self.need("="); self.need("upload"); self.need("("); s = self.ident(); self.need(")")
            return ("upload", n, s, p)
        n = self.ident(); self.need("("); args = self.listof(self.expr, ")")
        return ("call", n, args, p)

    LEVELS = [("||",), ("&&",), ("==", "!=", "<", "<=", ">", ">="), ("+", "-"), ("*", "/", "%")]
    def expr(self, lv=0):
        if lv == len(self.LEVELS): return self.unary()
        l = self.expr(lv+1)
        while self.cur[0] == "op" and self.cur[1] in self.LEVELS[lv]:
            o, p = self.cur[1], self.cur[2]; self.i += 1
            l = E("bin", [l, self.expr(lv+1)], o, p)
        return l
    def unary(self):
        p = self.cur[2]
        if self.eat("-"):
            x = self.unary()
            return E("lit", (), -x.val, p) if x.op == "lit" else E("neg", [x], None, p)
        if self.eat("!"): return E("not", [self.unary()], None, p)
        return self.atom()
    def cint(self):
        p = self.cur[2]; s = -1 if self.eat("-") else 1; d = self.dim() if self.cur[1] != "0" else (self.need("0") or 0)
        if s < 0 and isinstance(d, str): raise NovaError("a negative bound must be a number", p)
        return s*d if isinstance(d, int) else d
    def atom(self):
        k, v, p = self.cur
        if k == "num":
            self.i += 1; return E("lit", (), int(v) if v.isdigit() else float(v), p)
        if self.eat("("): e = self.expr(); self.need(")"); return e
        if self.eat("if"):
            c = self.expr(); self.need("{"); a = self.expr(); self.need("}"); self.need("else")
            if self.at("if"): b = self.atom()
            else: self.need("{"); b = self.expr(); self.need("}")
            return E("if", [c, a, b], None, p)
        if k == "id" and (v == "sum" or v in REDUCE and self.t[self.i+1][1] == "(" and self.t[self.i+3:] and self.t[self.i+3][1] == "in"):
            self.i += 1; self.need("("); n = self.ident(); self.need("in"); lo = self.cint(); self.need(".."); hi = self.cint(); self.need(")")
            return E(REDUCE[v], [self.expr(4)], (n, lo, hi), p)     # binds like a product
        n = self.ident()
        if self.eat("("): return E("call", self.listof(self.expr, ")"), n, p)
        edge = False
        if self.eat("."): self.need("edge"); edge = True
        if edge or self.at("["):
            self.need("["); return E("read", self.listof(self.expr, "]"), (n, edge), p)
        return E("var", (), n, p)

# ---------------------------------------------------------------- kernel checks
class Kernel:
    """Checks one kernel: types, bounds, and that no two threads write the same place."""
    def __init__(self, fn):
        self.fn, self.locals, self.writes, self.ivs, self.scat = fn, {}, {}, None, {}
        self.arrays = {n: t for n, t in fn.params.items() if isinstance(t, ArrT)}
        self.scalars = {n: t for n, t in fn.params.items() if isinstance(t, str)}
        self.dims = {d for t in self.arrays.values() for d in t.dims if isinstance(d, str)}
        for n, t in self.arrays.items():
            if t.loc == "Cpu": raise NovaError(f"kernel '{fn.name}' can't use '{n}': it is in CPU memory", fn.pos,
                                               "kernels run on the GPU, so take Gpu[...] and call upload() in the pipeline")
        for n in self.dims & set(fn.params): raise NovaError(f"'{n}' is both a size and a parameter", fn.pos)
        kinds = {s[0] for s in fn.body} - {"let"}
        if kinds == {"write", "acc"}: raise NovaError(f"kernel '{fn.name}' both writes its own positions and adds to calculated places", fn.pos,
                                                      "put the += / max= / min= steps in a kernel of their own")
        if "acc" in kinds: self.scatter_space()
        for s in fn.body:
            if s[0] == "write": self.index_space(s)
            if s[0] == "acc": self.scatter_target(s)
        if not self.writes: raise NovaError(f"kernel '{fn.name}' writes nothing", fn.pos)
        for n, t in self.arrays.items():
            if t.mut and n not in self.writes: raise NovaError(f"'{n}' is mut, but kernel '{fn.name}' never writes it", fn.pos)
        done = set()
        for s in fn.body:
            if s[0] == "let":
                _, n, e, p = s
                if n in self.locals or n in fn.params or n in self.ivs or n in self.dims: raise NovaError(f"'{n}' is already defined", p)
                self.default(e, self.infer(e, {}, done)); self.locals[n] = e
            elif s[0] == "acc":
                _, n, idx, op, e, p = s
                for x in idx: self.want(x, self.infer(x, {}, done), "i32", p)
                self.want(e, self.infer(e, {}, done), self.arrays[n].elem, p)
            else:
                _, n, idx, e, p = s
                self.want(e, self.infer(e, {}, done), self.arrays[n].elem, p); done.add(n)

    def scatter_space(self):
        """A kernel with +=, max= or min= runs once for every position of the arrays it reads: in p[i, 2], i runs over p's first size."""
        defined = set(self.fn.params) | self.dims | {s[1] for s in self.fn.body if s[0] == "let"}; ivs = {}
        def visit(e, bound):
            if e.op in REDUCE.values(): visit(e.a[0], bound | {e.val[0]}); return
            t = self.arrays.get(e.val[0]) if e.op == "read" else None
            if t is not None and len(e.a) == len(t.dims):
                for x, d in zip(e.a, t.dims):
                    if x.op == "var" and x.val not in defined and x.val not in bound and ivs.setdefault(x.val, d) != d:
                        raise NovaError(f"shape mismatch: '{x.val}' runs over {ivs[x.val]} and over {d}", x.pos)
            for x in e.a: visit(x, bound)
        for s in self.fn.body:
            for e in ([s[2]] if s[0] == "let" else [*s[2], s[4]] if s[0] == "acc" else []): visit(e, set())
        if not ivs: raise NovaError(f"kernel '{self.fn.name}' adds to calculated places, but reads no array at a plain position such as p[i]", self.fn.pos,
                                    "Nova runs it once for every position of the arrays it reads")
        self.ivs = ivs
    def scatter_target(self, s):
        _, n, idx, op, e, p = s; t = self.arrays.get(n)
        if t is None: raise NovaError(f"'{n}' is not an array parameter", p)
        if not t.mut: raise NovaError(f"can't write to '{n}': it is read-only", p, f"declare it as '{n}: mut {t}'")
        if n in self.writes: raise NovaError(f"'{n}' is written twice in one kernel", p, "combine both values in one expression")
        if len(idx) != len(t.dims): raise NovaError(f"'{n}' has {len(t.dims)} dimensions, but {len(idx)} indexes were given", p)
        if t.elem not in ("f32", "f64", "i32"): raise NovaError(f"+=, max= and min= need an f32, f64 or i32 array, but '{n}' is {t.elem}", p)
        self.writes[n] = (list(self.ivs), e); self.scat[n] = (op, idx)

    def index_space(self, s):
        _, n, idx, e, p = s; t = self.arrays.get(n)
        if t is None: raise NovaError(f"'{n}' is not an array parameter", p)
        if not t.mut: raise NovaError(f"can't write to '{n}': it is read-only", p, f"declare it as '{n}: mut {t}'")
        if n in self.writes: raise NovaError(f"'{n}' is written twice in one kernel", p, "combine both values in one expression")
        if len(idx) != len(t.dims): raise NovaError(f"'{n}' has {len(t.dims)} dimensions, but {len(idx)} indexes were given", p)
        names = []
        for x in idx:
            if x.op != "var" or x.val in self.fn.params or x.val in self.dims:
                raise NovaError(f"possible data race: two threads could write to the same place in '{n}'", x.pos if x.pos is not None else p,
                                f"write with plain thread indexes, such as {n}[{', '.join('ijk'[:len(idx)])}], or add with {n}[...] += (or max=, min=)")
            if x.val in names: raise NovaError(f"index '{x.val}' is used twice in this write", x.pos)
            names.append(x.val)
        ext = dict(zip(names, t.dims))
        if self.ivs is None: self.ivs = ext
        elif set(names) != set(self.ivs):
            raise NovaError(f"possible data race: every write must use the same thread indexes ({', '.join(self.ivs)})", p)
        elif ext != self.ivs: raise NovaError(f"shape mismatch: '{n}' is a different size from the other output", p)
        self.writes[n] = (names, e)

    def default(self, e, t):
        if t in ("int?", "float?"): t = "i32" if t == "int?" else "f32"
        self.fix(e, t); return t
    def fix(self, e, t):
        """Give untyped number literals their final type."""
        if e.ty not in ("int?", "float?"): return
        e.ty = t
        for x in e.a: self.fix(x, t)
        if e.op == "lit" and t in INT_RANGE and not INT_RANGE[t][0] <= e.val < INT_RANGE[t][1]: raise NovaError(f"this number doesn't fit in {t}", e.pos)
    def want(self, e, got, t, pos):
        if got == t: return
        if (got == "int?" and t != "bool" and t not in HALF) or (got == "float?" and t in FLOATS): self.fix(e, t); return
        raise NovaError(f"expected {t}, found {got.rstrip('?')}", e.pos if e.pos is not None else pos, f"convert it with {t}(...)" if t in ELEMS and got != "bool" else None)
    def unify(self, a, ta, b, tb, pos):
        if ta == tb: return ta
        lit = ("int?", "float?")
        if ta in lit and tb in lit: return "float?"
        if ta in lit: self.want(a, ta, tb, pos); return tb
        self.want(b, tb, ta, pos); return ta

    def infer(self, e, sv, done):
        e.ty = self._infer(e, sv, done); return e.ty
    def _infer(self, e, sv, done):
        op, go = e.op, lambda x: self.infer(x, sv, done)
        if op == "lit": return "int?" if isinstance(e.val, int) else "float?"
        if op == "var":
            n = e.val
            if n in sv or n in self.ivs or n in self.dims: return "i32"
            if n in self.scalars: return self.scalars[n]
            if n in self.locals: return self.locals[n].ty
            if n in self.arrays: raise NovaError(f"'{n}' is an array, so it needs an index", e.pos)
            raise NovaError(f"'{n}' is not defined", e.pos)
        if op == "neg":
            t = go(e.a[0])
            if t == "bool" or t in STORE: raise NovaError(f"can't negate a {t}", e.pos, "convert it first with f32(...) or i32(...)" if t != "bool" else None)
            return t
        if op == "not": self.want(e.a[0], go(e.a[0]), "bool", e.pos); return "bool"
        if op == "bin":
            a, b = e.a; ta, tb, o = go(a), go(b), e.val
            if (ta in HALF or tb in HALF) and o not in ("&&", "||"): raise NovaError(f"can't calculate with {ta if ta in HALF else tb} values directly", e.pos, "convert them first with f32(...)")
            if o in ("&&", "||"): self.want(a, ta, "bool", e.pos); self.want(b, tb, "bool", e.pos); return "bool"
            t = self.unify(a, ta, b, tb, e.pos)
            if o in ("==", "!=", "<", "<=", ">", ">="):
                if t == "bool": raise NovaError("can't compare true/false values", e.pos)
                self.default(a, a.ty); self.default(b, b.ty) if b.ty != "float?" else self.fix(b, "f32")
                if a.ty != b.ty: self.fix(a, b.ty); 
                return "bool"
            if t == "bool" or t in STORE: raise NovaError(f"can't do arithmetic on {t}", e.pos, "convert it first with f32(...) or i32(...)")
            if t == "float?" and o == "%" or (o == "%" and t in FLOATS): raise NovaError("'%' needs whole numbers", e.pos)
            if o in "/%" and t in ("i32", "int?"):
                if b.op != "lit" or b.val <= 0: raise NovaError("a whole number can only be divided by a positive constant", e.pos,
                                                                "this rules out division by zero; or convert to f32 first")
            return t
        if op == "if":
            self.want(e.a[0], go(e.a[0]), "bool", e.pos)
            return self.unify(e.a[1], go(e.a[1]), e.a[2], go(e.a[2]), e.pos)
        if op in REDUCE.values():
            n, lo, hi = e.val; what = {"rmax": "maximum", "rmin": "minimum"}.get(op, "sum")
            if n in sv or n in self.ivs or n in self.fn.params or n in self.locals or n in self.dims: raise NovaError(f"'{n}' is already defined", e.pos)
            for d in (lo, hi):
                if isinstance(d, str) and d not in self.dims: raise NovaError(f"'{d}' is not a known size", e.pos)
            if isinstance(lo, str): raise NovaError(f"a {what} must start at a number", e.pos)
            if isinstance(hi, int) and hi <= lo: raise NovaError(f"this {what} has no terms", e.pos)
            if isinstance(hi, str) and lo != 0: raise NovaError(f"a {what} up to {hi} must start at 0", e.pos)
            t = self.infer(e.a[0], {**sv, n: (lo, hi)}, done); t = self.default(e.a[0], t)
            if t == "bool" or t in STORE: raise NovaError(f"can't add up {t} values" if op == "sum" else f"can't take the {what} of {t} values", e.pos, "convert them with f32(...) or i32(...)")
            return t
        if op == "call":
            n = e.val; ts = [go(x) for x in e.a]
            if n in ELEMS:
                if len(ts) != 1: raise NovaError(f"{n}(...) takes one value", e.pos)
                if ts[0] == "bool": raise NovaError("can't convert true/false; use if/else", e.pos)
                self.default(e.a[0], ts[0]); return n
            if n not in FUNCS: raise NovaError(f"unknown function '{n}'", e.pos)
            if len(ts) != FUNCS[n]: raise NovaError(f"{n} takes {FUNCS[n]} value(s)", e.pos)
            t = ts[0] if len(ts) == 1 else self.unify(e.a[0], ts[0], e.a[1], ts[1], e.pos)
            if t in ("float?", "int?"):
                t = "f32" if t == "float?" or n not in ("min", "max", "abs") else "i32"
                for x in e.a: self.fix(x, t)
            if t == "bool" or t in STORE or (t == "i32" and n not in ("min", "max", "abs")): raise NovaError(f"{n} needs a decimal number" if t not in ("u8", "i16", "u16") else f"{n} needs f32, f64 or i32 values", e.pos, "convert it with f32(...)")
            return t
        n, edge = e.val; t = self.arrays.get(n)
        if t is None: raise NovaError(f"'{n}' is not an array", e.pos)
        if len(e.a) != len(t.dims): raise NovaError(f"'{n}' has {len(t.dims)} dimensions, but {len(e.a)} indexes were given", e.pos)
        for x in e.a: self.want(x, go(x), "i32", e.pos)
        if t.mut:
            if n in self.scat: raise NovaError(f"can't read '{n}' here: other threads are still adding to it", e.pos, "read it in the next kernel")
            same = [x.val if x.op == "var" else None for x in e.a] == self.writes[n][0]
            if not same: raise NovaError(f"possible data race: reading '{n}' while another thread may be writing it", e.pos,
                                         "read from a separate input array instead")
            if n not in done: raise NovaError(f"'{n}' is read before it is written", e.pos)
        elif not edge:
            for x, d in zip(e.a, t.dims):
                if not self.inside(x, d, sv): raise NovaError(f"this index could go outside '{n}'", x.pos if x.pos is not None else e.pos,
                        f"use {n}.edge[...] to repeat the edge value")
        return t.elem

    def linear(self, x, sv):
        """(lowest, highest, size name) where the size name means 'highest + size'."""
        if x.op == "lit": return x.val, x.val, None
        if x.op == "var":
            if x.val in sv: lo, hi = sv[x.val]
            elif x.val in self.ivs: lo, hi = 0, self.ivs[x.val]
            else: return None
            return (lo, hi-1, None) if isinstance(hi, int) else (lo, -1, hi)
        if x.op == "bin" and x.val in "+-" and x.a[1].op == "lit":
            r = self.linear(x.a[0], sv); c = x.a[1].val * (1 if x.val == "+" else -1)
            return r and (r[0]+c, r[1]+c, r[2])
        if x.op == "bin" and x.val == "+" and x.a[0].op == "lit":
            r = self.linear(x.a[1], sv); return r and (r[0]+x.a[0].val, r[1]+x.a[0].val, r[2])
    def inside(self, x, d, sv):
        r = self.linear(x, sv)
        if r is None or r[0] < 0: return False
        if isinstance(d, int): return r[2] is None and r[1] < d
        return (r[2] == d and r[1] <= -1) or (r[2] is None and r[1] == 0)

# ---------------------------------------------------------------- pipeline checks
class Inst:
    """One kernel call inside a pipeline."""
    def __init__(self, k, arr, sca, dims, uid): self.k, self.arr, self.sca, self.dims, self.uid = k, arr, sca, dims, uid
    def d(self, x): return self.dims[x] if isinstance(x, str) else x

class Pipeline:
    def __init__(self, fn, kernels):
        self.fn, self.name, self.params = fn, fn.name, fn.params
        self.arr = {}                      # every array: name -> ArrT
        self.alias = {}                    # upload/download: gpu name -> cpu parameter
        self.funcs, self.order, self.temps = {}, [], []
        self.scatter = {}                  # arrays made by +=, max= or min=: name -> (operation, index expressions)
        ready, uploaded = set(), {}
        for n, t in fn.params.items():
            if isinstance(t, ArrT):
                self.arr[n] = t
                if not t.mut: ready.add(n)
        self.dims = []
        for t in self.arr.values():
            for d in t.dims:
                if isinstance(d, str) and d not in self.dims: self.dims.append(d)
        for n in set(self.dims) & set(fn.params): raise NovaError(f"'{n}' is both a size and a parameter", fn.pos)
        for uid, s in enumerate(fn.body):
            p = s[-1]
            if s[0] in ("temp", "upload") and (s[1] in self.arr or s[1] in fn.params or s[1] in self.dims): raise NovaError(f"'{s[1]}' is already defined", p)
            if s[0] == "temp":
                t = s[2]
                if not isinstance(t, ArrT) or t.loc != "Gpu": raise NovaError("a temporary must be Gpu[...]", p)
                for d in t.dims:
                    if isinstance(d, str) and d not in self.dims: raise NovaError(f"unknown size '{d}'", p, "sizes come from the pipeline's parameters")
                self.arr[s[1]] = ArrT("Gpu", t.elem, t.dims, True); self.temps.append(s[1])
            elif s[0] == "upload":
                t = self.arr.get(s[2])
                if t is None or t.loc != "Cpu" or t.mut: raise NovaError("upload() needs a read-only Cpu array", p)
                self.arr[s[1]] = ArrT("Gpu", t.elem, t.dims, False); self.alias[s[1]] = s[2]; ready.add(s[1])
            elif s[1] == "download":
                a = s[2]
                if len(a) != 2 or any(x.op != "var" or x.val not in self.arr for x in a): raise NovaError("use download(gpu_array, cpu_output)", p)
                g, c = a[0].val, a[1].val; tg, tc = self.arr[g], self.arr[c]
                if tg.loc != "Gpu" or tc.loc != "Cpu" or not tc.mut: raise NovaError("download() copies from a Gpu array to a mut Cpu array", p)
                if g not in ready: raise NovaError(f"'{g}' is read before it is written", p)
                if g not in self.temps: raise NovaError(f"only a temporary can be downloaded once in this prototype", p)
                if (tg.elem, tg.dims) != (tc.elem, tc.dims): raise NovaError(f"shape mismatch: '{g}' is {tg}, but '{c}' is {tc}", p)
                if c in ready: raise NovaError(f"'{c}' is written twice", p)
                self.temps.remove(g); self.alias[g] = c; ready.add(c)
            else: self.call(s, kernels, ready, uid)
        for n, t in fn.params.items():
            if isinstance(t, ArrT) and t.mut and n not in ready: raise NovaError(f"output '{n}' is never written", fn.pos)
        if not self.order: raise NovaError(f"pipeline '{fn.name}' does nothing", fn.pos)
        self.outs = [n for n in self.order if n not in self.temps]
        live = set()
        def visit(n):
            if n in live or n not in self.funcs: return
            live.add(n); inst = self.funcs[n][0]
            for m in inst.reads: visit(m)
        for o in self.outs: visit(o)
        self.order = [n for n in self.order if n in live]; self.temps = [n for n in self.temps if n in live]

    def call(self, s, kernels, ready, uid):
        _, name, args, p = s; k = kernels.get(name)
        if k is None: raise NovaError(f"unknown kernel '{name}'", p)
        ps = k.fn.params
        if len(args) != len(ps): raise NovaError(f"'{name}' takes {len(ps)} arguments, but {len(args)} were given", p)
        arr, sca, dims, outs = {}, {}, {}, []
        for (pn, pt), a in zip(ps.items(), args):
            ap = a.pos if a.pos is not None else p
            if isinstance(pt, str):
                if a.op == "lit":
                    if isinstance(a.val, float) and pt not in FLOATS: raise NovaError(f"'{pn}' needs {pt}", ap)
                    if pt in INT_RANGE and not INT_RANGE[pt][0] <= a.val < INT_RANGE[pt][1]: raise NovaError(f"this number doesn't fit in {pt}", ap)
                elif a.op != "var" or self.params.get(a.val) != pt: raise NovaError(f"'{pn}' needs a {pt} parameter or a number", ap)
                sca[pn] = a; continue
            if a.op != "var" or a.val not in self.arr: raise NovaError(f"'{pn}' needs an array", ap)
            t = self.arr[a.val]
            if t.loc != "Gpu": raise NovaError(f"'{a.val}' is in CPU memory, but '{name}' runs on the GPU", ap,
                    f"copy it first: let g = upload({a.val})" if not t.mut else "write to a Gpu temporary, then call download()")
            if t.elem != pt.elem or len(t.dims) != len(pt.dims): raise NovaError(f"'{pn}' needs {pt}, but '{a.val}' is {t}", ap)
            for dk, dp in zip(pt.dims, t.dims):
                if isinstance(dk, int):
                    if dk != dp: raise NovaError(f"shape mismatch: '{pn}' needs size {dk}, but '{a.val}' has {dp}", ap)
                elif dims.setdefault(dk, dp) != dp:
                    raise NovaError(f"shape mismatch in '{name}': size {dk} is {dims[dk]}, but '{a.val}' has {dp}", ap)
            if pt.mut:
                if not t.mut: raise NovaError(f"can't write to '{a.val}': it is read-only", ap)
                if a.val in ready or a.val in outs: raise NovaError(f"'{a.val}' is written twice", ap, "use a new temporary for each step")
                outs.append(a.val)
            elif a.val not in ready: raise NovaError(f"'{a.val}' is read before it is written", ap)
            arr[pn] = a.val
        inst = Inst(k, arr, sca, dims, uid); inst.reads = [arr[n] for n, t in k.arrays.items() if not t.mut]
        for pn, (ivs, e) in k.writes.items():
            self.funcs[arr[pn]] = (inst, ivs, e); self.order.append(arr[pn]); ready.add(arr[pn])
            if pn in k.scat: self.scatter[arr[pn]] = k.scat[pn]

class Program:
    def __init__(self, src, name="program"):
        self.src, self.file = src, name
        fns = Parser(src).program()
        self.kernels = {n: Kernel(f) for n, f in fns.items() if f.kind == "kernel"}
        self.pipelines = {n: Pipeline(f, self.kernels) for n, f in fns.items() if f.kind == "pipeline"}
    def __getitem__(self, n):
        if n not in self.pipelines: raise KeyError(f"no pipeline '{n}' in {self.file}; it has: {', '.join(self.pipelines) or 'none'}")
        return Compiled(self, self.pipelines[n])

# ---------------------------------------------------------------- code generation
class Idx:
    """An index: base variable + constant."""
    __slots__ = ("b", "o")
    def __init__(self, b, o=0): self.b, self.o = b, o
    def __str__(self): return str(self.o) if self.b is None else self.b if not self.o else f"{self.b} {'+' if self.o > 0 else '-'} {abs(self.o)}"

class Body:
    """Turns array definitions into straight-line code. Equal work is done once."""
    LIMIT = 3000
    def __init__(self, P, stored, inner=None, scratch=()):
        self.P, self.stored, self.inner = P, stored, inner
        self.lines, self.memo, self.n, self.ext = [[]], [{}], 0, {}
        self.lo = self.hi = 0; self.loads = []; self.count = 0; self.group = ()
        self.reach = {'nv_i0': (0, 0)}; self.rows = []; self.scratch = scratch
        self.simd = False; self.bases, self.axis_work = [], []        # simd: may use OpenMP inside sums; bases: the variables that index each load
    def new(self, cty, s):
        key = (cty, s)
        for m in reversed(self.memo):
            if key in m: return m[key]
        self.n += 1; self.count += 1
        if self.count > self.LIMIT: raise TooBig()
        v = f"nv_{self.n}"; self.lines[-1].append(f"const {cty} {v} = {s};"); self.memo[-1][key] = v; return v

    def array(self, name, idx):
        """Value of array `name` at idx: loaded from memory if stored, otherwise computed here."""
        ident = all(x.b == f"nv_i{k}" and x.o == 0 for k, x in enumerate(idx))
        if name in self.P.funcs and (name not in self.stored or (name in self.group and ident)):
            inst, ivs, e = self.P.funcs[name]
            return self.ex(e, inst, dict(zip(ivs, idx)))
        self.loads.append((name, ident)); t = self.P.arr[name]; self.bases.append([x.b for x in idx])
        far = self.reach.get(idx[0].b); self.rows.append((name, far and (far[0]+idx[0].o, far[1]+idx[0].o)))
        flat = f"{idx[0]} - nv_r_{name}" if name in self.scratch else str(idx[0])
        for x, d in zip(idx[1:], t.dims[1:]): flat = f"({flat}) * {csize(d)} + {x}"
        return self.new(ELEMS[t.elem], f"{carr(self.P, name)}[{flat}]")

    def index(self, e, inst, env):
        if e.op == "lit": return Idx(None, e.val)
        if e.op == "var" and e.val in env: return env[e.val]
        if e.op == "bin" and e.val in "+-":
            a, b = self.index(e.a[0], inst, env), self.index(e.a[1], inst, env)
            if b.b is None and abs(b.o) <= 2**20: return Idx(a.b, a.o + (b.o if e.val == "+" else -b.o))
            if a.b is None and e.val == "+" and abs(a.o) <= 2**20: return Idx(b.b, a.o + b.o)
        return Idx(self.new("int64_t", f"(int64_t){self.ex(e, inst, env)}"))
    def clamp(self, x, d):
        if x.b is not None and x.o == 0 and self.ext.get(x.b) == d: return x
        if x.b is None and isinstance(d, int): return Idx(None, min(max(x.o, 0), d-1))
        if x.b is not None and x.b == self.inner and self.ext[x.b] == d:
            self.lo, self.hi = min(self.lo, x.o), max(self.hi, x.o); return x
        v = self.new("int64_t", f"nv_clampi({x}, {csize(d)} - 1)"); self.ext[v] = d
        if x.b in self.reach: lo, hi = self.reach[x.b]; self.reach[v] = (min(0, lo+x.o), max(0, hi+x.o))
        return Idx(v)

    HOIST = True
    def hoist(self, e, inst, env, n):
        """Calculate the parts of a loop's body that don't use its variable n, before the loop. Inside it, they are then found in memo.
        Not: whole-number / and %, which could divide by zero if the loop has no terms, and inner sums."""
        if not self.HOIST: return
        def uses(x):
            if x.op == "var" and (x.val == n or (x.val in inst.k.locals and uses(inst.k.locals[x.val]))): return True
            if x.op == "read" and inst.k.arrays[x.val[0]].mut: return uses(inst.k.writes[x.val[0]][1])
            return x.op in REDUCE.values() or (x.op == "bin" and x.val in "/%" and x.ty not in FLOATS) or any(uses(y) for y in x.a)
        def walk(x):
            if x.op in ("lit", "var"): return
            if not uses(x): self.ex(x, inst, env); return
            if x.op in REDUCE.values(): return
            for y in x.a: walk(y)
        walk(e)

    def ex(self, e, inst, env):
        op, ct = e.op, ELEMS.get(e.ty, "int"); go = lambda x: self.ex(x, inst, env)
        if op == "lit": return clit(e.val, e.ty)
        if op == "var":
            n = e.val
            if n in env: x = env[n]; return str(x.o) if x.b is None else self.new("int32_t", f"(int32_t)({x})")
            if n in inst.sca:
                a = inst.sca[n]; return clit(a.val, e.ty) if a.op == "lit" else a.val
            if n in inst.k.locals: return self.ex(inst.k.locals[n], inst, {i: env[i] for i in inst.k.ivs})
            return f"(int32_t){csize(inst.d(n))}"
        if op == "read":
            n, edge = e.val; an = inst.arr[n]; t = self.P.arr[an]
            if inst.k.arrays[n].mut: return self.ex(inst.k.writes[n][1], inst, env)
            idx = [self.index(x, inst, env) for x in e.a]
            if edge: idx = [self.clamp(x, d) for x, d in zip(idx, t.dims)]
            return self.array(an, idx)
        if op in REDUCE.values():
            n, lo, hi = e.val; hi = inst.d(hi)
            if isinstance(hi, int) and hi - lo <= 16:
                acc = None
                for k in range(lo, hi):
                    v = self.ex(e.a[0], inst, {**env, n: Idx(None, k)})
                    acc = v if acc is None else self.new(ct, combine(op, acc, v, e.ty))
                return acc
            self.hoist(e.a[0], inst, env, n)        # work that doesn't change in the loop is done once, before it
            self.n += 1; acc, k = f"nv_{self.n}", f"nv_k{self.n}"
            self.ext[k] = hi if lo == 0 else None
            self.lines.append([]); self.memo.append({}); first = len(self.bases); self.axis_work.append(hi)
            v = self.ex(e.a[0], inst, {**env, n: Idx(k)})
            inner = self.lines.pop(); self.memo.pop()
            along = [b for b in self.bases[first:] if k in b]        # is this a sum along a row? Then the CPU can add several values at once
            quick = self.simd and all(b[-1] == k and k not in b[:-1] for b in along) and not any("#pragma" in l for l in inner)
            self.lines[-1] += [f"{ct} {acc} = {start_value(op, e.ty)};"] + [f"#pragma omp simd reduction({ {'sum': '+', 'rmax': 'max', 'rmin': 'min'}[op]}:{acc})"]*quick + [f"for (int64_t {k} = {lo}; {k} < {csize(hi)}; {k}++) {{"] + ["    "+l for l in inner] + [f"    {acc} = {combine(op, acc, v, e.ty)};", "}"]
            return acc
        a = [go(x) for x in e.a]
        if op == "bin":
            o = e.val; s = arith(o, a[0], a[1], e.ty) if o in "+-*" and e.ty != "bool" else f"{a[0]} {o} {a[1]}"
        elif op == "neg": s = f"-{a[0]}" if e.ty in FLOATS else arith("-", "0", a[0], "i32")
        elif op == "not": s = f"!{a[0]}"
        elif op == "if": s = f"{a[0]} ? {a[1]} : {a[2]}"
        elif e.val in ELEMS:
            if e.a[0].ty == e.val: return a[0]
            s = convert(a[0], e.a[0].ty, e.val)
        elif e.val in ("min", "max"): c = "<" if e.val == "min" else ">"; s = f"{a[0]} {c} {a[1]} ? {a[0]} : {a[1]}"
        elif e.val == "abs" and e.ty == "i32": s = f"{a[0]} < 0 ? {arith('-', '0', a[0], 'i32')} : {a[0]}"
        elif e.val in ("exp", "log") and e.ty == "f32": s = f"nv_{e.val}f({a[0]})"
        elif e.val == "atan2" and e.ty == "f32": s = f"nv_atan2f({a[0]}, {a[1]})"
        else: s = f"{'fabs' if e.val == 'abs' else e.val}{'f' if e.ty == 'f32' else ''}({', '.join(a)})"
        return self.new(ct, s)

def convert(s, src, dst):
    """C code that converts s from type src to dst. Decimals round to the nearest value (ties to even), like NumPy and PyTorch.
    Whole-number results stay in range: too large values become the largest value, NaN becomes 0, and decimals are cut towards 0."""
    if src in HALF:
        s, src = f"nv_{src}_f32({s})", "f32"
        if src == dst: return s
    if dst in HALF:
        if src == "f64": return f"nv_f64_{dst}({s})"
        if src == "i32": return f"nv_f64_{dst}((double){s})"
        return f"nv_f32_{dst}((float){s})"              # f32, or a short whole number, which f32 holds exactly
    if dst in FLOATS: return f"({ELEMS[dst]}){s}"
    if src in FLOATS: return f"nv_{src}_{dst}({s})"
    (lo, hi), (dlo, dhi) = INT_RANGE[src], INT_RANGE[dst]
    return f"({ELEMS[dst]}){s}" if dlo <= lo and hi <= dhi else f"nv_i32_{dst}((int32_t){s})"
def combine(op, a, b, ty): return arith("+", a, b, ty) if op == "sum" else f"({a} {'>' if op == 'rmax' else '<'} {b} ? {a} : {b})"
def start_value(op, ty): return "0" if op == "sum" else {"rmax": "-INFINITY", "rmin": "INFINITY"}[op] if ty in FLOATS else {"rmax": "(-2147483647 - 1)", "rmin": "2147483647"}[op]
def csize(d): return str(d) if isinstance(d, int) else d
def carr(P, n): return P.alias.get(n, n)
def clit(v, ty):
    if ty in FLOATS:
        s = repr(float(v)); s = s if "." in s or "e" in s else s + ".0"
        s += "f" if ty == "f32" else ""; return f"({s})" if v < 0 else s
    return "(-2147483647 - 1)" if v == -2**31 else f"({v})" if v < 0 else str(v)
def arith(o, a, b, ty): return f"{a} {o} {b}" if ty in FLOATS else f"(int32_t)((uint32_t){a} {o} (uint32_t){b})"

HELPERS = """static NV_FN int64_t nv_clampi(int64_t v, int64_t hi) { return v < 0 ? 0 : v > hi ? hi : v; }
static NV_FN int32_t nv_f32_i32(float v) { return v != v ? 0 : v <= -2147483648.0f ? (-2147483647 - 1) : v >= 2147483648.0f ? 2147483647 : (int32_t)v; }
static NV_FN int32_t nv_f64_i32(double v) { return v != v ? 0 : v <= -2147483648.0 ? (-2147483647 - 1) : v >= 2147483647.0 ? 2147483647 : (int32_t)v; }
static NV_FN uint8_t nv_f32_u8(float v) { float w = v > 0.0f ? v : 0.0f; w = w < 255.0f ? w : 255.0f; return (uint8_t)(int32_t)w; }
static NV_FN uint8_t nv_f64_u8(double v) { double w = v > 0.0 ? v : 0.0; w = w < 255.0 ? w : 255.0; return (uint8_t)(int32_t)w; }
static NV_FN uint8_t nv_i32_u8(int32_t v) { return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); }
static NV_FN int16_t nv_f32_i16(float v) { return v != v ? 0 : v <= -32768.0f ? -32768 : v >= 32767.0f ? 32767 : (int16_t)v; }
static NV_FN int16_t nv_f64_i16(double v) { return v != v ? 0 : v <= -32768.0 ? -32768 : v >= 32767.0 ? 32767 : (int16_t)v; }
static NV_FN int16_t nv_i32_i16(int32_t v) { return (int16_t)(v < -32768 ? -32768 : v > 32767 ? 32767 : v); }
static NV_FN uint16_t nv_f32_u16(float v) { float w = v > 0.0f ? v : 0.0f; w = w < 65535.0f ? w : 65535.0f; return (uint16_t)(int32_t)w; }
static NV_FN uint16_t nv_f64_u16(double v) { double w = v > 0.0 ? v : 0.0; w = w < 65535.0 ? w : 65535.0; return (uint16_t)(int32_t)w; }
static NV_FN uint16_t nv_i32_u16(int32_t v) { return (uint16_t)(v < 0 ? 0 : v > 65535 ? 65535 : v); }
typedef union { float f; uint32_t u; } nv_f32_bits;
#ifdef __CUDA_ARCH__
/* NVIDIA GPUs convert f16 with one instruction, rounding to the nearest value like the code below */
static NV_FN float nv_f16_f32(uint16_t h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
static NV_FN uint16_t nv_f32_f16(float f) { uint16_t h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
#else
static NV_FN float nv_f16_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 0x3ff; nv_f32_bits b;
    if (e == 31) b.u = s | 0x7f800000 | (m << 13);
    else if (e) b.u = s | ((e + 112) << 23) | (m << 13);
    else if (!m) b.u = s;
    else { e = 113; while (!(m & 0x400)) { m <<= 1; e--; } b.u = s | (e << 23) | ((m & 0x3ff) << 13); }      /* a subnormal number */
    return b.f; }
static NV_FN uint16_t nv_f32_f16(float f) {
    nv_f32_bits b; b.f = f; uint32_t x = b.u, s = (x >> 16) & 0x8000, e = (x >> 23) & 0xff, m = x & 0x7fffff, h, r; int32_t E = (int32_t)e - 112;
    if (e == 255) return (uint16_t)(s | 0x7c00 | (m ? 0x200 | (m >> 13) : 0));                 /* infinity, or NaN (kept quiet) */
    if (E >= 31) return (uint16_t)(s | 0x7c00);                                                 /* too large: infinity */
    if (E <= 0) {                                                                                /* subnormal or zero */
        if (E < -10) return (uint16_t)s;
        m |= 0x800000; h = m >> (14 - E); r = m & ((1u << (14 - E)) - 1);
        if (r > (1u << (13 - E)) || (r == (1u << (13 - E)) && (h & 1))) h++;
        return (uint16_t)(s | h); }
    h = ((uint32_t)E << 10) | (m >> 13); r = m & 0x1fff;
    if (r > 0x1000 || (r == 0x1000 && (h & 1))) h++;                                             /* a carry may give infinity, which is right */
    return (uint16_t)(s | h); }
#endif
static NV_FN float nv_bf16_f32(uint16_t h) { nv_f32_bits b; b.u = (uint32_t)h << 16; return b.f; }
static NV_FN uint16_t nv_f32_bf16(float f) {
    nv_f32_bits b; b.f = f; uint32_t x = b.u;
    if ((x & 0x7fffffff) > 0x7f800000) return (uint16_t)((x >> 16) | 0x40);                     /* NaN, kept quiet */
    return (uint16_t)((x + 0x7fff + ((x >> 16) & 1)) >> 16); }
/* f64 to f32 rounded "to odd": a following rounding to 16 bits then gives the same result as rounding the f64 value directly */
static NV_FN float nv_f64_odd(double v) {
    nv_f32_bits b; b.f = (float)v;
    if (fabs((double)b.f) > fabs(v)) b.u -= 1;              /* it was rounded away from zero: take the neighbour towards zero */
    if ((double)b.f != v && v == v) b.u |= 1;               /* inexact: make the last bit 1 */
    return b.f; }
static NV_FN uint16_t nv_f64_f16(double v) { return nv_f32_f16(nv_f64_odd(v)); }
static NV_FN uint16_t nv_f64_bf16(double v) { return nv_f32_bf16(nv_f64_odd(v)); }
typedef union { float f; int32_t i; } nv_bits;
static NV_FN float nv_pow2f(int32_t n) { nv_bits b; b.i = (n + 127) << 23; return b.f; }
static NV_FN float nv_expf(float x) {
    float y = x < -104.0f ? -104.0f : x > 89.0f ? 89.0f : x, n = rintf(y * 1.44269504f), r = fmaf(n, -0.693145752f, y), p = 0.00139506022f; int32_t i, h;
    r = fmaf(n, -1.42860677e-06f, r); p = fmaf(p, r, 0.00836895313f); p = fmaf(p, r, 0.041666206f); p = fmaf(p, r, 0.166665182f); p = fmaf(p, r, 0.5f);
    p = fmaf(p, r * r, r) + 1.0f; i = (int32_t)n; h = i >> 1; return p * nv_pow2f(h) * nv_pow2f(i - h); }
static NV_FN float nv_logf(float x) {
    float s = x < 1.17549435e-38f ? 8388608.0f : 1.0f, m, e, p = -0.133117318f, r; nv_bits b; int32_t k; b.f = x * s; k = (b.i - 0x3f2aaaab) & (int32_t)0xff800000; b.i -= k;
    m = b.f - 1.0f; e = (float)(k >> 23) - (s != 1.0f ? 23.0f : 0.0f); p = fmaf(p, m, 0.140062287f); p = fmaf(p, m, -0.120781519f); p = fmaf(p, m, 0.140008241f);
    p = fmaf(p, m, -0.166895032f); p = fmaf(p, m, 0.200107709f); p = fmaf(p, m, -0.249995068f); p = fmaf(p, m, 0.333332092f); p = fmaf(p, m, -0.5f);
    r = fmaf(p, m * m, e * 1.42860677e-06f) + m; r = fmaf(e, 0.693145752f, r); b.i = 0x7f800000;
    return x > 0.0f && x < b.f ? r : x == 0.0f ? -b.f : x < 0.0f ? b.f - b.f : x; }
/* atan2 without branches, so the CPU can do 8 at once: the same formulas as atan2f in nova_include/math_stub.h
   (polynomial from the Cephes Math Library, Copyright 1984, 1987, 1989, 1992 by Stephen L. Moshier: see LICENSE-THIRD-PARTY.md). */
static NV_FN float nv_atan2f(float y, float x) {
    float ax = __builtin_fabsf(x), ay = __builtin_fabsf(y), n = ax < ay ? ax : ay, d = ax < ay ? ay : ax, inf = __builtin_inff();
    float t = d == 0.0f ? 0.0f : n == inf ? 1.0f : n / d; int big = t > 0.414213562f;
    float u = big ? (t - 1.0f) / (t + 1.0f) : t, z = u * u;
    float p = __builtin_fmaf(__builtin_fmaf(__builtin_fmaf(0.0805374449538f, z, -0.138776856032f), z, 0.199777106478f), z, -0.333329491539f);
    float a = (big ? 0.785398185f : 0.0f) + (__builtin_fmaf(p * z, u, u) + (big ? -2.18556941e-08f : 0.0f));
    a = ay > ax ? (1.57079637f - a) + -4.37113883e-08f : a;
    a = __builtin_signbit(x) ? (3.14159274f - a) + -8.74227766e-08f : a;
    a = __builtin_copysignf(a, y);
    return x != x || y != y ? x + y : a; }
/* Scatter (out[k] += v, max= v, min= v). nv_put_*: one thread's own copy; nv_at_*: a place that other threads may change at the same time.
   NaN never wins max= or min=, and -0 counts as smaller than +0, so the result doesn't depend on the order. */
typedef union { double f; uint64_t u; } nv_f64_bits;
static NV_FN int32_t nv_key_f32(float v) { nv_f32_bits b; b.f = v; int32_t s = (int32_t)b.u; return s < 0 ? s ^ 0x7fffffff : s; }
static NV_FN int64_t nv_key_f64(double v) { nv_f64_bits b; b.f = v; int64_t s = (int64_t)b.u; return s < 0 ? s ^ 0x7fffffffffffffffLL : s; }
static NV_FN void nv_put_sum_f32(float* p, float v) { *p = *p + v; }
static NV_FN void nv_put_sum_f64(double* p, double v) { *p = *p + v; }
static NV_FN void nv_put_sum_i32(int32_t* p, int32_t v) { *p = (int32_t)((uint32_t)*p + (uint32_t)v); }
static NV_FN void nv_put_rmax_f32(float* p, float v) { float c = *p; if (__builtin_expect(v >= c, 0)) { nv_f32_bits a, b; a.f = v; b.f = c; a.u &= b.u; *p = v > c ? v : a.f; } }
static NV_FN void nv_put_rmin_f32(float* p, float v) { float c = *p; if (__builtin_expect(v <= c, 0)) { nv_f32_bits a, b; a.f = v; b.f = c; a.u |= b.u; *p = v < c ? v : a.f; } }
static NV_FN void nv_put_rmax_f64(double* p, double v) { double c = *p; if (__builtin_expect(v >= c, 0)) { nv_f64_bits a, b; a.f = v; b.f = c; a.u &= b.u; *p = v > c ? v : a.f; } }
static NV_FN void nv_put_rmin_f64(double* p, double v) { double c = *p; if (__builtin_expect(v <= c, 0)) { nv_f64_bits a, b; a.f = v; b.f = c; a.u |= b.u; *p = v < c ? v : a.f; } }
static NV_FN void nv_put_rmax_i32(int32_t* p, int32_t v) { if (v > *p) *p = v; }
static NV_FN void nv_put_rmin_i32(int32_t* p, int32_t v) { if (v < *p) *p = v; }
static NV_FN void nv_at_sum_i32(int32_t* p, int32_t v) { __atomic_fetch_add((uint32_t*)p, (uint32_t)v, __ATOMIC_RELAXED); }
#ifdef __CUDA_ARCH__
static NV_FN void nv_at_sum_f32(float* p, float v) { __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
static NV_FN void nv_at_sum_f64(double* p, double v) { __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
static NV_FN void nv_at_rmax_i32(int32_t* p, int32_t v) { __atomic_fetch_max(p, v, __ATOMIC_RELAXED); }
static NV_FN void nv_at_rmin_i32(int32_t* p, int32_t v) { __atomic_fetch_min(p, v, __ATOMIC_RELAXED); }
/* decimals: positive values compare like signed whole numbers, negative ones in the reverse order of unsigned ones */
static NV_FN void nv_at_rmax_f32(float* p, float v) { nv_f32_bits b; b.f = v; if (v != v) return;
    if (b.u >> 31) __atomic_fetch_min((uint32_t*)p, b.u, __ATOMIC_RELAXED); else __atomic_fetch_max((int32_t*)p, (int32_t)b.u, __ATOMIC_RELAXED); }
static NV_FN void nv_at_rmin_f32(float* p, float v) { nv_f32_bits b; b.f = v; if (v != v) return;
    if (b.u >> 31) __atomic_fetch_max((uint32_t*)p, b.u, __ATOMIC_RELAXED); else __atomic_fetch_min((int32_t*)p, (int32_t)b.u, __ATOMIC_RELAXED); }
static NV_FN void nv_at_rmax_f64(double* p, double v) { nv_f64_bits b; b.f = v; if (v != v) return;
    if (b.u >> 63) __atomic_fetch_min((uint64_t*)p, b.u, __ATOMIC_RELAXED); else __atomic_fetch_max((int64_t*)p, (int64_t)b.u, __ATOMIC_RELAXED); }
static NV_FN void nv_at_rmin_f64(double* p, double v) { nv_f64_bits b; b.f = v; if (v != v) return;
    if (b.u >> 63) __atomic_fetch_max((uint64_t*)p, b.u, __ATOMIC_RELAXED); else __atomic_fetch_min((int64_t*)p, (int64_t)b.u, __ATOMIC_RELAXED); }
#else
/* CPUs: compare and swap, until no other thread changed the place in between */
#define NV_CAS(name, T, U, B, step, skip) static NV_FN void name(T* p, T v) { B o, n; o.u = __atomic_load_n((U*)p, __ATOMIC_RELAXED); \
    do { if (skip) return; step; } while (!__atomic_compare_exchange_n((U*)p, &o.u, n.u, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)); }
NV_CAS(nv_at_sum_f32, float, uint32_t, nv_f32_bits, n.f = o.f + v, 0)
NV_CAS(nv_at_sum_f64, double, uint64_t, nv_f64_bits, n.f = o.f + v, 0)
NV_CAS(nv_at_rmax_f32, float, uint32_t, nv_f32_bits, n.f = v, !(v == v && nv_key_f32(v) > nv_key_f32(o.f)))
NV_CAS(nv_at_rmin_f32, float, uint32_t, nv_f32_bits, n.f = v, !(v == v && nv_key_f32(v) < nv_key_f32(o.f)))
NV_CAS(nv_at_rmax_f64, double, uint64_t, nv_f64_bits, n.f = v, !(v == v && nv_key_f64(v) > nv_key_f64(o.f)))
NV_CAS(nv_at_rmin_f64, double, uint64_t, nv_f64_bits, n.f = v, !(v == v && nv_key_f64(v) < nv_key_f64(o.f)))
typedef union { int32_t f; uint32_t u; } nv_i32_bits;
NV_CAS(nv_at_rmax_i32, int32_t, uint32_t, nv_i32_bits, n.f = v, !(v > o.f))
NV_CAS(nv_at_rmin_i32, int32_t, uint32_t, nv_i32_bits, n.f = v, !(v < o.f))
#endif
"""

def groups(P, stored):
    """Put stored arrays in one loop when they have the same size and don't need each other's neighbours. Matrix multiplications stay alone, for the matrix engine."""
    gs = []; alone = False
    for n in [x for x in P.order if x in stored]:
        if n in P.scatter:        # every output of one += / max= / min= kernel is done in one pass over its positions
            if gs and gs[-1][0] in P.scatter and P.funcs[gs[-1][0]][0] is P.funcs[n][0]: gs[-1].append(n)
            else: gs.append([n])
            alone = True; continue
        b = Body(P, stored); d = P.arr[n].dims; 
        idx = start(b, d); inst, ivs, e = P.funcs[n]; b.ex(e, inst, dict(zip(ivs, idx)))
        before, alone = alone, bool(as_matmul(P, stored, n))
        if gs and not alone and not before and P.arr[gs[-1][0]].dims == d and all(same and not long_loop(P, m) for m, same in b.loads if m in gs[-1]): gs[-1].append(n)
        else: gs.append([n])
    return gs
def start(b, dims):
    for k, d in enumerate(dims): b.ext[f"nv_i{k}"] = d
    return [Idx(f"nv_i{k}") for k in range(len(dims))]
def body(P, stored, g, inner=None, scratch=(), simd=False):
    b = Body(P, stored, inner, scratch); b.simd = simd; b.group = set(g); idx = start(b, P.arr[g[0]].dims); vals = []
    for n in g:
        inst, ivs, e = P.funcs[n]; vals.append((n, b.ex(e, inst, dict(zip(ivs, idx)))))
    for n, v in vals:
        flat = f"nv_i0 - nv_r_{n}" if n in scratch else "nv_i0"
        for k, d in enumerate(P.arr[n].dims[1:], 1): flat = f"({flat}) * {csize(d)} + nv_i{k}"
        b.lines[0].append(f"{carr(P, n)}[{flat}] = {v};")
    return b
STREAM = """#include <string.h>
#include <unistd.h>
/* Large outputs are written past the caches ("streaming"). A normal write first reads the old values from memory, which is a third of the work when memory is the limit. */
#ifdef __AVX__
typedef float nv_v8 __attribute__((vector_size(32), aligned(1), may_alias));       /* not <immintrin.h>: it doubles the compile time */
static inline double nv_far(void) { long c = sysconf(_SC_LEVEL3_CACHE_SIZE); return c > 8388608 ? 2.0 * (double)c : 16777216.0; }       /* larger outputs don't stay in the caches anyway */
static void nv_stream(void* to, const void* from, size_t n) {
    char* d = to; const char* s = from; size_t k = (32 - ((uintptr_t)d & 31)) & 31; if (k > n) k = n;
    memcpy(d, s, k);
    for (; k + 32 <= n; k += 32) __builtin_ia32_movntps256((float*)(d + k), *(const nv_v8*)(s + k));
    memcpy(d + k, s + k, n - k); __builtin_ia32_sfence();
}
#else
static inline double nv_far(void) { return INFINITY; }
static inline void nv_stream(void* to, const void* from, size_t n) { memcpy(to, from, n); }
#endif
"""
def scatter_body(P, stored, g, cls=None):
    """A += / max= / min= step: the code for one position, its sizes, and for every output (name, operation, C type, condition, flat index, value).
    Places outside the array are skipped: the condition checks them."""
    inst = P.funcs[g[0]][0]; names = list(inst.k.ivs); sizes = [inst.d(inst.k.ivs[v]) for v in names]
    b = (cls or Body)(P, stored); b.group = set(); env = dict(zip(names, start(b, sizes))); outs = []
    for n in g:
        e = P.funcs[n][2]; op, ix = P.scatter[n]; dims = P.arr[n].dims; v = b.ex(e, inst, env); ks = [b.ex(x, inst, env) for x in ix]
        cond = " && ".join(f"{k} >= 0 && (int64_t){k} < {csize(d)}" for k, d in zip(ks, dims)); flat = f"(int64_t){ks[0]}"
        for k, d in zip(ks[1:], dims[1:]): flat = f"({flat}) * {csize(d)} + {k}"
        outs.append((n, op, P.arr[n].elem, cond, flat, v))
    return b, sizes, outs
def count(P, n): return " * ".join(f"(size_t){csize(d)}" for d in P.arr[n].dims)

def long_loop(P, n):
    """Does array n need a long loop, such as a sum over a whole row? The size of that loop, or None."""
    inst, _, e = P.funcs[n]
    for x in walk(inst, e):
        if x.op in REDUCE.values():
            hi = inst.d(x.val[2])
            if not isinstance(hi, int) or hi - x.val[1] > 16: return hi
def must_keep(P):
    """Temporaries that every version stores. Without this, each result would repeat a whole sum. Results of += / max= / min= are always stored."""
    return frozenset(n for n in P.temps if n in P.scatter or long_loop(P, n))

def default_plan(P):
    """Without tuning: keep a temporary in memory only when several neighbours of it are read, or when the matrix engine needs it."""
    keep = []; every = set(P.outs) | set(P.temps)
    for n in P.order:
        m = as_matmul(P, every, n)
        if m: keep += [x for x in (n, *m[:2], m[3]) if x in P.temps]
    for n in P.temps:
        pts = set()
        for m, (inst, ivs, e) in P.funcs.items():
            if m in P.order and n in inst.reads:
                for x in walk(inst, e):
                    if x.op == "read" and inst.arr[x.val[0]] == n and any(i.op != "var" for i in x.a): pts.add(id(x))
        if pts: keep.append(n)
    return frozenset(keep) | must_keep(P)
def walk(inst, e):
    yield e
    for x in e.a: yield from walk(inst, x)
    if e.op == "var" and e.val in inst.k.locals: yield from walk(inst, inst.k.locals[e.val])

def signature(P, name, cuda=False):
    a = [f"int64_t {d}" for d in P.dims]
    for n, t in P.params.items():
        a.append(f"{t_c(t)} {n}" if isinstance(t, str) else f"{'' if t.mut else 'const '}{t_c(t)}* {'__restrict__' if cuda else 'restrict'} {n}")
    return f"int {name}({', '.join(a)})"
def t_c(t): return ELEMS[t if isinstance(t, str) else t.elem]

def checks(P, cuda=False):
    L = [f"if ({d} < 1 || {d} > 1073741824) return 1;" for d in P.dims]
    for t in P.arr.values():
        if len(t.dims) > 1: L.append(f"if ({' * '.join(f'(double){csize(d)}' for d in t.dims)} > 1e12) return 1;")
    L = list(dict.fromkeys(L)); A = [(n, t) for n, t in P.params.items() if isinstance(t, ArrT)]
    L += [f"if (!{n}) return 2;" for n, _ in A]
    for (a, ta), (b, tb) in itertools.combinations(A, 2):
        if (ta.mut or tb.mut) and (ta.loc == tb.loc or not cuda):
            L.append(f"if ((uintptr_t){a} < (uintptr_t)({b} + {count(P, b)}) && (uintptr_t){b} < (uintptr_t)({a} + {count(P, a)})) return 3;")
    return L

def margins(P, stored, gs):
    """Extra rows each temporary needs around a band of rows, or None if bands don't apply. The matrix engine needs whole arrays."""
    if any(len(g) == 1 and as_matmul(P, stored, g[0]) for g in gs) or P.scatter: return None
    outs = set(P.outs); H = P.arr[gs[0][0]].dims[0]; need = {g[0]: [0, 0] for g in gs}
    if all(n in outs for g in gs for n in g) or any(len(P.arr[n].dims) != 2 or P.arr[n].dims[0] != H for g in gs for n in g): return None
    home = {n: g[0] for g in gs for n in g}
    for g in reversed(gs):
        lo, hi = need[g[0]]
        if (lo or hi) and any(n in outs for n in g): return None
        for n, far in body(P, stored, g).rows:
            if n not in home or n in g: continue
            if far is None or n in outs: return None
            m = need[home[n]]; m[0] = max(m[0], lo - far[0]); m[1] = max(m[1], hi + far[1])
    return need

def as_matmul(P, stored, n):
    """If array n is a matrix multiplication of two arrays in memory, return (a, b, [rows, inner, columns], c). c: an array that is added to every row, or None."""
    inst, ivs, e = P.funcs[n]; t = P.arr[n]
    if n in P.scatter: return None
    while e.op == "var" and e.val in inst.k.locals: e = inst.k.locals[e.val]
    c = None
    if e.op == "bin" and e.val == "+" and len(ivs) == 2:
        for s, v in (e.a, e.a[::-1]):
            while s.op == "var" and s.val in inst.k.locals: s = inst.k.locals[s.val]
            if s.op == "sum" and v.op == "read" and [i.val if i.op == "var" else None for i in v.a] == [ivs[1]] and not inst.k.arrays[v.val[0]].mut: e, c = s, inst.arr[v.val[0]]; break
        if c is not None and ((c in P.funcs and c not in stored) or P.arr[c].elem != t.elem or P.arr[c].dims[0] != t.dims[1]): return None
    if e.op != "sum" or len(ivs) != 2 or t.elem not in FLOATS: return None
    k, lo, hi = e.val; m = e.a[0]; hi = inst.d(hi)
    if lo != 0 or m.op != "bin" or m.val != "*" or (isinstance(hi, int) and hi <= 16): return None
    names = [[i.val if i.op == "var" else None for i in x.a] if x.op == "read" and not inst.k.arrays[x.val[0]].mut else None for x in m.a]
    want = [[ivs[0], k], [k, ivs[1]]]
    if names != want: m, names = E("bin", m.a[::-1], "*"), names[::-1]
    if names != want: return None
    a, b = (inst.arr[x.val[0]] for x in m.a)
    if any(x in P.funcs and x not in stored for x in (a, b)) or P.arr[a].elem != t.elem or P.arr[a].dims[1] != hi or P.arr[b].dims[0] != hi: return None
    return a, b, [t.dims[0], hi, t.dims[1]], c

ROW_HOIST = COL_TABLES = True
def column_work(lines, iv, outer):
    """Values in a loop body that depend only on the column iv and take real work (floor, conversions, functions): calculated once per column
    into a table before the loop, then read from it. Returns (the C types and lines that fill the tables, the new body), or None.
    Memory reads and whole-number divisions never move, so filling the tables can't fail."""
    col, other, kept, need = {}, set(outer), [], []
    depth = 0
    for l in lines:
        m = re.match(r"const ([\w ]+?) (nv_\w+) = (.*);$", l)
        if depth == 0 and m:
            ty, v, ex = m.groups(); names = set(re.findall(r"nv_\w+", ex))
            movable = "[" not in ex and not ("int" in ty and re.search(r"[/%]", ex))
            if movable and not names & other and names & ({iv} | set(col)): col[v] = (ty, l); continue
        if m: other.add(m.group(2))
        else: other.update(re.findall(r"^\s*(?:const )?[\w ]+? (nv_\w+) =", l))
        kept.append(l); depth += l.count("{") - l.count("}")
    used = [v for v in col if any(re.search(rf"\b{v}\b", l) for l in kept)]
    if not used or not any(re.search(r"\b(?!int|float|double|uint|int64_t|int32_t)[a-z_]\w*\(", col[v][1].split("=", 1)[1]) for v in col): return None
    fill = [col[v][1] for v in col] + [f"nv_t_{v}[{iv}] = {v};" for v in used]
    body = [f"const {col[v][0]} {v} = nv_t_{v}[{iv}];" for v in used] + kept
    return [(col[v][0], v) for v in used], fill, body
def row_work(lines, iv):
    """Split a loop body into the lines that don't depend on the loop variable iv (done once, before the loop) and the rest.
    Only constant definitions outside inner loops move; everything they need moves with them or was defined before the body."""
    dep, once, each, depth = {iv}, [], [], 0
    for l in lines:
        m = re.match(r"const \w+ (nv_\w+) = (.*);$", l)
        if depth == 0 and m and not set(re.findall(r"nv_\w+", m.group(2))) & dep: once.append(l); continue
        dep.update(re.findall(r"^\s*(?:const )?[\w ]+? (nv_\w+) =", l)); each.append(l); depth += l.count("{") - l.count("}")
    return once, each

def emit_c(P, plan=None, threads=0, band=None, mm=()):
    """band: rows worked on at a time, so temporaries stay in the CPU cache (0 = whole arrays, None = automatic).
    mm: settings of the matrix engine and of adding steps. For tests: stream=1 always writes past the caches, 0 never; block=0 never adds block by block."""
    plan = default_plan(P) if plan is None else frozenset(plan); mm = dict(mm); spread, far, block = mm.pop("scatter", 0), mm.pop("stream", None), mm.pop("block", 1); mm = tuple(mm.items())
    stored = set(P.outs) | set(plan); L = []; w = L.append; gs = groups(P, stored)
    band = 32 if band is None else band; need = margins(P, stored, gs) if band else None
    if need is None: band = 0
    w("// Generated by Nova. Return codes: 0 ok, 1 bad size, 2 missing array, 3 output overlaps another array, 4 out of memory.")
    w("#define _GNU_SOURCE\n#include <stdint.h>\n#include <stdlib.h>\n#include <math.h>\n#include <omp.h>\n#define NV_FN inline\n" + HELPERS); head = len(L)
    w(signature(P, f"nova_{P.name}") + " {")
    for l in checks(P): w("    " + l)
    muls = {g[0]: as_matmul(P, stored, g[0]) for g in gs if len(g) == 1}; tys = {P.arr[n].elem for n, m in muls.items() if m}
    if len(tys) == 1:       # the engine goes before the function
        at = next(i for i, x in enumerate(L) if x.startswith(f"int nova_{P.name}(")); L.insert(at, matmul_gen.engine(*tys, threads=threads, **dict(mm)))
    else: muls = {}
    heap = [n for n in P.order if n in stored and n not in P.outs]; home = {n: g[0] for g in gs for n in g}
    par = f" num_threads({threads})" if threads else ""; many = threads or "omp_get_max_threads()"
    for n in heap: w(f"    {t_c(P.arr[n])}* {n} = NULL;")
    w("    int nv_rc = 4;")
    if band:
        H, W = map(csize, P.arr[gs[0][0]].dims); work = f"(double){H} * (double){W} > 32768"
        w(f"    const int nv_T = ({work}) ? {threads or 'omp_get_max_threads()'} : 1;")
        size = {n: f"(size_t){band + sum(need[home[n]])} * (size_t){csize(P.arr[n].dims[1])} + 64" for n in heap}
        for n in heap: w(f"    if (!({n} = malloc((size_t)nv_T * ({size[n]}) * sizeof(*{n})))) goto nv_end;")
    else:
        for n in heap: w(f"    if (!({n} = malloc({count(P, n)} * sizeof(*{n})))) goto nv_end;")
    def group(g, ind, rows=None):
        dims = P.arr[g[0]].dims; r = len(dims); iv = f"nv_i{r-1}"; N = csize(dims[-1]); scratch = heap if band else ()
        later = {m for h in gs if h is not g for n in h for m in P.funcs[n][0].reads}; past = [n for n in g if n in P.outs and n not in later] if r > 1 and far != 0 else []
        mid = body(P, stored, g, iv, scratch, True); split = mid.lo < 0 or mid.hi > 0; edge = body(P, stored, g, None, scratch, True) if split else None
        total = " * ".join(f"(double){csize(d)}" for d in dims + mid.axis_work[:1]); inside = any("#pragma" in l for l in mid.lines[0])
        w(f"{ind}{{ // {', '.join(g)}")
        if past and not inside:
            size = " + ".join(f"(double)({count(P, n)} * sizeof({t_c(P.arr[n])}))" for n in past)          # with one thread, memory is not the limit
            w(f"{ind}const int nv_past = {1 if far else f'{many} > 1 && {size} > nv_far()'};")
        tab = column_work(mid.lines[0], iv, [f"nv_i{k}" for k in range(r-1)]) if COL_TABLES and r > 1 and not rows and not band else None
        if tab:
            tys, fill, mid.lines[0] = tab
            for ty, v in tys: w(f"{ind}{ty}* nv_t_{v} = malloc((size_t){N} * sizeof({ty}));")
            w(f"{ind}if ({' || '.join(f'!nv_t_{v}' for _, v in tys)}) {{ {' '.join(f'free(nv_t_{v});' for _, v in tys)} goto nv_end; }}")
            w(f"{ind}for (int64_t {iv} = 0; {iv} < {N}; {iv}++) {{"); [w(ind + "    " + l) for l in fill]; w(ind + "}")
        if split: w(f"{ind}const int64_t nv_a = {-mid.lo} < {N} ? {-mid.lo} : {N}; const int64_t nv_b = {N} - {mid.hi} > nv_a ? {N} - {mid.hi} : nv_a;")
        if r > 1 and not rows: w(f"{ind}#pragma omp parallel for{' collapse(2)' if r > 2 else ''} schedule(static){par} if ({total} > 32768)")
        for k in range(r-1):
            a, b = rows if rows else ("0", csize(dims[k]))
            w(f"{ind}for (int64_t nv_i{k} = {a}; nv_i{k} < {b}; nv_i{k}++) {{"); ind += "    "
        def loop(a, b, bd, pragma):
            once, each = row_work(bd.lines[0], iv) if r > 1 and ROW_HOIST else ([], bd.lines[0])
            if once: w(f"{ind}if ({a} < {b}) {{"); [w(ind + "    " + l) for l in once]
            if bd is mid and past and not inside: blocks(a, b, each)
            if pragma: w(f"{ind}#pragma omp {pragma}")
            w(f"{ind}for (int64_t {iv} = {a}; {iv} < {b}; {iv}++) {{")
            for l in each: w(ind + "    " + l)
            w(ind + "}")
            if once: w(f"{ind}}}")
        def blocks(a, b, each):
            """The same loop in blocks of 1024: the outputs go to a small buffer in the cache first, and from there past the caches to memory."""
            to = {}
            for n in past: l = next(l for l in each if l.startswith(f"{carr(P, n)}[") and "] = " in l); to[n] = l[:l.index("] = ") + 1]
            at = {n: re.sub(iv + r"\b", "nv_x", t) for n, t in to.items()}
            w(f"{ind}if (nv_past) for (int64_t nv_x = {a}; nv_x < {b}; nv_x += 1024) {{\n{ind}    const int64_t nv_e = nv_x + 1024 < {b} ? nv_x + 1024 : {b};")
            for n in past: w(f"{ind}    {t_c(P.arr[n])} nv_w_{n}[1024] __attribute__((aligned(64)));")
            w(f"{ind}    #pragma omp simd\n{ind}    for (int64_t {iv} = nv_x; {iv} < nv_e; {iv}++) {{")
            for l in each:
                for n in past: l = f"nv_w_{n}[{iv} - nv_x]" + l[len(to[n]):] if l.startswith(to[n] + " = ") else l
                w(f"{ind}        {l}")
            w(f"{ind}    }}")
            for n in past: w(f"{ind}    nv_stream(&{at[n]}, nv_w_{n}, (size_t)(nv_e - nv_x) * sizeof({t_c(P.arr[n])}));")
            w(f"{ind}}} else")
        if split: loop("0", "nv_a", edge, None)
        loop("nv_a" if split else "0", "nv_b" if split else N, mid, (None if inside else "simd") if r > 1 else f"parallel for{'' if inside else ' simd'} schedule(static){par} if ({total} > 32768)")
        if split: loop("nv_b", N, edge, None)
        for k in range(r-1): ind = ind[4:]; w(ind + "}")
        if tab: [w(f"{ind}free(nv_t_{v});") for _, v in tab[0]]
        w(ind + "}")
    def add_blocks(b, sizes, outs, ct, ind):
        """A faster loop for few places (statistics by zone, histograms), when each thread adds to its own copy. Blocks of 512 positions: first all places and values
        (with wide instructions), then the adding. Two things save time there, and neither changes a result:
        - 16 positions in a row that belong to one place, such as cells of one zone, are added in registers, decimals in their usual order. Otherwise every addition waits for the one before to reach the cache.
        - counts and sums of whole numbers take turns between 4 tables, for the same reason."""
        r = len(sizes); iv = f"nv_i{r-1}"; places = list(dict.fromkeys((c, f) for _, _, _, c, f, _ in outs))
        if len(places) > 1: return None
        ints = [n for n, op, ty, *_ in outs if (op, ty) == ("sum", "i32")]; var = {n: bool(re.match(r"nv_\w+$", v)) for n, _, _, _, _, v in outs}; L = []; w = lambda t: L.append(ind + t)
        size = " && ".join(f"{count(P, n)} <= 4096" for n, *_ in outs); w(f"const int nv_few = (nv_P || nv_m == 1) && {size};")
        for n in ints: w(f"int32_t* nv_f_{n} = nv_few ? calloc(3 * ({count(P, n)} + 32), sizeof(int32_t)) : NULL;")
        w(f"if (nv_few{''.join(f' && nv_f_{n}' for n in ints)}) {{")
        for n in ints: w(f"    const size_t nv_h_{n} = {count(P, n)} + 32; int32_t* const nv_l_{n}[4] = {{nv_o_{n}, nv_f_{n} + 32, nv_f_{n} + 32 + nv_h_{n}, nv_f_{n} + 32 + 2 * nv_h_{n}}};")
        w("    int32_t nv_ix[512] __attribute__((aligned(64)));")
        for n, _, ty, _, _, v in outs:
            if var[n]: w(f"    {ct[n]} nv_v_{n}[512] __attribute__((aligned(64)));")
        w("    for (int64_t nv_r = nv_a / nv_L; nv_r * nv_L < nv_b; nv_r++) {       // rows")
        if r > 1: w("        int64_t nv_z = nv_r;")
        for k in range(r-2, -1, -1): w(f"        const int64_t nv_i{k} = {f'nv_z % {csize(sizes[k])}; nv_z /= {csize(sizes[k])}' if k else 'nv_z'};")
        w("        const int64_t nv_c0 = nv_r * nv_L < nv_a ? nv_a - nv_r * nv_L : 0, nv_c1 = nv_b - nv_r * nv_L < nv_L ? nv_b - nv_r * nv_L : nv_L;")
        w("        for (int64_t nv_x = nv_c0; nv_x < nv_c1; nv_x += 512) {\n" + ind + "            const int nv_e = (int)(nv_c1 - nv_x < 512 ? nv_c1 - nv_x : 512);")
        w(f"            #pragma omp simd\n{ind}            for (int nv_j = 0; nv_j < nv_e; nv_j++) {{ const int64_t {iv} = nv_x + nv_j;")
        for l in b.lines[0]: w("                " + l)
        w(f"                nv_ix[nv_j] = {places[0][0]} ? (int32_t)({places[0][1]}) : -1;" + "".join(f" nv_v_{n}[nv_j] = {v};" for n, _, _, _, _, v in outs if var[n]))
        w("            }"); at = lambda n, v, j: f"nv_v_{n}[{j}]" if var[n] else v
        one = lambda j, t: "".join(f" nv_put_{op}_{ty}(&{f'nv_l_{n}[{t}]' if n in ints else f'nv_o_{n}'}[nv_k], {at(n, v, j)});" for n, op, ty, _, _, v in outs)
        w("            int nv_j = 0;\n" + ind + "            for (; nv_j + 16 <= nv_e; nv_j += 16) {\n" + ind + "                const int32_t nv_k0 = nv_ix[nv_j]; int nv_d = 0;")
        w("                #pragma omp simd reduction(|:nv_d)\n" + ind + "                for (int nv_u = 0; nv_u < 16; nv_u++) nv_d |= nv_ix[nv_j + nv_u] ^ nv_k0;")
        w("                if (!nv_d) {       // one place for all 16\n" + ind + "                    if (nv_k0 < 0) continue;")
        for n, op, ty, _, _, v in outs:
            x = at(n, v, "nv_j + nv_u"); o = f"nv_o_{n}[nv_k0]"; F = "for (int nv_u = 0; nv_u < 16; nv_u++)"
            if (op, ty) == ("sum", "i32"): w(f"                    {{ uint32_t nv_c = 0;\n{ind}                    #pragma omp simd reduction(+:nv_c)\n{ind}                    {F} nv_c += (uint32_t){x};\n{ind}                    nv_put_sum_i32(&{o}, (int32_t)nv_c); }}")
            elif op == "sum": w(f"                    {{ {ct[n]} nv_c = {o}; {F} nv_c = nv_c + {x}; {o} = nv_c; }}")
            else:         # equal values can be -0 and +0: then the exact rule decides, one by one
                c, name = (">", "max") if op == "rmax" else ("<", "min"); again = "" if ty == "i32" else f" if (nv_c == 0) {F} nv_put_{op}_{ty}(&{o}, {x}); else"
                w(f"                    {{ {ct[n]} nv_c = {start_value(op, ty)};\n{ind}                    #pragma omp simd reduction({name}:nv_c)\n{ind}                    {F} nv_c = {x} {c} nv_c ? {x} : nv_c;\n{ind}                   {again} nv_put_{op}_{ty}(&{o}, nv_c); }}")
        w("                } else for (int nv_u = 0; nv_u < 16; nv_u += 4) {")
        for t in range(4): w(f"                    {{ const int32_t nv_k = nv_ix[nv_j + nv_u + {t}]; if (nv_k >= 0) {{{one(f'nv_j + nv_u + {t}', t)} }} }}")
        w("                }\n" + ind + "            }"); w(f"            for (; nv_j < nv_e; nv_j++) {{ const int32_t nv_k = nv_ix[nv_j]; if (nv_k >= 0) {{{one('nv_j', 0)} }} }}")
        w("        }\n" + ind + "    }")
        for n in ints: w(f"    for (int nv_u = 1; nv_u < 4; nv_u++) for (size_t nv_q = 0; nv_q < {count(P, n)}; nv_q++) nv_put_sum_i32(&nv_o_{n}[nv_q], nv_l_{n}[nv_u][nv_q]);")
        w("}"); return "\n".join(L)
    def scatter(g, ind):
        """spread: 1 = each thread adds to its own copy, and the copies are added in thread order at the end (the same result every time);
        2 = all threads add to the outputs directly, with atomic operations; 0 = copies when they are small next to the work.
        The copies lie 128 bytes apart, so that no two threads write to the same cache line (false sharing made statistics of 11 zones 3 to 4 times slower).
        One thread alone needs neither copies nor atomic operations, which are about 5 times slower than plain ones.
        nv_n: the threads that really started, which can be fewer than nv_T (OMP_THREAD_LIMIT): only their copies are filled, and added.
        Each thread works on one run of positions, shared out evenly over all dimensions, so few long rows are no problem."""
        b, sizes, outs = scatter_body(P, stored, g); r = len(sizes); work = " * ".join(f"(double){csize(d)}" for d in sizes)
        total = " + ".join(f"(double)({count(P, n)})" for n in g); ct = {n: t_c(P.arr[n]) for n in g}
        w(f"{ind}{{ // {', '.join(g)}: += / max= / min=")
        w(f"{ind}const int nv_T = {work} > 32768 ? {threads or 'omp_get_max_threads()'} : 1;")
        for n, op, ty, *_ in outs:
            w(f"{ind}#pragma omp parallel for simd schedule(static){par} if ((double)({count(P, n)}) > 32768)")
            w(f"{ind}for (size_t nv_q = 0; nv_q < {count(P, n)}; nv_q++) {carr(P, n)}[nv_q] = {start_value(op, ty)};")
        own = {1: "1", 2: "0"}.get(spread, f"nv_T > 1 && (double)nv_T * ({total}) <= 0.5 * ({work}) + 65536.0 && (double)nv_T * ({total}) <= 3.4e7")
        w(f"{ind}const int nv_P = {own};")
        for n in g:
            w(f"{ind}const size_t nv_g_{n} = 128 / sizeof({ct[n]}), nv_w_{n} = {count(P, n)} + nv_g_{n};")
            w(f"{ind}{ct[n]}* nv_b_{n} = nv_P ? malloc((((size_t)nv_T - 1) * nv_w_{n} + nv_g_{n}) * sizeof({ct[n]})) : NULL;")
        w(f"{ind}if (nv_P && ({' || '.join(f'!nv_b_{n}' for n in g)})) {{ {' '.join(f'free(nv_b_{n});' for n in g)} goto nv_end; }}")
        w(f"{ind}int nv_n = 1;\n{ind}#pragma omp parallel num_threads(nv_T)\n{ind}{{\n{ind}    const int nv_t = omp_get_thread_num(), nv_m = omp_get_num_threads();\n{ind}    if (!nv_t) nv_n = nv_m;")
        w(f"{ind}    const int64_t nv_L = {csize(sizes[-1])}, nv_N = {' * '.join(f'(int64_t){csize(d)}' for d in sizes)}, nv_q0 = nv_N / nv_m, nv_q1 = nv_N % nv_m;")
        w(f"{ind}    const int64_t nv_a = nv_t * nv_q0 + (nv_t < nv_q1 ? nv_t : nv_q1), nv_b = nv_a + nv_q0 + (nv_t < nv_q1);")
        for n, op, ty, *_ in outs:
            w(f"{ind}    {ct[n]}* nv_o_{n} = nv_P && nv_t ? nv_b_{n} + (size_t)(nv_t - 1) * nv_w_{n} + nv_g_{n} : {carr(P, n)};")
            w(f"{ind}    if (nv_P && nv_t) for (size_t nv_q = 0; nv_q < {count(P, n)}; nv_q++) nv_o_{n}[nv_q] = {start_value(op, ty)};")
        quick = add_blocks(b, sizes, outs, ct, f"{ind}    ") if block and not any("#pragma" in l for l in b.lines[0]) else None
        if quick: w(quick)
        for kind in ("put", "at"):
            w(f"{ind}    {('else ' if quick else '') + 'if (nv_P || nv_m == 1)' if kind == 'put' else 'else'}")
            w(f"{ind}    for (int64_t nv_r = nv_a / nv_L; nv_r * nv_L < nv_b; nv_r++) {{       // rows")
            if r > 1: w(f"{ind}        int64_t nv_z = nv_r;")
            for k in range(r-2, -1, -1): w(f"{ind}        const int64_t nv_i{k} = {f'nv_z % {csize(sizes[k])}; nv_z /= {csize(sizes[k])}' if k else 'nv_z'};")
            w(f"{ind}        const int64_t nv_c0 = nv_r * nv_L < nv_a ? nv_a - nv_r * nv_L : 0, nv_c1 = nv_b - nv_r * nv_L < nv_L ? nv_b - nv_r * nv_L : nv_L;")
            w(f"{ind}    for (int64_t nv_i{r-1} = nv_c0; nv_i{r-1} < nv_c1; nv_i{r-1}++) {{")
            for l in b.lines[0]: w(f"{ind}        {l}")
            for n, op, ty, cond, flat, v in outs: w(f"{ind}        if ({cond}) nv_{kind}_{op}_{ty}(&nv_o_{n}[{flat}], {v});")
            w(f"{ind}    }}}}")
        if quick: [w(f"{ind}    free(nv_f_{n});") for n, op, ty, *_ in outs if (op, ty) == ("sum", "i32")]
        w(f"{ind}}}\n{ind}if (nv_P && nv_n > 1) {{")
        for n, op, ty, *_ in outs:
            w(f"{ind}    #pragma omp parallel for schedule(static) num_threads(nv_n) if ((double)({count(P, n)}) > 2048)")
            w(f"{ind}    for (size_t nv_q = 0; nv_q < {count(P, n)}; nv_q++) for (int nv_u = 0; nv_u < nv_n - 1; nv_u++) nv_put_{op}_{ty}(&{carr(P, n)}[nv_q], nv_b_{n}[(size_t)nv_u * nv_w_{n} + nv_g_{n} + nv_q]);")
        w(f"{ind}}}\n{ind}{' '.join(f'free(nv_b_{n});' for n in g)}\n{ind}}}")
    if band:
        w("    #pragma omp parallel num_threads(nv_T)\n    {")
        for n in heap: w(f"        {t_c(P.arr[n])}* restrict nv_s_{n} = {n} + (size_t)omp_get_thread_num() * ({size[n]});")
        w(f"        #pragma omp for schedule(static)\n        for (int64_t nv_y = 0; nv_y < {H}; nv_y += {band}) {{")
        for n in heap: w(f"            {t_c(P.arr[n])}* restrict {n} = nv_s_{n};")
        for n in heap: w(f"            const int64_t nv_r_{n} = nv_y > {need[home[n]][0]} ? nv_y - {need[home[n]][0]} : 0;")
        for g in gs:
            lo, hi = need[g[0]]
            group(g, "            ", (f"nv_y > {lo} ? nv_y - {lo} : 0", f"(nv_y + {band+hi} < {H} ? nv_y + {band+hi} : {H})"))
        w("        }\n    }")
    else:
        w("    {")
        for n in heap: w(f"    {t_c(P.arr[n])}* restrict nv_s_{n} = {n};")
        if heap: w("    {")
        for n in heap: w(f"    {t_c(P.arr[n])}* restrict {n} = nv_s_{n};")
        for g in gs:
            m = muls.get(g[0])
            if m: w(f"    if (nv_matmul({', '.join(map(csize, m[2]))}, {carr(P, m[0])}, {carr(P, m[1])}, {carr(P, g[0])})) goto nv_end;")
            if m and m[3]: n, _, c = map(csize, m[2]); w(f"    _Pragma(\"omp parallel for\") for (int64_t nv_i = 0; nv_i < {n}; nv_i++) for (int64_t nv_j = 0; nv_j < {c}; nv_j++) {carr(P, g[0])}[nv_i * {c} + nv_j] += {carr(P, m[3])}[nv_j];")
            if not m: scatter(g, "    ") if g[0] in P.scatter else group(g, "    ")
        w("    }" + ("}" if heap else ""))
    w("    nv_rc = 0;")
    if heap or any(muls.values()) or any("goto nv_end" in l for l in L): w("nv_end:")
    for n in heap: w(f"    free({n});")
    w("    return nv_rc;\n}")
    if any("nv_past" in l for l in L): L.insert(head, STREAM)
    return "\n".join(L)

CUDA_HEAD = """// Generated by Nova for NVIDIA GPUs.
// Return codes: 0 ok, 1 bad size, 2 missing array, 3 output overlaps another array, 4 CUDA error.
#include <stdint.h>
#include <math.h>
#ifdef NOVA_EMULATE
#include "nova_emulate.h"
#else
#include <cuda_runtime.h>
#define NOVA_LAUNCH(fn, grid, block, ...) fn<<<grid, block>>>(__VA_ARGS__)
#endif
#define NV_FN __host__ __device__ inline
"""
BLOCKS = {1: [(256, 1, 1)], 2: [(32, 8, 1), (128, 2, 1)], 3: [(32, 8, 1)]}
SHARED_BYTES = 24576       # for the copies of small outputs in each block's shared memory
def scatter_cuda(P, stored, g, name, cls=None, shared=False, run=0):
    """GPU kernels for a += / max= / min= step: one that fills each output with its start value, then one that adds with atomic operations.
    run: if not 0, the adding kernel loops over all positions with a fixed number of blocks, and each thread takes `run` neighbouring positions in turn.
    Values for the same place as the previous one are combined in registers first, so that there is one atomic operation per run of equal places:
    neighbouring cells mostly fall in the same zone or bin, and atomic operations on one place wait for each other.
    shared (with run): each block adds into its own copy of the outputs in shared memory, then adds its copy to the outputs.
    Outputs too large for the copies are added to directly. The work is then given as ("flat", sizes, run), and the launch caps the number of blocks.
    Returns the code and the launches: (kernel name, sizes of the work as x, y, z, block, argument names)."""
    b, sizes, outs = scatter_body(P, stored, g, cls); L = []; w = L.append; launches = []; sca = [(n, t) for n, t in P.params.items() if isinstance(t, str)]
    def loops(dims):
        r = len(dims)
        for k in range(r - 1):
            ax = "xyz"[r-1-k]; w(f"    for (int64_t nv_i{k} = (int64_t)blockIdx.{ax} * blockDim.{ax} + threadIdx.{ax}; nv_i{k} < {csize(dims[k])}; nv_i{k} += (int64_t)gridDim.{ax} * blockDim.{ax}) {{")
        w(f"    const int64_t nv_i{r-1} = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;\n    if (nv_i{r-1} >= {csize(dims[r-1])}) return;")
        return [csize(d) for d in reversed(dims)] + ["1"]*(3-r), BLOCKS[r][0]
    for j, (n, op, ty, *_) in enumerate(outs):
        dims = P.arr[n].dims; w(f"__global__ void {name}_z{j}({', '.join([f'int64_t {d}' for d in P.dims] + [f'{t_c(P.arr[n])}* __restrict__ {carr(P, n)}'])}) {{")
        ds, bl = loops(dims); flat = "nv_i0"
        for k, d in enumerate(dims[1:], 1): flat = f"({flat}) * {csize(d)} + nv_i{k}"
        w(f"    {carr(P, n)}[{flat}] = {start_value(op, ty)};\n" + "}" * len(dims)); launches.append((f"{name}_z{j}", ds, bl, P.dims + [carr(P, n)]))
    seen = {}
    for m, _ in b.loads: seen.setdefault(carr(P, m), f"const {t_c(P.arr[m])}* __restrict__ {carr(P, m)}")
    for n in g: seen[carr(P, n)] = f"{t_c(P.arr[n])}* {carr(P, n)}"
    w(f"__global__ void {name}({', '.join([f'int64_t {d}' for d in P.dims] + list(seen.values()) + [f'{t_c(t)} {n}' for n, t in sca])}) {{")
    if run:
        caps = [(SHARED_BYTES if shared else 0) // (len(outs) * (8 if ty == "f64" else 4)) for _, _, ty, *_ in outs]; tot = lambda n: " * ".join(f"(int64_t){csize(d)}" for d in P.arr[n].dims)
        for j, ((n, op, ty, *_), c) in enumerate(zip(outs, caps)): w(f"    __shared__ {ELEMS[ty]} nv_s{j}[{max(c, 1)}];")
        w(f"    const bool nv_sh = {' && '.join(f'{tot(n)} <= {c}' for (n, *_), c in zip(outs, caps))};")
        w("    if (nv_sh) {")
        for j, (n, op, ty, *_) in enumerate(outs): w(f"        for (int64_t nv_k = threadIdx.x; nv_k < {tot(n)}; nv_k += blockDim.x) nv_s{j}[nv_k] = {start_value(op, ty)};")
        w("    }\n    __syncthreads();")
        N = " * ".join(f"(int64_t){csize(d)}" for d in sizes); R = run
        w(f"    for (int64_t nv_c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; nv_c * {R} < {N}; nv_c += (int64_t)gridDim.x * blockDim.x) {{")
        for j, (n, op, ty, *_) in enumerate(outs): w(f"    int64_t nv_l{j} = -1; {ELEMS[ty]} nv_v{j} = {start_value(op, ty)};")
        w(f"    for (int64_t nv_f = nv_c * {R}; nv_f < nv_c * {R} + {R} && nv_f < {N}; nv_f++) {{\n    int64_t nv_r = nv_f;")
        for k in range(len(sizes) - 1, 0, -1): w(f"    const int64_t nv_i{k} = nv_r % {csize(sizes[k])}; nv_r /= {csize(sizes[k])};")
        w("    const int64_t nv_i0 = nv_r;")
        for l in b.lines[0]: w("    " + l)
        flush = lambda j, n, op, ty: f"if (nv_l{j} >= 0) nv_at_{op}_{ty}(nv_sh ? &nv_s{j}[nv_l{j}] : &{carr(P, n)}[nv_l{j}], nv_v{j});"
        for j, (n, op, ty, cond, flat, v) in enumerate(outs):        # values for the same place as the last one are combined first, with one atomic operation per run
            w(f"    if ({cond}) {{ const int64_t nv_p = {flat}; if (nv_p != nv_l{j}) {{ {flush(j, n, op, ty)} nv_l{j} = nv_p; nv_v{j} = {start_value(op, ty)}; }} nv_put_{op}_{ty}(&nv_v{j}, {v}); }}")
        w("    }")
        for j, (n, op, ty, *_) in enumerate(outs): w("    " + flush(j, n, op, ty))
        w("    }\n    if (!nv_sh) return;\n    __syncthreads();")
        for j, (n, op, ty, *_) in enumerate(outs):
            w(f"    for (int64_t nv_k = threadIdx.x; nv_k < {tot(n)}; nv_k += blockDim.x) {{ {ELEMS[ty]} nv_a = nv_s{j}[nv_k]; if (nv_a != {start_value(op, ty)}) nv_at_{op}_{ty}(&{carr(P, n)}[nv_k], nv_a); }}")
        w("}"); launches.append((name, ("flat", [csize(d) for d in sizes], run), (256, 1, 1), P.dims + list(seen) + [n for n, _ in sca]))
        return "\n".join(L), launches
    ds, bl = loops(sizes)
    for l in b.lines[0]: w("    " + l)
    for n, op, ty, cond, flat, v in outs: w(f"    if ({cond}) nv_at_{op}_{ty}(&{carr(P, n)}[{flat}], {v});")
    w("}" * len(sizes)); launches.append((name, ds, bl, P.dims + list(seen) + [n for n, _ in sca]))
    return "\n".join(L), launches
def cuda_grid(ds, bl): return ", ".join(f"(unsigned)(({d} + {x-1}) / {x})" if i == 0 else f"(unsigned)(({d} + {x-1}) / {x} < 65535 ? ({d} + {x-1}) / {x} : 65535)" for i, (d, x) in enumerate(zip(ds, bl)))
def emit_cuda(P, plan=None, suffix="", block=0, head=True, launches=None):
    """launches: a list to fill with (kernel name, size of the work as x, y, z, block, argument names), for callers that start the kernels themselves."""
    plan = default_plan(P) if plan is None else frozenset(plan)
    stored = set(P.outs) | set(plan); L = []; w = L.append
    if head: w(CUDA_HEAD + HELPERS)
    gs = groups(P, stored); base = f"nova_{P.name}{suffix}"
    sca = [(n, t) for n, t in P.params.items() if isinstance(t, str)]; host = []
    for gi, g in enumerate(gs):
        if g[0] in P.scatter:
            code, ls = scatter_cuda(P, stored, g, f"{base}_k{gi}"); w(code)
            for n, ds, bl, args in ls:
                host.append(f"    NOVA_LAUNCH({n}, dim3({cuda_grid(ds, bl)}), dim3({bl[0]}, {bl[1]}, {bl[2]}), {', '.join(a if a in P.dims or isinstance(P.params.get(a), str) else 'nv_d_' + a for a in args)});")
                host.append("    if (cudaGetLastError() != cudaSuccess) goto nv_end;")
                if launches is not None: launches.append((n, ds, bl, args))
            continue
        b = body(P, stored, g); dims = P.arr[g[0]].dims; r = len(dims)
        used = list(dict.fromkeys(n for n, _ in b.loads))
        used = [n for n in used if n not in g]; seen = {}
        for n in used: seen.setdefault(carr(P, n), f"const {t_c(P.arr[n])}* __restrict__ {carr(P, n)}")
        for n in g: seen[carr(P, n)] = f"{t_c(P.arr[n])}* __restrict__ {carr(P, n)}"
        w(f"__global__ void {base}_k{gi}({', '.join([f'int64_t {d}' for d in P.dims] + list(seen.values()) + [f'{t_c(t)} {n}' for n, t in sca])}) {{")
        for k in range(r - 1):      # loops, because a GPU allows at most 65535 blocks along y and z
            ax = "xyz"[r-1-k]; w(f"    for (int64_t nv_i{k} = (int64_t)blockIdx.{ax} * blockDim.{ax} + threadIdx.{ax}; nv_i{k} < {csize(dims[k])}; nv_i{k} += (int64_t)gridDim.{ax} * blockDim.{ax}) {{")
        w(f"    const int64_t nv_i{r-1} = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;")
        w(f"    if (nv_i{r-1} >= {csize(dims[r-1])}) return;")
        for l in b.lines[0]: w("    " + l)
        w("}" * r)
        bl = BLOCKS[r][block % len(BLOCKS[r])]; ds = [csize(d) for d in reversed(dims)] + ["1"]*(3-r)
        grid = ", ".join(f"(unsigned)(({d} + {x-1}) / {x})" if i == 0 else f"(unsigned)(({d} + {x-1}) / {x} < 65535 ? ({d} + {x-1}) / {x} : 65535)" for i, (d, x) in enumerate(zip(ds, bl)))
        host.append(f"    NOVA_LAUNCH({base}_k{gi}, dim3({grid}), dim3({bl[0]}, {bl[1]}, {bl[2]}), {', '.join(P.dims + ['nv_d_'+x for x in seen] + [n for n, _ in sca])});")
        host.append("    if (cudaGetLastError() != cudaSuccess) goto nv_end;")
        if launches is not None: launches.append((f"{base}_k{gi}", ds, bl, P.dims + list(seen) + [n for n, _ in sca]))
    w(signature(P, base, True) + " {")
    for l in checks(P, True): w("    " + l)
    ups = {P.alias[n] for n in P.alias if not P.arr[n].mut}
    alloc, copyin, copyout = [], [], []
    for n, t in P.params.items():
        if isinstance(t, str): continue
        if t.loc == "Gpu": w(f"    {'' if t.mut else 'const '}{t_c(t)}* nv_d_{n} = {n};")
        elif t.mut or n in ups:
            w(f"    {t_c(t)}* nv_d_{n} = NULL;"); alloc.append(n)
            sz = f"{count(P, n)} * sizeof(*{n})"
            if t.mut: copyout.append(f"cudaMemcpy({n}, nv_d_{n}, {sz}, cudaMemcpyDeviceToHost)")
            else: copyin.append(f"cudaMemcpy(nv_d_{n}, {n}, {sz}, cudaMemcpyHostToDevice)")
    for n in P.order:
        if n in stored and n not in P.outs: w(f"    {t_c(P.arr[n])}* nv_d_{n} = NULL;"); alloc.append(n)
    w("    int nv_rc = 4;")
    for n in alloc: w(f"    if (cudaMalloc((void**)&nv_d_{n}, {count(P, n)} * sizeof(*nv_d_{n})) != cudaSuccess) goto nv_end;")
    for c in copyin: w(f"    if ({c} != cudaSuccess) goto nv_end;")
    L += host
    w("    if (cudaDeviceSynchronize() != cudaSuccess) goto nv_end;")
    for c in copyout: w(f"    if ({c} != cudaSuccess) goto nv_end;")
    w("    nv_rc = 0;\nnv_end:")
    for n in alloc: w(f"    cudaFree(nv_d_{n});")
    w("    return nv_rc;\n}")
    return "\n".join(L)

# ---------------------------------------------------------------- compile, run, tune
CACHE = os.environ.get("NOVA_CACHE") or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "nova")
def cache_dir():
    """The folder of compiled code, which Nova loads and runs. It must be a real folder (not a link) owned by this user,
    and nobody else may write to it: otherwise another user could put a library there for Nova to load."""
    os.makedirs(CACHE, mode=0o700, exist_ok=True)
    st = os.lstat(CACHE)
    import stat
    if not stat.S_ISDIR(st.st_mode): raise RuntimeError(f"the Nova cache {CACHE} is not a folder (set NOVA_CACHE to another place)")
    if hasattr(os, "getuid") and (st.st_uid != os.getuid() or st.st_mode & 0o002 or (st.st_mode & 0o020 and st.st_gid != os.getgid())):     # group write only for the user's own group
        raise RuntimeError(f"the Nova cache {CACHE} belongs to another user or others can write to it, so Nova won't load code from it (set NOVA_CACHE to a folder of your own)")
    return CACHE
CFLAGS = ["-O3", "-march=native", "-fopenmp", "-fno-math-errno", "-fno-trapping-math", "-shared", "-fPIC"]
CT = {"f32": ctypes.c_float, "f64": ctypes.c_double, "i32": ctypes.c_int32, "u8": ctypes.c_uint8, "i16": ctypes.c_int16, "u16": ctypes.c_uint16, "f16": ctypes.c_uint16, "bf16": ctypes.c_uint16}
NUMPY = {"f32": "float32", "f64": "float64", "i32": "int32", "u8": "uint8", "i16": "int16", "u16": "uint16", "f16": "float16"}
def np_dtype(elem):
    """The NumPy type of an array element. NumPy itself has no bf16: it comes from the ml_dtypes package."""
    import numpy as np
    if elem != "bf16": return np.dtype(NUMPY[elem])
    try: import ml_dtypes
    except ImportError: raise TypeError("bf16 arrays from NumPy need the ml_dtypes package (pip install ml_dtypes); PyTorch tensors work without it")
    return np.dtype(ml_dtypes.bfloat16)
CODES = {1: "a size is out of range", 2: "an array is missing", 3: "an output overlaps another array", 4: "out of memory"}

def gcc(args, code=None):
    try: return subprocess.run(["gcc", *args], input=code, text=True, capture_output=True)
    except (FileNotFoundError, NotADirectoryError): raise RuntimeError("Nova needs the C compiler gcc, which was not found (on Debian or Ubuntu: sudo apt install gcc)") from None

@functools.lru_cache(None)
def target():
    """What -march=native means on this computer: GCC's own list of the CPU's instruction sets, with GCC's version.
    It is a part of each library's name, because several computers can share one home folder: a library made for a newer CPU would crash an older one."""
    r = gcc([*CFLAGS, "-dM", "-E", "-x", "c", os.devnull])
    if r.returncode: raise RuntimeError("the C compiler failed:\n" + r.stderr[:3000])
    return "\n".join(sorted(r.stdout.splitlines()))
def library(code, flags=()):
    """The file name of the compiled code."""
    return os.path.join(cache_dir(), hashlib.sha256("\0".join(["gcc", *CFLAGS, *flags, target(), code]).encode()).hexdigest()[:24] + ".so")

def build(code, flags=()):
    so = library(code, flags)
    if not os.path.exists(so):
        tmp = f"{so}.{os.getpid()}"
        r = gcc([*CFLAGS, *flags, "-x", "c", "-", "-o", tmp, "-lm"], code)
        if r.returncode: raise RuntimeError("C compiler failed:\n" + r.stderr[:3000])
        os.replace(tmp, so)
    return ctypes.CDLL(so)

def match(P, args):
    """Check NumPy arguments against the pipeline's parameters. Returns the value of every size."""
    import numpy as np
    if len(args) != len(P.params): raise TypeError(f"{P.name} takes {len(P.params)} arguments")
    dims = {}
    for (n, t), a in zip(P.params.items(), args):
        if isinstance(t, str): continue
        if not isinstance(a, np.ndarray) or a.dtype != np_dtype(t.elem) or a.ndim != len(t.dims): raise TypeError(f"'{n}' must be a NumPy array matching {t}" + (f", not {a.dtype}" if isinstance(a, np.ndarray) else ""))
        if not a.flags.c_contiguous or (t.mut and not a.flags.writeable): raise TypeError(f"'{n}' must be contiguous" + (" and writable" if t.mut else ""))
        fit_shape(dims, n, t, a.shape)
    return dims
def fit_shape(dims, n, t, shape):
    """Record the sizes of one array and check that they agree with the arrays before it."""
    for d, s in zip(t.dims, shape):
        if (d if isinstance(d, int) else dims.setdefault(d, s)) != s: raise TypeError(f"'{n}' has shape {tuple(shape)}, which doesn't match {t}")

def cpu_name():
    try:
        with open("/proc/cpuinfo") as f: return next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration): import platform; return platform.processor() or platform.machine()
def sizes(P, args):
    """The value of every size, from the shapes of the arguments (NumPy arrays or tensors)."""
    dims = {}
    for (n, t), a in zip(P.params.items(), args):
        if not isinstance(t, str): fit_shape(dims, n, t, tuple(a.shape))
    return dims
class Saved:
    """The result of tune(), kept in the cache folder for later runs. One small JSON file for each program, sizes and computer: if any of them changes, the name changes too.
    What a file says is only used if the tuner itself could have chosen it, so a damaged file can cost time but never change a result."""
    def __init__(self, P, dims, code, machine):
        self.about = {"pipeline": P.name, "sizes": dims, "machine": machine}
        self.path = os.path.join(cache_dir(), hashlib.sha256(json.dumps([__version__, code, self.about], sort_keys=True).encode()).hexdigest()[:24] + ".tune.json")
    def read(self):
        """(settings, seconds), or None"""
        try:
            with open(self.path) as f: d = json.load(f)
            return d["settings"], float(d["seconds"])
        except (OSError, ValueError, KeyError, TypeError): return None
    def write(self, settings, seconds):
        tmp = f"{self.path}.{os.getpid()}"
        with open(tmp, "w") as f: json.dump({**self.about, "seconds": seconds, "settings": settings}, f, indent=1)
        os.replace(tmp, self.path)

# What tune() tries. Settings from a file are only used if they are in these lists: others, such as kc=0, could crash or never end.
WIDE = "-mprefer-vector-width=512"
BANDS = 8, 16, 32, 64
ENGINE = [(("wide", wide), ("kc", kc), ("pack", pack), ("mc", mc)) for wide in (True, False)          # the matrix engine
          for pack, kc, mc in ((0, 384, 32), (0, 512, 32), (1, 384, 32), (1, 512, 32), (1, 512, 64), (2, 384, 48), (2, 512, 32))]
class Compiled:
    """A pipeline ready to call with NumPy arrays (outputs are arguments too)."""
    def __init__(self, prog, P, plan=None, threads=0, flags=(), band=None, mm=()):
        self.prog, self.P = prog, P; self.set(plan, threads, flags, band, mm)
    def set(self, plan=None, threads=0, flags=(), band=None, mm=()):
        self.plan = default_plan(self.P) if plan is None else frozenset(plan); self.threads, self.flags, self.band = threads, tuple(flags), band; self.mm = tuple(mm)
        self.f = getattr(build(emit_c(self.P, self.plan, threads, band, mm), flags), f"nova_{self.P.name}"); self.f.restype = ctypes.c_int
        return self
    def __repr__(self): return f"<Nova pipeline {self.P.name}({', '.join(f'{n}: ' + ('mut ' if getattr(t, 'mut', False) else '') + str(t) for n, t in self.P.params.items())})>"
    def __call__(self, *args):
        dims = match(self.P, args)
        ca = [CT[t](a) if isinstance(t, str) else ctypes.c_void_p(a.ctypes.data) for t, a in zip(self.P.params.values(), args)]
        rc = self.f(*[ctypes.c_int64(dims[d]) for d in self.P.dims], *ca)
        if rc: raise RuntimeError(f"{self.P.name}: {CODES[rc]}")

    def by_tiles(self, *args, memory=2**30, tile=None, log=None):
        """Like a call, but part by part, for data larger than memory: np.memmap arrays or nova_tiles.Raster files. The result is the same; see nova_tiles.py."""
        import nova_tiles; nova_tiles.by_tiles(self, args, memory, tile, log)
    def saved_tuning(self, args):
        omp = {k: os.environ[k] for k in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT") if k in os.environ}; cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        return Saved(self.P, match(self.P, args), emit_c(self.P) + target(), {"cpu": cpu_name(), "cpus": cpus, **omp})
    def use_saved(self, found):
        """Use settings from a file, if they are ones that tune() could have chosen. True if so."""
        try:
            (plan, threads, flags, band, mm), self.time = found; mm = tuple((k, v) for k, v in mm); engine = {k: v for k, v in mm if k not in ("scatter", "block")}; adding = {k: v for k, v in mm if k in ("scatter", "block")}
            if not (must_keep(self.P) <= set(plan) <= set(self.P.temps) and all(isinstance(v, int) for v in (threads, band, *dict(mm).values())) and 0 <= threads <= 4096 and flags in ([], [WIDE])
                    and band in (0, *BANDS) and len(mm) == len(dict(mm)) and engine in ({}, *map(dict, ENGINE)) and (not adding or self.P.scatter and adding in ({"scatter": 1}, {"scatter": 2}, {"scatter": 1, "block": 0}))): return False
            self.set(plan, threads, flags, band, mm); return True
        except (ValueError, TypeError, TooBig): return False
    def tune(self, *args, log=None, reps=7, save=False):
        """Time many versions on these arguments and keep the fastest.
        save=True: use the result of an earlier run for this program, these sizes and this computer; if there is none, tune and save it. save="new": tune again and save."""
        file = self.saved_tuning(args) if save else None; self.from_file = False
        if file and save != "new":
            found = file.read(); before = self.plan, self.threads, self.flags, self.band, self.mm
            if found and self.use_saved(found): self.from_file, self.tried = True, {}; return self
            self.set(*before)
        P = self.P; keep = must_keep(P); T = [n for n in P.temps if n not in keep]; seen = {}
        def once(key, n):
            self.set(*key); self(*args); r = []
            for _ in range(n): a = time.perf_counter(); self(*args); r.append(time.perf_counter()-a)
            return r
        def t(plan, th=0, fl=(), band=0, mm=()):
            key = (frozenset(plan) | keep, th, tuple(fl), band, mm)
            if key not in seen:
                try: seen[key] = min(once(key, reps))
                except TooBig: seen[key] = float("inf")
                if log: log(key, seen[key])
            return seen[key]
        def try_plan(p):
            r = t(p)
            q = p | keep
            try: ok = q and margins(P, set(P.outs) | q, groups(P, set(P.outs) | q))
            except TooBig: ok = None
            return min(r, t(p, 0, (), 32)) if ok else r
        if len(T) <= 5:
            for r in range(len(T)+1):
                for c in itertools.combinations(T, r): try_plan(frozenset(c))
        else:
            for s in (frozenset(), frozenset(T), default_plan(P)):
                cur = s; try_plan(cur)
                while True:
                    nxt = min((cur ^ {x} for x in T), key=try_plan)
                    if try_plan(nxt) >= try_plan(cur): break
                    cur = nxt
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        for plan, _, _, band, _ in sorted(seen, key=seen.get)[:3]:
            for bd in (BANDS if band else (0,)):
                for fl in ((), (WIDE,)): t(plan, 0, fl, bd)
        b = min(seen, key=seen.get)
        if any(as_matmul(P, set(P.outs) | b[0], n) for n in P.order if n in b[0] or n in P.outs):
            for mm in ENGINE: t(b[0], 0, (), b[3], mm)
            b = min(seen, key=seen.get)
        if P.scatter:        # += / max= / min=: own copies per thread, or atomic operations
            for extra in ({"scatter": 1}, {"scatter": 2}, {"scatter": 1, "block": 0}): t(b[0], 0, b[2], b[3], tuple(sorted({**dict(b[4]), **extra}.items())))         # block=0: better if neighbours almost never belong together
            b = min(seen, key=seen.get)
        for th in {1, cpus}: t(b[0], th, b[2], b[3], b[4])
        final = {k: [] for k in sorted(seen, key=seen.get)[:6]}       # the finalists take turns, so noise is shared
        for _ in range(5):
            for k in final: final[k] += once(k, 3)
        med = {k: sorted(v)[len(v)//2] for k, v in final.items()}
        best = min(med, key=med.get); self.set(*best); self.time = med[best]; self.tried = seen
        if file: file.write([sorted(best[0]), *best[1:]], self.time)
        return self

def load(path):
    with open(path) as f: src = f.read()
    return Program(src, path)

def main(av):
    if av[:1] in (["--version"], ["-V"]): print(f"Nova {__version__}"); return 0
    if len(av) < 2 or av[0] not in ("check", "emit", "tune"): print(__doc__); return 2
    cmd, path, rest = av[0], av[1], av[2:]
    try:
        with open(path) as f: src = f.read()
    except (OSError, UnicodeDecodeError) as e: print(f"cannot read {path}: {getattr(e, 'strerror', None) or 'it is not a text file'}", file=sys.stderr); return 1
    try: prog = Program(src, path)
    except NovaError as e: print(e.show(src, path), file=sys.stderr); return 1
    if cmd == "check": print(f"ok: {len(prog.kernels)} kernels, {len(prog.pipelines)} pipelines"); return 0
    if cmd == "emit":
        cuda = "cuda" in rest; first = True
        for P in prog.pipelines.values(): print(emit_cuda(P, head=first) if cuda else emit_c(P)); first = False
        return 0
    import numpy as np
    if not rest or rest[0] not in prog.pipelines: print("choose a pipeline:", ", ".join(prog.pipelines)); return 2
    c = prog[rest[0]]; sizes = {}; save = "--save" in rest; rest = [x for x in rest if x != "--save"]
    for x in rest[1:]:
        d, _, v = x.partition("=")
        if d not in c.P.dims or not v.isdecimal() or int(v) < 1: print(f"'{x}' is not a size: give {', '.join(f'{d}=1024' for d in c.P.dims)}"); return 2
        sizes[d] = v
    rng = np.random.default_rng(0); args = []
    for d in c.P.dims:
        if d not in sizes: print(f"give a size, such as {d}=1024"); return 2
    for n, t in c.P.params.items():
        if isinstance(t, str): args.append(CT[t](1).value); continue
        sh = [d if isinstance(d, int) else int(sizes[d]) for d in t.dims]; dt = np_dtype(t.elem)
        args.append(np.zeros(sh, dt) if t.mut else (rng.random(sh).astype(dt) if t.elem in FLOATS + HALF else rng.integers(0, 255, sh).astype(dt)))
    say = lambda k, s: print(f"  {s*1e3:9.3f} ms  kept in memory: {', '.join(sorted(k[0])) or 'nothing'}; threads: {k[1] or 'auto'}{'; 512-bit' if k[2] else ''}{f'; {k[3]} rows at a time' if k[3] else ''}{'; ' + ' '.join(f'{a}={b}' for a, b in k[4]) if k[4] else ''}")
    c.tune(*args, log=say, save="new" if save else False); print(f"fastest: {c.time*1e3:.3f} ms, kept in memory: {', '.join(sorted(c.plan)) or 'nothing'}, threads: {c.threads or 'auto'}{f', {c.band} rows at a time' if c.band else ''}")
    return 0

def cli(): sys.exit(main(sys.argv[1:]))       # the `nova` command, after `pip install -e .`
if __name__ == "__main__": cli()
