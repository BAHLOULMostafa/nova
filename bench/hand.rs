// The same work in safe Rust with threads from the standard library, merged by hand (rustc -O, target-cpu=native).
use std::slice::{from_raw_parts, from_raw_parts_mut};
fn threads() -> usize { std::thread::available_parallelism().map_or(1, |n| n.get()) }
fn prepare(inp: &[u8], k: f32, mean: f32, s: f32, out: &mut [f32]) {
    let c = inp.len().div_ceil(threads());
    std::thread::scope(|sc| for (i, o) in inp.chunks(c).zip(out.chunks_mut(c)) { sc.spawn(move || {
        for (o, &v) in o.iter_mut().zip(i) { *o = (((v as f32 / 255.0 - 0.5) * k + 0.5).max(0.0).min(1.0).sqrt() - mean) * s; } }); });
}
fn edges(h: usize, w: usize, p: &[f32], bx: &mut [f32], by: &mut [f32], out: &mut [f32]) {
    let c = h.div_ceil(threads());
    std::thread::scope(|sc| for (t, o) in bx.chunks_mut(c * w).enumerate() { sc.spawn(move || { let mut g = vec![0f32; w];
        for (i, o) in o.chunks_exact_mut(w).enumerate() { let y = t * c + i;
            let (r, q, b) = (&p[y*w..][..w], &p[(h+y)*w..][..w], &p[(2*h+y)*w..][..w]);
            for x in 0..w { g[x] = 0.299*r[x] + 0.587*q[x] + 0.114*b[x]; }
            let at = |x: isize| g[x.clamp(0, w as isize - 1) as usize];
            for x in (0..w.min(2)).chain(w.saturating_sub(2).max(2)..w) { let x = x as isize; o[x as usize] = (at(x-2)+at(x-1)+at(x)+at(x+1)+at(x+2))*0.2; }
            if w > 4 { for (o, v) in o[2..w-2].iter_mut().zip(g.windows(5)) { *o = (v[0]+v[1]+v[2]+v[3]+v[4])*0.2; } } } }); });
    let bx = &*bx;
    std::thread::scope(|sc| for (t, o) in by.chunks_mut(c * w).enumerate() { sc.spawn(move || for (i, o) in o.chunks_exact_mut(w).enumerate() {
        let y = (t * c + i) as isize; let r = |d: isize| &bx[(y+d).clamp(0, h as isize - 1) as usize * w..][..w];
        let (a, b, m, d, e) = (r(-2), r(-1), r(0), r(1), r(2));
        for x in 0..w { o[x] = (a[x]+b[x]+m[x]+d[x]+e[x])*0.2; } }); });
    let by = &*by;
    std::thread::scope(|sc| for (t, o) in out.chunks_mut(c * w).enumerate() { sc.spawn(move || for (i, o) in o.chunks_exact_mut(w).enumerate() {
        let y = (t * c + i) as isize; let r = |d: isize| &by[(y+d).clamp(0, h as isize - 1) as usize * w..][..w];
        let (u, m, d) = (r(-1), r(0), r(1)); let f = |gx: f32, gy: f32| (gx*gx + gy*gy).sqrt();
        o[0] = f(m[1.min(w-1)] - m[0], d[0]-u[0]); if w > 1 { o[w-1] = f(m[w-1]-m[w-2], d[w-1]-u[w-1]); }
        if w > 2 { for (((o, m), d), u) in o[1..w-1].iter_mut().zip(m.windows(3)).zip(&d[1..w-1]).zip(&u[1..w-1]) { *o = f(m[2]-m[0], d-u); } } }); });
}
#[no_mangle] pub unsafe extern "C" fn rs_prepare(h: usize, w: usize, i: *const u8, k: f32, m: f32, s: f32, o: *mut f32) { let n = 3*h*w; prepare(from_raw_parts(i, n), k, m, s, from_raw_parts_mut(o, n)) }
#[no_mangle] pub unsafe extern "C" fn rs_edges(h: usize, w: usize, p: *const f32, a: *mut f32, b: *mut f32, o: *mut f32) { let n = h*w; edges(h, w, from_raw_parts(p, 3*n), from_raw_parts_mut(a, n), from_raw_parts_mut(b, n), from_raw_parts_mut(o, n)) }
