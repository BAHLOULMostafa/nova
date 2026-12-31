// Nova website: small, dependency-free interactions
"use strict";
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const root = document.documentElement;

// theme: follows the system until the button is used
const isDark = () => root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
$("#theme").addEventListener("click", () => {
  root.dataset.theme = isDark() ? "light" : "dark";
  try { localStorage.setItem("nova-theme", root.dataset.theme); } catch (e) {}
});

// header: border when scrolled, mobile menu, current section
const header = $("header.top");
addEventListener("scroll", () => header.classList.toggle("scrolled", scrollY > 8), { passive: true });
const menu = $("#menu"), links = $("#links");
menu.addEventListener("click", () => { const o = links.classList.toggle("open"); menu.setAttribute("aria-expanded", o); });
$$("a", links).forEach(a => a.addEventListener("click", () => { links.classList.remove("open"); menu.setAttribute("aria-expanded", false); }));
const navOf = id => $(`a[href="#${id}"]`, links);
const spy = new IntersectionObserver(es => es.forEach(e => { const a = navOf(e.target.id); if (a) a.classList.toggle("on", e.isIntersecting); }), { rootMargin: "-45% 0px -50% 0px" });
$$("main section[id]").forEach(s => spy.observe(s));

// copy buttons
$$(".copy").forEach(b => b.addEventListener("click", () => {
  const text = $$("pre", b.parentElement).map(p => p.innerText).join("\n\n");
  navigator.clipboard.writeText(text).then(() => { b.textContent = "Copied"; setTimeout(() => b.textContent = "Copy", 1500); });
}));

// before/after slider
const cmp = $("#compare");
if (cmp) { const range = $("input", cmp), setPos = () => cmp.style.setProperty("--pos", range.value + "%"); range.addEventListener("input", setPos); setPos(); }

// code tabs (arrow keys move between tabs)
const tabs = $$('[role="tab"]');
function pick(t) {
  tabs.forEach(x => { const on = x === t; x.setAttribute("aria-selected", on); x.tabIndex = on ? 0 : -1; $("#" + x.getAttribute("aria-controls")).hidden = !on; });
}
tabs.forEach((t, i) => {
  t.addEventListener("click", () => pick(t));
  t.addEventListener("keydown", e => {
    const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (!d) return;
    const n = tabs[(i + d + tabs.length) % tabs.length]; pick(n); n.focus(); e.preventDefault();
  });
});

// gallery: filters and a full-size viewer
if ($("#viewer")) {
const cards = $$(".card"), viewer = $("#viewer"); let shown = cards, at = 0;
$$(".chip").forEach(c => c.addEventListener("click", () => {
  $$(".chip").forEach(x => x.setAttribute("aria-pressed", x === c));
  const f = c.dataset.filter; cards.forEach(k => k.hidden = f !== "all" && k.dataset.kind !== f);
  shown = cards.filter(k => !k.hidden);
}));
function show(i) {
  at = (i + shown.length) % shown.length; const k = shown[at], img = $("img", k);
  $("img", viewer).src = img.src; $("img", viewer).alt = img.alt;
  $("figcaption", viewer).innerHTML = `${$(".cap b", k).outerHTML}<small>${$(".cap small", k).innerHTML} &middot; ${at + 1} of ${shown.length}</small>`;
}
cards.forEach(k => k.addEventListener("click", () => { show(shown.indexOf(k)); viewer.showModal(); }));
$(".close", viewer).addEventListener("click", () => viewer.close());
$(".prev", viewer).addEventListener("click", () => show(at - 1));
$(".next", viewer).addEventListener("click", () => show(at + 1));
viewer.addEventListener("click", e => { if (e.target === viewer || e.target.tagName === "FIGURE") viewer.close(); });
viewer.addEventListener("keydown", e => { if (e.key === "ArrowLeft") show(at - 1); if (e.key === "ArrowRight") show(at + 1); });

}

// speed chart, from data.js (made from paper/results/ by examples/gallery.py)
if (typeof SPEED !== "undefined") {
const sel = $("#task"), chart = $("#chart"), table = $("#table"), tip = $("#tip"), verdict = $("#verdict"), view = $("#view");
let dev = "all";
SPEED.forEach((g, gi) => {
  const og = document.createElement("optgroup"); og.label = g.group;
  g.tasks.forEach((t, ti) => og.append(new Option(t.name, gi + "." + ti)));
  sel.append(og);
});
const fmt = v => v < 1 ? String(+v.toFixed(3)) : v < 10 ? v.toFixed(1) : v < 1000 ? Math.round(v).toString() : Math.round(v).toLocaleString("en");
const times = r => r < 10 ? r.toFixed(1) + "\u00d7" : Math.round(r) + "\u00d7";
const esc = s => s.replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function current() {
  const [g, t] = sel.value.split(".").map(Number), task = SPEED[g].tasks[t];
  return { group: SPEED[g].group, task, rows: task.times.filter(x => dev === "all" || (dev === "gpu") === x.gpu) };
}
function render() {
  const { group, task, rows } = current();
  const nova = rows.filter(r => r.nova), other = rows.filter(r => !r.nova);
  if (nova.length && other.length) {
    const n = nova[0], o = other[0];
    verdict.innerHTML = Math.max(n.ms, o.ms) / Math.min(n.ms, o.ms) < 1.05
      ? `<b>About the same:</b> ${esc(n.tool)} ${fmt(n.ms)} ms, ${esc(o.tool)} ${fmt(o.ms)} ms.`
      : n.ms <= o.ms
      ? `<b>${esc(n.tool)}: ${fmt(n.ms)} ms</b>, ${times(o.ms / n.ms)} faster than the fastest other tool (${esc(o.tool)}, ${fmt(o.ms)} ms).`
      : `<b>${esc(o.tool)} wins here: ${fmt(o.ms)} ms</b>, ${times(n.ms / o.ms)} faster than ${esc(n.tool)} (${fmt(n.ms)} ms).`;
  } else verdict.textContent = rows.length ? "Only Nova was measured here." : "No tool of this kind was measured for this task.";
  verdict.insertAdjacentHTML("beforeend", ` <span class="small">${esc(group)}.</span>`);
  const lo = Math.min(...rows.map(r => r.ms)) / 2, hi = Math.max(...rows.map(r => r.ms)) * 1.15;
  const w = v => 100 * Math.log(v / lo) / Math.log(hi / lo);
  chart.innerHTML = rows.map((r, i) => `<div class="name${r.nova ? " nova" : ""}" title="${esc(r.tool)}">${esc(r.tool)}</div>` +
    `<div class="row" tabindex="0" data-i="${i}" aria-label="${esc(r.tool)}: ${fmt(r.ms)} milliseconds"><div class="bar${r.nova ? " nova" : ""}" style="width: calc((100% - 84px) * ${(w(r.ms) / 100).toFixed(4)})"></div><span class="val">${fmt(r.ms)} ms</span></div>`).join("");
  const best = rows.length ? rows[0].ms : 1;
  table.innerHTML = `<table><thead><tr><th>Tool</th><th>Runs on</th><th class="num">ms per call</th><th class="num">vs. fastest</th></tr></thead><tbody>` +
    rows.map(r => `<tr class="${r.nova ? "nova" : ""}"><td>${esc(r.tool)}</td><td>${r.gpu ? "GPU" : "CPU"}</td><td class="num">${fmt(r.ms)}</td><td class="num">${(r.ms / best).toFixed(1)}\u00d7</td></tr>`).join("") + "</tbody></table>";
  $$(".row", chart).forEach(el => {
    const r = rows[+el.dataset.i];
    const text = () => `<b>${esc(r.tool)}</b><br>${fmt(r.ms)} ms per call on the ${r.gpu ? "GPU" : "CPU"}` + (r.ms > best ? `<br>${(r.ms / best).toFixed(1)}\u00d7 the time of the fastest` : "<br>fastest shown");
    const place = (x, y) => { const c = $(".chart-card").getBoundingClientRect(); tip.style.left = Math.min(x - c.left + 14, c.width - 300) + "px"; tip.style.top = (y - c.top + 14) + "px"; };
    el.addEventListener("mousemove", e => { tip.innerHTML = text(); tip.hidden = false; place(e.clientX, e.clientY); });
    el.addEventListener("mouseleave", () => tip.hidden = true);
    el.addEventListener("focus", () => { const b = el.getBoundingClientRect(); tip.innerHTML = text(); tip.hidden = false; place(b.left + 40, b.bottom); });
    el.addEventListener("blur", () => tip.hidden = true);
  });
}
sel.addEventListener("change", render);
$$(".seg button").forEach(b => b.addEventListener("click", () => { dev = b.dataset.dev; $$(".seg button").forEach(x => x.setAttribute("aria-pressed", x === b)); render(); }));
view.addEventListener("click", () => {
  const t = view.getAttribute("aria-pressed") !== "true"; view.setAttribute("aria-pressed", t);
  view.textContent = t ? "Show as a chart" : "Show as a table"; table.hidden = !t; chart.hidden = t; $(".legend").hidden = t;
});
render();

// the same programs on several GPUs: tuned Nova against the fastest other tool, from the groups of SPEED that name a machine
const gpus = SPEED.filter(g => g.machine);
$("#gpus").innerHTML = `<table><thead><tr><th>Task</th>${gpus.map(g => `<th class="num">${esc(g.machine)}</th>`).join("")}</tr></thead><tbody>` +
  gpus[0].tasks.map((t, i) => `<tr><td>${esc(t.name)}</td>` + gpus.map(g => {
    const x = g.tasks[i].times, n = x.find(r => r.tool === "Nova, tuned"), o = x.find(r => !r.nova), q = o.ms / n.ms;
    const how = Math.max(q, 1 / q) < 1.05 ? `same as ${esc(o.tool)}` : q > 1 ? `${times(q)} faster than ${esc(o.tool)}` : `${esc(o.tool)} is ${times(1 / q)} faster`;
    return `<td class="num"><b>${fmt(n.ms)} ms</b><small${q < 1 / 1.05 ? ' class="lost"' : ""}>${how}</small></td>`;
  }).join("") + "</tr>").join("") + "</tbody></table>";
}

// documentation pages: highlight the heading being read in "On this page"
const toc = $$(".toc a");
if (toc.length) {
  const heads = toc.map(a => document.getElementById(decodeURIComponent(a.hash.slice(1)))).filter(Boolean);
  const mark = () => { let cur = heads[0]; heads.forEach(h => { if (h.getBoundingClientRect().top < 120) cur = h; }); toc.forEach(a => a.classList.toggle("on", a.hash.slice(1) === cur.id)); };
  addEventListener("scroll", mark, { passive: true }); mark();
}
