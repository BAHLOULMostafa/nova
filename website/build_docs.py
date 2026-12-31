"""Builds website/docs/*.html from docs/*.md, so the website shows the same documentation as the repository.
Run: python3 website/build_docs.py   (needs the 'markdown' package: pip install markdown)"""
import html, os, re, markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, OUT = os.path.join(ROOT, "docs"), os.path.join(ROOT, "website", "docs")
REPO = "https://github.com/BAHLOULMostafa/nova"
PAGES = [("README.md", "index.html", "Overview"), ("1-getting-started.md", "1-getting-started.html", "Getting started"),
         ("2-language.md", "2-language.html", "The language"), ("3-python.md", "3-python.html", "Using Nova from Python"),
         ("4-safety.md", "4-safety.html", "Safety checks and errors"), ("5-examples.md", "5-examples.html", "Examples"),
         ("6-speed.md", "6-speed.html", "Speed: all results"), ("7-background.md", "7-background.html", "Background")]

KEYWORDS = {"nova": r"kernel|pipeline|let|mut|if|else|sum|max|min|upload|download|return",
            "python": r"import|from|as|for|in|def|return|with|if|else|None|True|False|lambda|print"}
COMMENT = {"nova": "//", "python": "#"}

def highlight(code, lang):
    """light colouring of already escaped code: comments, then keywords and strings"""
    if lang not in KEYWORDS: return code
    kw, out = re.compile(r"\b(" + KEYWORDS[lang] + r")\b"), []
    for line in code.split("\n"):
        body, com = line, ""
        k = line.find(COMMENT[lang])
        if k >= 0 and line[:k].count('"') % 2 == 0: body, com = line[:k], f'<span class="c">{line[k:]}</span>'
        parts = re.split(r'("[^"\n]*")', body)
        body = "".join(f'<span class="s">{p}</span>' if i % 2 else kw.sub(r'<span class="k">\1</span>', p) for i, p in enumerate(parts))
        out.append(body + com)
    return "\n".join(out)

def fix_links(h):
    def link(m):
        url = m.group(1)
        if re.match(r"^[a-z]+:", url) or url.startswith("#"): return m.group(0)
        path, _, frag = url.partition("#")
        for src, dst, _ in PAGES:
            if path == src: return f'href="{dst}{"#" + frag if frag else ""}"'
        target = os.path.normpath(os.path.join("docs", path))
        return f'href="{REPO}/{"tree" if os.path.isdir(os.path.join(ROOT, target)) else "blob"}/main/{target}{"#" + frag if frag else ""}"'
    return re.sub(r'href="([^"]+)"', link, h)

HEAD = open(os.path.join(ROOT, "website", "index.html")).read()
HEADER = HEAD[HEAD.index('<header class="top">'):HEAD.index("</header>") + len("</header>")]
for a, b in [('href="#top"', 'href="../index.html"'), ('href="#', 'href="../index.html#'), ('href="docs/index.html"', 'href="index.html"'), ('src="logo.svg"', 'src="../logo.svg"')]:
    HEADER = HEADER.replace(a, b)

def page(i):
    src, dst, title = PAGES[i]
    md = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "sane_lists"], extension_configs={"toc": {"toc_depth": "2-3"}})
    body = md.convert(open(os.path.join(SRC, src), encoding="utf-8").read())
    body = re.sub(r'<pre><code(?: class="language-(\w+)")?>(.*?)</code></pre>',
                  lambda m: f'<div class="codebox"><button class="copy" type="button">Copy</button><pre><code>{highlight(m.group(2), m.group(1) or "")}</code></pre></div>', body, flags=re.S)
    body = re.sub(r"(<table>.*?</table>)", r'<div class="tablewrap">\1</div>', body, flags=re.S)
    body = fix_links(body).replace('src="../website/images/', 'loading="lazy" src="../images/')
    cur = ' aria-current="page"'
    side = "\n".join(f'<li><a href="{d}"{cur if j == i else ""}>{t}</a></li>' for j, (_, d, t) in enumerate(PAGES))
    toc = "".join(f'<li><a href="#{t["id"]}">{t["name"]}</a></li>' for t in md.toc_tokens if t["level"] == 2)
    prev = f'<a class="pn prev" href="{PAGES[i-1][1]}"><small>Previous</small>{PAGES[i-1][2]}</a>' if i > 0 else "<span></span>"
    nxt = f'<a class="pn next" href="{PAGES[i+1][1]}"><small>Next</small>{PAGES[i+1][2]}</a>' if i + 1 < len(PAGES) else "<span></span>"
    return f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)} | Nova documentation</title>
<link rel="icon" href="../logo.svg" type="image/svg+xml">
<link rel="stylesheet" href="../style.css">
<script>try {{ const t = localStorage.getItem("nova-theme"); if (t) document.documentElement.dataset.theme = t; }} catch (e) {{}}</script>
</head>
<body class="docs">
<!-- made by website/build_docs.py from docs/{src}: edit that file, not this one -->
<a class="skip" href="#main">Skip to content</a>
{HEADER}
<div class="wrap docs-grid">
  <nav class="side" aria-label="Documentation"><p class="side-title">Documentation</p><ul>{side}</ul>
    <p class="side-title">More</p><ul><li><a href="{REPO}/tree/main/examples">Examples folder</a></li><li><a href="https://bahloulmostafa.github.io/nova/nova-article.pdf">The article (PDF)</a></li><li><a href="{REPO}/blob/main/CHANGELOG.md">Changelog</a></li></ul></nav>
  <main id="main" class="doc">
{body}
    <div class="pager">{prev}{nxt}</div>
    <p class="edit"><a href="{REPO}/blob/main/docs/{src}">Edit this page on GitHub</a></p>
  </main>
  {f'<aside class="toc" aria-label="On this page"><p class="side-title">On this page</p><ul>{toc}</ul></aside>' if toc else '<aside class="toc"></aside>'}
</div>
<footer><div class="wrap"><p><b>Nova 1.0.2</b> &middot; <a href="{REPO}/blob/main/LICENSE">Apache-2.0 license</a> &middot; <a href="{REPO}/blob/main/LICENSE-THIRD-PARTY.md">Third-party licenses</a> &middot; <a href="{REPO}">GitHub</a></p></div></footer>
<script src="../app.js"></script>
</body>
</html>
'''

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for i, (src, dst, _) in enumerate(PAGES):
        open(os.path.join(OUT, dst), "w", encoding="utf-8").write(page(i)); print("wrote docs/" + dst)
