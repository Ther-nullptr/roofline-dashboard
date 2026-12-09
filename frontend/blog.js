"use strict";

const TRACKS = [
  {id: "principles", zh: "方法论总论 · 原则篇", en: "Methodology · Principles", badgeZh: "原则篇", badgeEn: "Principles"},
  {id: "lossless", zh: "实战精讲 · 无损优化", en: "Case Studies · Lossless BF16", badgeZh: "无损优化", badgeEn: "Lossless"},
  {id: "lossy", zh: "实战精讲 · 有损量化与 Roofline", en: "Case Studies · Quantization & Roofline", badgeZh: "有损与 Roofline", badgeEn: "Quantization & Roofline"},
  {id: "notes", zh: "扩展笔记 · 工程实践", en: "Additional Notes · Engineering", badgeZh: "工程笔记", badgeEn: "Notes"}
];

const TRACK_MAP = Object.fromEntries(TRACKS.map(t => [t.id, t]));

function stripMarkdownInline(text) {
  return String(text || "")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/!\[([^\]]*)\]\([^)]+\)/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/\*\*\*([^*]+)\*\*\*/g, "$1")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/\*([^*]+)\*/g, "$1")
    .replace(/~~([^~]+)~~/g, "$1")
    .replace(/<br\s*\/?>/gi, " ")
    .replace(/\$([^$]+)\$/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
}

function parseFrontMatter(rawMarkdown) {
  const normalized = String(rawMarkdown || "").replace(/\r\n?/g, "\n");
  const match = /^---\n([\s\S]*?)\n---\n?/.exec(normalized);
  if (!match) return {meta: {}, body: normalized};
  const meta = {};
  for (const line of match[1].split("\n")) {
    const kv = /^\s*([A-Za-z0-9_-]+)\s*:\s*(.+?)\s*$/.exec(line);
    if (kv) meta[kv[1].toLowerCase()] = kv[2].replace(/^["']|["']$/g, "");
  }
  return {meta, body: normalized.slice(match[0].length)};
}

function parseReadmeHints(readmeMarkdown) {
  const hints = new Map();
  if (!readmeMarkdown) return hints;
  let currentTrack = null;
  let rank = 0;
  for (const line of readmeMarkdown.replace(/\r\n?/g, "\n").split("\n")) {
    const heading = /^#{1,4}\s+(.+)$/.exec(line);
    if (heading) {
      const text = heading[1];
      if (/原则|方法论|principles/i.test(text)) currentTrack = "principles";
      else if (/无损|lossless/i.test(text)) currentTrack = "lossless";
      else if (/有损|量化|roofline|lossy|quant/i.test(text)) currentTrack = "lossy";
      else if (/笔记|扩展|notes/i.test(text)) currentTrack = "notes";
      continue;
    }
    for (const m of line.matchAll(/\[[^\]]+\]\((?:\.\/)?([^#?)]+?)\.md(?:#[^)]+)?\)/gi)) {
      const slug = m[1];
      if (!hints.has(slug)) {
        rank += 1;
        hints.set(slug, {track: currentTrack, readmeRank: rank});
      }
    }
  }
  return hints;
}

function normalizeTrackName(value) {
  if (!value) return null;
  const s = String(value).trim().toLowerCase();
  if (s === "principles" || /原则|方法论|methodology/.test(s)) return "principles";
  if (s === "lossless" || /无损|01-lossless/.test(s)) return "lossless";
  if (s === "lossy" || /有损|量化|quant|roofline|02-lossy/.test(s)) return "lossy";
  if (s === "notes" || /笔记|工程|notes|other/.test(s)) return "notes";
  return null;
}

function classifyTrack({slug, title, principle, explicitTrack, readmeTrack}) {
  return (
    normalizeTrackName(explicitTrack) ||
    normalizeTrackName(readmeTrack) ||
    normalizeTrackName(principle) ||
    (/principles|原则|方法论/i.test(slug + " " + title) ? "principles" : null) ||
    (/lossless|无损/i.test(slug + " " + title) ? "lossless" : null) ||
    (/(?:lossy|quant|fp4|fp8|int4|int8|roofline|有损|量化)/i.test(slug + " " + title) ? "lossy" : null) ||
    "notes"
  );
}

function parseSortKey(slug, explicitOrder, readmeRank) {
  if (explicitOrder != null && explicitOrder !== "" && Number.isFinite(Number(explicitOrder))) {
    const n = Number(explicitOrder);
    return {group: 0, major: Math.floor(n), minor: n - Math.floor(n), suffix: "", rank: readmeRank ?? 9999, slug};
  }
  const baseName = slug.split("/").pop() || slug;
  const m = /^(\d+)(?:\.(\d+)|([a-z]+))?(?:[-_]|$)/i.exec(baseName);
  if (m) {
    const label = m[1] + (m[2] ? "." + m[2] : m[3] ? m[3].toLowerCase() : "");
    return {
      group: 0,
      major: Number(m[1]),
      minor: m[2] ? Number("0." + m[2]) : 0,
      suffix: (m[3] || "").toLowerCase(),
      rank: readmeRank ?? 9999,
      slug,
      label
    };
  }
  if (readmeRank != null) {
    return {group: 1, major: readmeRank, minor: 0, suffix: "", rank: readmeRank, slug, label: ""};
  }
  return {group: 2, major: 9999, minor: 0, suffix: "", rank: 9999, slug, label: ""};
}

function compareSortKeys(a, b) {
  if (a.group !== b.group) return a.group - b.group;
  if (a.major !== b.major) return a.major - b.major;
  if (a.minor !== b.minor) return a.minor - b.minor;
  if (a.suffix !== b.suffix) return a.suffix.localeCompare(b.suffix);
  if (a.rank !== b.rank) return a.rank - b.rank;
  return a.slug.localeCompare(b.slug, undefined, {numeric: true});
}

function makeShortTitle(title) {
  let s = title.replace(/^实例\s*\d+[：:]\s*/, "");
  const dashIdx = s.indexOf("——");
  if (dashIdx > 6) s = s.slice(0, dashIdx);
  const colonIdx = s.indexOf("：");
  if (colonIdx > 6 && s.length > 26) s = s.slice(0, colonIdx);
  return s.trim();
}

function estimateReading(markdown) {
  const withoutCode = markdown.replace(/```[\s\S]*?```/g, " ");
  const plain = stripMarkdownInline(withoutCode.replace(/^#+\s*/gm, "").replace(/^>\s*/gm, ""));
  const cjk = (plain.match(/[\u4e00-\u9fff]/g) || []).length;
  const latinWords = (plain.replace(/[\u4e00-\u9fff]/g, " ").match(/[A-Za-z0-9_./+-]+/g) || []).length;
  const minutes = Math.max(1, Math.round(cjk / 350 + latinWords / 220));
  return {cjk, latinWords, totalChars: cjk + latinWords, minutes};
}

function parsePostRecord(raw, readmeHints = new Map()) {
  const file = raw.file || raw.filename || "";
  const slug = file.replace(/\.md$/i, "");
  const {meta, body: markdown} = parseFrontMatter(raw.markdown || "");
  const hint = readmeHints.get(slug) || {};

  const h1Match = /^#\s+(.+)$/m.exec(markdown);
  const title = meta.title || (h1Match ? stripMarkdownInline(h1Match[1]) : slug);

  const summaryMatch = /^>\s*\*\*摘要\*\*[：:]\s*(.+)$/m.exec(markdown);
  const effectMatch = /^>\s*\*\*(?:核心效果|核心结论)\*\*[：:]\s*(.+)$/m.exec(markdown);
  const principleMatch = /^>\s*\*\*所属原则\*\*[：:]\s*(.+)$/m.exec(markdown);
  const explicitTrackMatch = /^>\s*\*\*(?:分类|轨道|类别|Track|Category)\*\*[：:]\s*(.+)$/im.exec(markdown);

  let summary = meta.summary || "";
  if (!summary && summaryMatch) {
    summary = stripMarkdownInline(summaryMatch[1]);
  } else if (!summary) {
    const bodyAfterQuote = markdown.replace(/^#.*$/m, "").replace(/^(?:\s*>.*|\s*---\s*|\s*)$/gm, "");
    const firstPara = bodyAfterQuote
      .split(/\n\s*\n/)
      .map(p => p.trim())
      .find(p => p && !p.startsWith("#") && !p.startsWith("```") && !p.startsWith("|"));
    summary = firstPara ? stripMarkdownInline(firstPara) : "";
  }

  const highlight = effectMatch ? stripMarkdownInline(effectMatch[1]) : "";
  const principle = principleMatch ? stripMarkdownInline(principleMatch[1]) : "";
  const explicitTrack = meta.track || meta.category || (explicitTrackMatch ? stripMarkdownInline(explicitTrackMatch[1]) : "");
  const track = classifyTrack({slug, title, principle, explicitTrack, readmeTrack: hint.track});
  const sortKey = parseSortKey(slug, meta.order, hint.readmeRank);
  const num = sortKey.label || "";
  const reading = estimateReading(markdown);

  const plainText = stripMarkdownInline(
    markdown
      .replace(/```[^\n]*\n([\s\S]*?)```/g, " $1 ")
      .replace(/^#+\s*/gm, " ")
      .replace(/^>\s*/gm, " ")
      .replace(/\|/g, " ")
  );

  return {
    file,
    slug,
    num,
    sortKey,
    title,
    shortTitle: makeShortTitle(title),
    track,
    summary,
    highlight,
    principle,
    reading,
    markdown,
    plainText,
    searchText: (title + " " + summary + " " + highlight + " " + plainText).toLowerCase()
  };
}

async function readBlogRecords() {
  // 1. Embedded full posts (standalone offline HTML build).
  const embedded = document.querySelector("#blog-posts-data");
  if (embedded?.textContent.trim()) {
    return JSON.parse(embedded.textContent);
  }

  // 2. Auto-discovered manifest (GitHub Pages Jekyll site.static_files).
  const manifestEl = document.querySelector("#blog-manifest-data");
  if (manifestEl?.textContent.trim()) {
    const manifest = JSON.parse(manifestEl.textContent);
    const settled = await Promise.allSettled(
      manifest.map(async entry => {
        const resp = await fetch(entry.url, {cache: "no-cache"});
        if (!resp.ok) throw new Error(entry.file + " (HTTP " + resp.status + ")");
        return {file: entry.file, markdown: await resp.text()};
      })
    );
    const loaded = settled.filter(r => r.status === "fulfilled").map(r => r.value);
    if (!loaded.length && manifest.length) {
      throw new ReportError("无法读取专栏 Markdown 文件。", "Failed to fetch blog Markdown files.");
    }
    return loaded;
  }

  // 3. Dynamic API endpoint (local backend/server.py).
  const url = document.querySelector('meta[name="blog-data-url"]')?.content || "/api/blogs";
  const response = await fetch(url, {headers: {Accept: "application/json"}, cache: "no-cache"});
  if (!response.ok) {
    throw new ReportError("读取专栏文章失败（HTTP " + response.status + "）。", "Failed to load blog posts (HTTP " + response.status + ").");
  }
  const data = await response.json();
  return Array.isArray(data) ? data : data.posts || [];
}

function resolveBlogAsset(src) {
  if (/^(?:https?:|data:|\/)/i.test(src)) return src;
  const base = document.querySelector('meta[name="blog-base-url"]')?.content || "/blogs/";
  const cleanBase = base.endsWith("/") ? base : base + "/";
  return cleanBase + src.replace(/^\.\//, "");
}

function buildSnippet(text, query) {
  const lower = text.toLowerCase();
  const idx = lower.indexOf(query);
  if (idx === -1) return "";
  const start = Math.max(0, idx - 34);
  const end = Math.min(text.length, idx + query.length + 72);
  const prefix = start > 0 ? "…" : "";
  const suffix = end < text.length ? "…" : "";
  const before = window.RooflineMarkdown.escapeHtml(text.slice(start, idx));
  const hit = window.RooflineMarkdown.escapeHtml(text.slice(idx, idx + query.length));
  const after = window.RooflineMarkdown.escapeHtml(text.slice(idx + query.length, end));
  return prefix + before + "<mark>" + hit + "</mark>" + after + suffix;
}

function postUrl(slug, hash = "") {
  return slug ? "blog.html?post=" + encodeURIComponent(slug) + hash : "blog.html";
}

function copyText(text) {
  if (navigator.clipboard?.writeText) {
    return navigator.clipboard.writeText(text);
  }
  const area = document.createElement("textarea");
  area.value = text;
  area.style.position = "fixed";
  area.style.opacity = "0";
  document.body.append(area);
  area.select();
  document.execCommand("copy");
  area.remove();
  return Promise.resolve();
}

function mountBlog(rawRecords) {
  const readmeRaw = rawRecords.find(item => (item.file || "").toLowerCase() === "readme.md");
  const readmeHints = parseReadmeHints(readmeRaw?.markdown || "");
  const posts = rawRecords
    .filter(item => (item.file || "").toLowerCase() !== "readme.md")
    .map(item => parsePostRecord(item, readmeHints))
    .sort((a, b) => compareSortKeys(a.sortKey, b.sortKey));
  const postBySlug = new Map(posts.map(p => [p.slug, p]));

  let activeSlug = null;
  let activeTrack = "all";
  let searchQuery = "";
  let tocLinks = [];
  let tocHeadings = [];

  const sidebarNav = document.querySelector("#sidebar-posts");
  const navBlogHome = document.querySelector("#nav-blog-home");
  const indexView = document.querySelector("#index-view");
  const articleView = document.querySelector("#article-view");
  const postList = document.querySelector("#post-list");
  const trackFilter = document.querySelector("#track-filter");
  const searchInput = document.querySelector("#blog-search");
  const searchClear = document.querySelector("#search-clear");
  const measurementNote = document.querySelector("#measurement-note");
  const measurementNoteBody = document.querySelector("#measurement-note-body");
  const articleMeta = document.querySelector("#article-meta");
  const articleContent = document.querySelector("#article-content");
  const articlePager = document.querySelector("#article-pager");
  const articleToc = document.querySelector("#article-toc");
  const tocList = document.querySelector("#toc-list");
  const mobileSelect = document.querySelector("#mobile-post-select");
  const progressBar = document.querySelector("#reading-progress");
  const statusEl = document.querySelector("#blog-status");

  // Extract measurement policy note from blogs/README.md if available.
  if (readmeRaw?.markdown) {
    const noteMatch = /^>\s*(\*\*测量口径说明\*\*[\s\S]*?)(?:\n\n|\n---|$)/m.exec(
      readmeRaw.markdown.replace(/\r\n?/g, "\n")
    );
    if (noteMatch) {
      const rendered = window.RooflineMarkdown.renderMarkdown(noteMatch[1].replace(/^>\s?/gm, ""));
      measurementNoteBody.innerHTML = rendered.html;
      measurementNote.hidden = false;
    }
  }

  function updateSearchPlaceholder() {
    searchInput.placeholder = tr("搜索标题、算子、硬件或正文…", "Search titles, kernels, hardware, or text…");
  }

  function updateStatus() {
    setBilingualText(
      statusEl,
      posts.length + " 篇实战文章",
      posts.length + " optimization articles"
    );
  }

  function renderFilterButtons() {
    const buttons = [];
    const allBtn = document.createElement("button");
    allBtn.type = "button";
    allBtn.dataset.track = "all";
    allBtn.setAttribute("aria-pressed", String(activeTrack === "all"));
    allBtn.textContent = tr("全部", "All") + " (" + posts.length + ")";
    buttons.push(allBtn);

    for (const track of TRACKS) {
      const count = posts.filter(p => p.track === track.id).length;
      if (!count) continue;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.dataset.track = track.id;
      btn.setAttribute("aria-pressed", String(activeTrack === track.id));
      btn.textContent = tr(track.badgeZh, track.badgeEn) + " (" + count + ")";
      buttons.push(btn);
    }
    trackFilter.replaceChildren(...buttons);
  }

  function renderSidebar() {
    const groups = [];
    for (const track of TRACKS) {
      const trackPosts = posts.filter(p => p.track === track.id);
      if (!trackPosts.length) continue;
      const section = document.createElement("div");
      section.className = "nav-group";
      const heading = document.createElement("p");
      heading.className = "nav-group-title";
      heading.textContent = tr(track.badgeZh, track.badgeEn);
      section.append(heading);
      for (const post of trackPosts) {
        const link = document.createElement("a");
        link.className = "nav-post-link";
        link.href = postUrl(post.slug);
        link.dataset.postSlug = post.slug;
        if (post.slug === activeSlug) link.setAttribute("aria-current", "page");
        const num = document.createElement("span");
        num.className = "nav-num";
        num.textContent = post.num || "·";
        const label = document.createElement("span");
        label.textContent = post.shortTitle;
        link.append(num, label);
        section.append(link);
      }
      groups.push(section);
    }
    sidebarNav.replaceChildren(...groups);
    if (!activeSlug) navBlogHome.setAttribute("aria-current", "page");
    else navBlogHome.removeAttribute("aria-current");
  }

  function renderMobileSelect() {
    const options = [new Option(tr("← 返回专栏目录", "← All articles"), "")];
    for (const post of posts) {
      options.push(new Option((post.num ? post.num + " · " : "") + post.shortTitle, post.slug));
    }
    mobileSelect.replaceChildren(...options);
    mobileSelect.value = activeSlug || "";
  }

  function renderIndex() {
    const q = searchQuery.trim().toLowerCase();
    searchClear.hidden = !q;
    renderFilterButtons();

    const filtered = posts.filter(p => {
      if (activeTrack !== "all" && p.track !== activeTrack) return false;
      if (q && !p.searchText.includes(q)) return false;
      return true;
    });

    if (!filtered.length) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.textContent = tr("没有匹配的文章，请尝试其他关键词或切换分类。", "No matching articles. Try a different keyword or category.");
      postList.replaceChildren(empty);
      return;
    }

    const sections = [];
    for (const track of TRACKS) {
      const items = filtered.filter(p => p.track === track.id);
      if (!items.length) continue;

      const sec = document.createElement("section");
      sec.className = "track-section";

      const header = document.createElement("header");
      header.className = "track-header";
      const h2 = document.createElement("h2");
      h2.textContent = tr(track.zh, track.en);
      const count = document.createElement("span");
      count.className = "track-count";
      count.textContent = tr(items.length + " 篇", items.length + (items.length === 1 ? " article" : " articles"));
      header.append(h2, count);

      const grid = document.createElement("div");
      grid.className = "post-grid";

      for (const post of items) {
        const card = document.createElement("a");
        card.className = "post-card";
        card.href = postUrl(post.slug);
        card.dataset.postSlug = post.slug;

        const top = document.createElement("div");
        top.className = "post-card-top";
        const leftMeta = document.createElement("span");
        leftMeta.innerHTML =
          '<span class="post-num">' + window.RooflineMarkdown.escapeHtml(post.num || "•") + "</span>" +
          ' · <span class="track-badge" data-track="' + post.track + '">' +
          window.RooflineMarkdown.escapeHtml(tr(track.badgeZh, track.badgeEn)) + "</span>";
        const rightMeta = document.createElement("span");
        rightMeta.textContent = tr("约 " + post.reading.minutes + " 分钟", "~" + post.reading.minutes + " min read");
        top.append(leftMeta, rightMeta);

        const h3 = document.createElement("h3");
        h3.textContent = post.title;

        card.append(top, h3);

        if (q) {
          const snippet = buildSnippet(post.plainText, q);
          if (snippet) {
            const snipEl = document.createElement("p");
            snipEl.className = "post-card-snippet";
            snipEl.innerHTML = snippet;
            card.append(snipEl);
          }
        } else if (post.summary) {
          const p = document.createElement("p");
          p.className = "post-card-summary";
          p.textContent = post.summary;
          card.append(p);
        }

        if (post.highlight) {
          const hl = document.createElement("div");
          hl.className = "post-card-highlight";
          hl.textContent = post.highlight;
          card.append(hl);
        }

        grid.append(card);
      }

      sec.append(header, grid);
      sections.push(sec);
    }

    postList.replaceChildren(...sections);
  }

  function renderArticle(post) {
    const track = TRACK_MAP[post.track] || TRACKS[0];
    articleMeta.innerHTML =
      '<span class="track-badge" data-track="' + post.track + '">' +
        window.RooflineMarkdown.escapeHtml(tr(track.badgeZh, track.badgeEn)) +
      "</span>" +
      (post.num ? "<span>#" + window.RooflineMarkdown.escapeHtml(post.num) + "</span>" : "") +
      "<span>" + window.RooflineMarkdown.escapeHtml(tr("约 " + post.reading.minutes + " 分钟阅读", "~" + post.reading.minutes + " min read")) + "</span>";

    const {html, headings} = window.RooflineMarkdown.renderMarkdown(post.markdown, {
      resolvePostHref: (slug, hash) => {
        if (slug.toLowerCase() === "readme") return "blog.html";
        return postUrl(slug, hash);
      },
      resolveAssetHref: resolveBlogAsset
    });
    articleContent.innerHTML = html;
    translateMarkup(articleContent);

    tocHeadings = [];
    tocLinks = [];
    if (headings.length) {
      articleToc.hidden = false;
      const items = headings.map(h => {
        const li = document.createElement("li");
        const a = document.createElement("a");
        a.href = "#" + h.id;
        a.textContent = h.text;
        if (h.level === 3) a.className = "toc-l3";
        li.append(a);
        const headingEl = articleContent.querySelector("#" + h.id);
        if (headingEl) {
          tocHeadings.push(headingEl);
          tocLinks.push(a);
        }
        return li;
      });
      tocList.replaceChildren(...items);
    } else {
      articleToc.hidden = true;
      tocList.replaceChildren();
    }

    const idx = posts.findIndex(p => p.slug === post.slug);
    const prev = idx > 0 ? posts[idx - 1] : null;
    const next = idx >= 0 && idx < posts.length - 1 ? posts[idx + 1] : null;
    const pagerNodes = [];

    if (prev) {
      const a = document.createElement("a");
      a.className = "pager-card pager-prev";
      a.href = postUrl(prev.slug);
      a.dataset.postSlug = prev.slug;
      a.innerHTML =
        '<span class="pager-label">' + window.RooflineMarkdown.escapeHtml(tr("← 上一篇", "← Previous")) + "</span>" +
        '<span class="pager-title">' + window.RooflineMarkdown.escapeHtml((prev.num ? prev.num + " · " : "") + prev.shortTitle) + "</span>";
      pagerNodes.push(a);
    } else {
      pagerNodes.push(document.createElement("div"));
    }

    if (next) {
      const a = document.createElement("a");
      a.className = "pager-card pager-next";
      a.href = postUrl(next.slug);
      a.dataset.postSlug = next.slug;
      a.innerHTML =
        '<span class="pager-label">' + window.RooflineMarkdown.escapeHtml(tr("下一篇 →", "Next →")) + "</span>" +
        '<span class="pager-title">' + window.RooflineMarkdown.escapeHtml((next.num ? next.num + " · " : "") + next.shortTitle) + "</span>";
      pagerNodes.push(a);
    }

    articlePager.replaceChildren(...pagerNodes);
    updateScrollState();
  }

  function openRoute(slug, {push = false, hash = ""} = {}) {
    const resolved = slug && postBySlug.has(slug) ? slug : null;
    activeSlug = resolved;

    if (push) {
      const nextUrl = postUrl(resolved, resolved ? hash : "");
      if (location.pathname.endsWith("blog.html") || location.search || location.hash) {
        history.pushState({slug: resolved}, "", nextUrl);
      } else {
        history.pushState({slug: resolved}, "", resolved ? "?post=" + encodeURIComponent(resolved) + hash : location.pathname);
      }
    }

    indexView.hidden = Boolean(resolved);
    articleView.hidden = !resolved;

    if (resolved) {
      const post = postBySlug.get(resolved);
      renderArticle(post);
      document.title = post.shortTitle + " · Roofline";
      if (hash) {
        const target = articleContent.querySelector(hash);
        if (target) target.scrollIntoView();
        else window.scrollTo(0, 0);
      } else {
        window.scrollTo(0, 0);
      }
    } else {
      progressBar.style.width = "0";
      document.title = tr("Roofline · 推理优化专栏", "Roofline · Optimization blog");
      renderIndex();
      if (push) window.scrollTo(0, 0);
    }

    renderSidebar();
    renderMobileSelect();
  }

  function updateScrollState() {
    if (!activeSlug) {
      progressBar.style.width = "0";
      return;
    }
    const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
    const pct = Math.min(100, Math.max(0, (window.scrollY / maxScroll) * 100));
    progressBar.style.width = pct.toFixed(1) + "%";

    if (!tocHeadings.length) return;
    let activeIdx = 0;
    for (let i = 0; i < tocHeadings.length; i += 1) {
      if (tocHeadings[i].getBoundingClientRect().top <= 110) activeIdx = i;
      else break;
    }
    for (let i = 0; i < tocLinks.length; i += 1) {
      if (i === activeIdx) tocLinks[i].setAttribute("aria-current", "location");
      else tocLinks[i].removeAttribute("aria-current");
    }
  }

  document.addEventListener("click", ev => {
    const copyBtn = ev.target.closest(".copy-code");
    if (copyBtn) {
      const code = copyBtn.closest(".code-block")?.querySelector("pre code")?.textContent ?? "";
      copyText(code).then(() => {
        copyBtn.dataset.copied = "true";
        copyBtn.textContent = tr("已复制", "Copied");
        setTimeout(() => {
          copyBtn.dataset.copied = "false";
          copyBtn.textContent = tr("复制", "Copy");
        }, 1600);
      });
      return;
    }

    const link = ev.target.closest("a[data-post-slug]");
    if (link && !ev.metaKey && !ev.ctrlKey && !ev.shiftKey && !ev.altKey && ev.button === 0) {
      const slug = link.dataset.postSlug;
      if (slug.toLowerCase() === "readme") {
        ev.preventDefault();
        openRoute(null, {push: true});
        return;
      }
      if (postBySlug.has(slug)) {
        ev.preventDefault();
        openRoute(slug, {push: true, hash: link.hash || ""});
      }
    }
  });

  document.querySelector("#back-to-index").addEventListener("click", ev => {
    if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
    ev.preventDefault();
    openRoute(null, {push: true});
  });

  navBlogHome.addEventListener("click", ev => {
    if (ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
    ev.preventDefault();
    openRoute(null, {push: true});
  });

  trackFilter.addEventListener("click", ev => {
    const btn = ev.target.closest("button[data-track]");
    if (!btn || btn.dataset.track === activeTrack) return;
    activeTrack = btn.dataset.track;
    renderIndex();
  });

  searchInput.addEventListener("input", () => {
    searchQuery = searchInput.value;
    renderIndex();
  });

  searchClear.addEventListener("click", () => {
    searchQuery = "";
    searchInput.value = "";
    searchInput.focus();
    renderIndex();
  });

  mobileSelect.addEventListener("change", () => {
    openRoute(mobileSelect.value || null, {push: true});
  });

  window.addEventListener("popstate", () => {
    const params = new URLSearchParams(location.search);
    openRoute(params.get("post"), {push: false, hash: location.hash});
  });

  window.addEventListener("scroll", updateScrollState, {passive: true});
  window.addEventListener("resize", updateScrollState);

  const wideToc = window.matchMedia("(min-width: 1081px)");
  function syncTocOpen() {
    articleToc.open = wideToc.matches;
  }
  wideToc.addEventListener("change", syncTocOpen);
  syncTocOpen();

  document.addEventListener("report-language-change", () => {
    updateSearchPlaceholder();
    updateStatus();
    renderSidebar();
    renderMobileSelect();
    if (activeSlug) {
      const post = postBySlug.get(activeSlug);
      if (post) renderArticle(post);
    } else {
      document.title = tr("Roofline · 推理优化专栏", "Roofline · Optimization blog");
      renderIndex();
    }
  });

  updateSearchPlaceholder();
  updateStatus();

  const initialParams = new URLSearchParams(location.search);
  openRoute(initialParams.get("post"), {push: false, hash: location.hash});
}

async function initBlog() {
  const statusEl = document.querySelector("#blog-status");
  try {
    const records = await readBlogRecords();
    mountBlog(records);
  } catch (err) {
    statusEl.dataset.error = "true";
    const zh = err?.message || "无法加载专栏文章。";
    const en = err?.englishMessage || err?.message || "Could not load blog posts.";
    setBilingualText(statusEl, zh, en);
  }
}

initBlog();
