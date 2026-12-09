"use strict";

(function () {
  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatInlineMath(expr) {
    let out = escapeHtml(expr.trim());
    out = out.replace(/\^\{([^}]+)\}/g, (_, g) => "<sup>" + g.replace(/-/g, "&minus;") + "</sup>");
    out = out.replace(/\^([A-Za-z0-9]+)/g, "<sup>$1</sup>");
    out = out.replace(/_\{([^}]+)\}/g, "<sub>$1</sub>");
    out = out.replace(/_([A-Za-z0-9]+)/g, "<sub>$1</sub>");
    out = out.replace(/\b([A-Za-z])\b/g, "<i>$1</i>");
    return '<span class="math">' + out + "</span>";
  }

  function highlightPython(code) {
    const tokenRe = /("""[\s\S]*?"""|'''[\s\S]*?'''|#[^\n]*|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|@[A-Za-z_][\w.]*|\b(?:def|class|return|if|elif|else|for|while|in|not|and|or|is|import|from|as|with|try|except|finally|raise|yield|lambda|pass|break|continue|True|False|None|assert)\b|\b(?:0x[0-9a-fA-F]+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b)/g;
    let out = "";
    let last = 0;
    for (const match of code.matchAll(tokenRe)) {
      const idx = match.index;
      if (idx > last) out += escapeHtml(code.slice(last, idx));
      const tok = match[0];
      let cls = "tok-num";
      if (tok.startsWith("#")) cls = "tok-com";
      else if (tok.startsWith('"') || tok.startsWith("'")) cls = "tok-str";
      else if (tok.startsWith("@")) cls = "tok-dec";
      else if (/^[A-Za-z]/.test(tok)) cls = "tok-kw";
      out += '<span class="' + cls + '">' + escapeHtml(tok) + "</span>";
      last = idx + tok.length;
    }
    if (last < code.length) out += escapeHtml(code.slice(last));
    return out;
  }

  function highlightShell(code) {
    const tokenRe = /(#[^\n]*|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|\b(?:export|echo|cd|python3?|git|mkdir|pip|pytest|bash|sh)\b|\b[A-Z][A-Z0-9_]{2,}(?==))/g;
    let out = "";
    let last = 0;
    for (const match of code.matchAll(tokenRe)) {
      const idx = match.index;
      if (idx > last) out += escapeHtml(code.slice(last, idx));
      const tok = match[0];
      let cls = "tok-kw";
      if (tok.startsWith("#")) cls = "tok-com";
      else if (tok.startsWith('"') || tok.startsWith("'")) cls = "tok-str";
      else if (/^[A-Z]/.test(tok)) cls = "tok-dec";
      out += '<span class="' + cls + '">' + escapeHtml(tok) + "</span>";
      last = idx + tok.length;
    }
    if (last < code.length) out += escapeHtml(code.slice(last));
    return out;
  }

  function highlightCode(code, lang) {
    const norm = (lang || "").toLowerCase();
    if (norm === "python" || norm === "py") return highlightPython(code);
    if (norm === "bash" || norm === "sh" || norm === "shell") return highlightShell(code);
    return escapeHtml(code);
  }

  function renderInline(text, options = {}) {
    const slots = [];
    const stash = html => {
      const id = slots.length;
      slots.push(html);
      return "\uE000" + id + "\uE001";
    };

    // 1. Protect inline code spans first.
    let s = String(text).replace(/`([^`\n]+)`/g, (_, code) =>
      stash("<code>" + escapeHtml(code) + "</code>")
    );

    // 2. Preserve explicit <br> breaks (used in GFM tables) before HTML escaping.
    s = s.replace(/<br\s*\/?>/gi, () => stash("<br>"));
    s = escapeHtml(s);

    // 3. Inline math $...$ (single-line, non-empty, not flanked by spaces).
    s = s.replace(/\$([^\s$](?:[^$\n]*?[^\s$])?)\$/g, (_, expr) => stash(formatInlineMath(expr)));

    // 4. Images ![alt](src) before links.
    s = s.replace(/!\[([^\]]*)\]\(([^)\s]+)(?:\s+&quot;[^&]*&quot;)?\)/g, (_, alt, rawSrc) => {
      const src = rawSrc.replace(/&amp;/g, "&");
      const resolved = options.resolveAssetHref ? options.resolveAssetHref(src) : src;
      return stash(
        '<img src="' + escapeHtml(resolved) + '" alt="' + escapeHtml(alt) + '" loading="lazy">'
      );
    });

    // 5. Links [label](href).
    s = s.replace(/\[([^\]]+)\]\(([^)\s]+)(?:\s+&quot;[^&]*&quot;)?\)/g, (_, label, rawHref) => {
      const href = rawHref.replace(/&amp;/g, "&");
      const renderedLabel = formatEmphasis(label);
      const mdMatch = /^(?:\.\/)?([^#?]+?)\.md(?:#([^)]+))?$/i.exec(href);
      if (mdMatch && options.resolvePostHref) {
        const slug = mdMatch[1];
        const hash = mdMatch[2] ? "#" + mdMatch[2] : "";
        const target = options.resolvePostHref(slug, hash);
        return stash(
          '<a href="' + escapeHtml(target) + '" data-post-slug="' + escapeHtml(slug) + '">' + renderedLabel + "</a>"
        );
      }
      if (/^https?:\/\//i.test(href)) {
        return stash(
          '<a href="' + escapeHtml(href) + '" target="_blank" rel="noopener noreferrer">' + renderedLabel + "</a>"
        );
      }
      return stash('<a href="' + escapeHtml(href) + '">' + renderedLabel + "</a>");
    });

    // 6. Emphasis & strikethrough.
    s = formatEmphasis(s);

    // 7. Restore stashed fragments (multiple passes in case links wrapped code spans).
    for (let pass = 0; pass < 3 && s.includes("\uE000"); pass += 1) {
      s = s.replace(/\uE000(\d+)\uE001/g, (_, idx) => slots[Number(idx)] ?? "");
    }
    return s;
  }

  function formatEmphasis(s) {
    return s
      .replace(/\*\*\*([^*\n]+?)\*\*\*/g, "<strong><em>$1</em></strong>")
      .replace(/\*\*([^*\n]+?)\*\*/g, "<strong>$1</strong>")
      .replace(/~~([^~\n]+?)~~/g, "<del>$1</del>")
      .replace(/(^|[^*])\*([^*\n]+?)\*(?!\*)/g, "$1<em>$2</em>");
  }

  function splitTableRow(line) {
    let trimmed = line.trim();
    if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
    if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
    const cells = [];
    let current = "";
    let inCode = false;
    for (let i = 0; i < trimmed.length; i += 1) {
      const ch = trimmed[i];
      if (ch === "`") {
        inCode = !inCode;
        current += ch;
      } else if (ch === "\\" && trimmed[i + 1] === "|") {
        current += "|";
        i += 1;
      } else if (ch === "|" && !inCode) {
        cells.push(current.trim());
        current = "";
      } else {
        current += ch;
      }
    }
    cells.push(current.trim());
    return cells;
  }

  function parseTableAlignment(line) {
    const trimmed = line.trim();
    if (!trimmed.includes("|")) return null;
    const cells = splitTableRow(trimmed);
    if (!cells.length) return null;
    const aligns = [];
    for (const cell of cells) {
      if (!/^:?-{2,}:?$/.test(cell)) return null;
      if (cell.startsWith(":") && cell.endsWith(":")) aligns.push("center");
      else if (cell.endsWith(":")) aligns.push("right");
      else if (cell.startsWith(":")) aligns.push("left");
      else aligns.push("");
    }
    return aligns;
  }

  function stripLeadingIndent(line, spaces) {
    let removed = 0;
    let i = 0;
    while (i < line.length && removed < spaces) {
      if (line[i] === " ") {
        removed += 1;
        i += 1;
      } else if (line[i] === "\t") {
        removed += 2;
        i += 1;
      } else {
        break;
      }
    }
    return line.slice(i);
  }

  function countIndent(line) {
    let n = 0;
    for (const ch of line) {
      if (ch === " ") n += 1;
      else if (ch === "\t") n += 2;
      else break;
    }
    return n;
  }

  function renderMarkdown(markdown, options = {}) {
    const headings = [];
    let headingCounter = 0;
    const lines = String(markdown || "").replace(/\r\n?/g, "\n").split("\n");

    function isBlockStart(line, nextLine) {
      if (!line.trim()) return true;
      if (/^\s*```/.test(line)) return true;
      if (/^\s*#{1,6}\s+/.test(line)) return true;
      if (/^\s*(?:---+|\*\*\*+|___+)\s*$/.test(line)) return true;
      if (/^\s*>\s?/.test(line)) return true;
      if (/^\s*(?:[-*+]|\d+\.)\s+/.test(line)) return true;
      if (line.includes("|") && nextLine && parseTableAlignment(nextLine)) return true;
      return false;
    }

    function renderBlocks(blockLines, depth = 0) {
      const html = [];
      let i = 0;

      while (i < blockLines.length) {
        const line = blockLines[i];
        const trimmed = line.trim();

        if (!trimmed) {
          i += 1;
          continue;
        }

        // Fenced code block
        const fenceMatch = /^\s*```([^\s`]*)\s*$/.exec(line);
        if (fenceMatch) {
          const lang = fenceMatch[1] || "";
          const baseIndent = countIndent(line);
          const codeLines = [];
          i += 1;
          while (i < blockLines.length && !/^\s*```\s*$/.test(blockLines[i])) {
            codeLines.push(stripLeadingIndent(blockLines[i], baseIndent));
            i += 1;
          }
          if (i < blockLines.length) i += 1;
          const rawCode = codeLines.join("\n");
          const label = lang || "text";
          const isDiagram = !lang || lang.toLowerCase() === "text";
          html.push(
            '<div class="code-block' + (isDiagram ? " code-diagram" : "") + '">' +
              '<div class="code-bar">' +
                '<span class="code-lang">' + escapeHtml(label) + "</span>" +
                '<button type="button" class="copy-code" data-en="Copy">复制</button>' +
              "</div>" +
              '<pre><code class="lang-' + escapeHtml(label.toLowerCase()) + '">' +
                highlightCode(rawCode, lang) +
              "</code></pre>" +
            "</div>"
          );
          continue;
        }

        // Horizontal rule
        if (/^\s*(?:---+|\*\*\*+|___+)\s*$/.test(line)) {
          html.push("<hr>");
          i += 1;
          continue;
        }

        // ATX Heading
        const headingMatch = /^\s*(#{1,6})\s+(.+?)\s*#*\s*$/.exec(line);
        if (headingMatch) {
          const level = headingMatch[1].length;
          const rawText = headingMatch[2];
          headingCounter += 1;
          const id = "sec-" + headingCounter;
          const plainText = rawText
            .replace(/`([^`]+)`/g, "$1")
            .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
            .replace(/[*~]/g, "")
            .trim();
          if (level >= 2 && level <= 3 && depth === 0) {
            headings.push({id, level, text: plainText});
          }
          html.push("<h" + level + ' id="' + id + '">' + renderInline(rawText, options) + "</h" + level + ">");
          i += 1;
          continue;
        }

        // Blockquote
        if (/^\s*>\s?/.test(line)) {
          const quoteLines = [];
          while (i < blockLines.length && /^\s*>\s?/.test(blockLines[i])) {
            quoteLines.push(blockLines[i].replace(/^\s*>\s?/, ""));
            i += 1;
          }
          html.push("<blockquote>" + renderBlocks(quoteLines, depth + 1) + "</blockquote>");
          continue;
        }

        // GFM Table
        if (line.includes("|") && i + 1 < blockLines.length) {
          const aligns = parseTableAlignment(blockLines[i + 1]);
          if (aligns) {
            const headers = splitTableRow(line);
            i += 2;
            const rows = [];
            while (i < blockLines.length && blockLines[i].trim() && blockLines[i].includes("|")) {
              rows.push(splitTableRow(blockLines[i]));
              i += 1;
            }
            const colAttr = idx => (aligns[idx] ? ' style="text-align:' + aligns[idx] + '"' : "");
            const thead =
              "<thead><tr>" +
              headers.map((cell, idx) => "<th" + colAttr(idx) + ">" + renderInline(cell, options) + "</th>").join("") +
              "</tr></thead>";
            const tbody =
              "<tbody>" +
              rows
                .map(
                  row =>
                    "<tr>" +
                    headers
                      .map((_, idx) => "<td" + colAttr(idx) + ">" + renderInline(row[idx] ?? "", options) + "</td>")
                      .join("") +
                    "</tr>"
                )
                .join("") +
              "</tbody>";
            html.push('<div class="table-wrap"><table>' + thead + tbody + "</table></div>");
            continue;
          }
        }

        // Ordered or unordered list
        const listMatch = /^(\s*)(?:([-*+])|(\d+)\.)\s+(.*)$/.exec(line);
        if (listMatch) {
          const baseIndent = countIndent(listMatch[1]);
          const ordered = Boolean(listMatch[3]);
          const startNum = ordered ? Number(listMatch[3]) : 1;
          const items = [];

          while (i < blockLines.length) {
            const cur = blockLines[i];
            const itemMatch = ordered
              ? /^(\s*)\d+\.\s+(.*)$/.exec(cur)
              : /^(\s*)[-*+]\s+(.*)$/.exec(cur);
            if (!itemMatch || countIndent(itemMatch[1]) !== baseIndent) break;

            const itemLines = [itemMatch[2]];
            const contentIndent = baseIndent + (ordered ? cur.indexOf(".") - baseIndent + 2 : 2);
            i += 1;

            while (i < blockLines.length) {
              const next = blockLines[i];
              if (!next.trim()) {
                // Keep blank line if followed by a more-indented continuation line.
                let look = i + 1;
                while (look < blockLines.length && !blockLines[look].trim()) look += 1;
                if (look < blockLines.length && countIndent(blockLines[look]) > baseIndent) {
                  itemLines.push("");
                  i += 1;
                  continue;
                }
                break;
              }
              const nextIndent = countIndent(next);
              const nextSibling = ordered
                ? /^(\s*)\d+\.\s+/.exec(next)
                : /^(\s*)[-*+]\s+/.exec(next);
              if (nextSibling && nextIndent === baseIndent) break;
              if (nextIndent > baseIndent) {
                itemLines.push(stripLeadingIndent(next, Math.min(nextIndent, contentIndent)));
                i += 1;
                continue;
              }
              break;
            }

            const renderedItem = renderBlocks(itemLines, depth + 1);
            // Unwrap a single tight <p>...</p> for cleaner list markup.
            const unwrapped = /^<p>([\s\S]*)<\/p>$/.exec(renderedItem);
            const inner = unwrapped && !unwrapped[1].includes("</p>") ? unwrapped[1] : renderedItem;
            items.push("<li>" + inner + "</li>");
          }

          const tag = ordered ? "ol" : "ul";
          const startAttr = ordered && startNum !== 1 ? ' start="' + startNum + '"' : "";
          html.push("<" + tag + startAttr + ">" + items.join("") + "</" + tag + ">");
          continue;
        }

        // Paragraph (supports two-space hard line breaks)
        const paraLines = [];
        while (i < blockLines.length && blockLines[i].trim()) {
          if (paraLines.length > 0 && isBlockStart(blockLines[i], blockLines[i + 1])) break;
          paraLines.push(blockLines[i]);
          i += 1;
        }
        const joined = paraLines
          .map((pLine, idx) => {
            const hardBreak = /  $/.test(pLine) && idx < paraLines.length - 1;
            return renderInline(pLine.trim(), options) + (hardBreak ? "<br>" : idx < paraLines.length - 1 ? "\n" : "");
          })
          .join("");
        html.push("<p>" + joined + "</p>");
      }

      return html.join("\n");
    }

    const html = renderBlocks(lines, 0);
    return {html, headings};
  }

  window.RooflineMarkdown = {renderMarkdown, escapeHtml};
})();
