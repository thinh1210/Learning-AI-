#!/usr/bin/env node
/**
 * Normalizes hardcoded dark-mode inline CSS colors in simulations/*.html and non-canvas DOM HTML
 * strings in simulations/scripts/*.js into semantic Warm Paper & Ink CSS variables,
 * wraps canvas containers in .canvas-stage, and points theory links to companion .html pages.
 */
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const SIM_DIR = path.join(ROOT, 'html/simulations');
const SCRIPTS_DIR = path.join(SIM_DIR, 'scripts');

function mapTextColorToken(hex) {
  switch (hex.toLowerCase()) {
    case '#fff':
    case '#ffffff':
    case '#f8fafc':
    case '#f3f4f6':
    case '#f9fafb':
      return 'var(--text-bright)';
    case '#e2e8f0':
    case '#e5e7eb':
    case '#d1d5db':
    case '#cbd5e1':
    case '#e0e7ff':
    case '#dbeafe':
      return 'var(--text-main)';
    case '#94a3b8':
    case '#9ca3af':
    case '#6b7280':
      return 'var(--text-muted)';
    case '#67e8f9':
    case '#a5f3fc':
    case '#38bdf8':
    case '#22d3ee':
      return 'var(--accent-cyan)';
    case '#fcd34d':
    case '#fde68a':
    case '#fbbf24':
      return 'var(--accent-amber)';
    case '#fda4af':
    case '#fecdd3':
    case '#f43f5e':
      return 'var(--accent-rose)';
    case '#a5b4fc':
    case '#818cf8':
    case '#c7d2fe':
    case '#93c5fd':
      return 'var(--accent-indigo)';
    case '#c4b5fd':
    case '#d8b4fe':
      return 'var(--accent-purple)';
    case '#6ee7b7':
    case '#a7f3d0':
    case '#86efac':
    case '#34d399':
      return 'var(--accent-emerald)';
    default:
      return hex;
  }
}

function normalizeInlineStyleCss(str, { isButtonOrLogo = false, isCanvasWrap = false } = {}) {
  let s = str;
  // Normalize dark translucent backgrounds -> subtle paper surface
  if (!isCanvasWrap) {
    s = s.replace(/background(?:-color)?:\s*#090d16/gi, 'background: var(--bg-subtle)');
    s = s.replace(/background(?:-color)?:\s*rgba\(\s*(?:15,\s*23,\s*42|13,\s*18,\s*31|17,\s*24,\s*39|30,\s*41,\s*59|255,\s*255,\s*255)\s*,\s*0?\.\d+\s*\)/gi, 'background: var(--bg-subtle)');
    s = s.replace(/linear-gradient\([^)]*(?:17,\s*24,\s*39|15,\s*23,\s*42)[^)]*\)/gi, 'var(--bg-subtle)');
    s = s.replace(/box-shadow:\s*[^;]*(?:99,\s*102,\s*241|6,\s*182,\s*212)[^;]*;?/gi, '');
    s = s.replace(/border:\s*1px solid rgba\(255,\s*255,\s*255,\s*0?\.\d+\)/gi, 'border: 1px solid var(--border-color)');
  }
  if (!isButtonOrLogo) {
    s = s.replace(/(^|[;\s"'])color:\s*(#(?:fff|ffffff|f8fafc|f3f4f6|f9fafb|e2e8f0|e5e7eb|d1d5db|cbd5e1|e0e7ff|dbeafe|94a3b8|9ca3af|6b7280|67e8f9|a5f3fc|38bdf8|22d3ee|fcd34d|fde68a|fbbf24|fda4af|fecdd3|f43f5e|a5b4fc|818cf8|c7d2fe|93c5fd|c4b5fd|d8b4fe|6ee7b7|a7f3d0|86efac|34d399))\b/gi, (_, pre, hex) => {
      return `${pre}color: ${mapTextColorToken(hex)}`;
    });
  }
  return s;
}

function normalizeHtmlFile(filePath) {
  let html = fs.readFileSync(filePath, 'utf-8');

  // 1. Canvas containers using background: #090d16 -> class="canvas-stage"
  html = html.replace(/<div\s+style="([^"]*background:\s*#090d16[^"]*)">(\s*<canvas\b)/gi, '<div class="canvas-stage">$2');

  // 2. Transform style="..." attributes safely tag by tag (preserving .btn/.brand-logo white text)
  html = html.replace(/<([a-z0-9]+)([^>]*?)\sstyle="([^"]*)"([^>]*)>/gi, (m, tag, before, styleVal, after) => {
    const attrs = before + ' ' + after;
    const isBtn = /class="[^"]*\b(btn|brand-logo)\b[^"]*"/i.test(attrs) && /background/i.test(styleVal);
    // Keep hero particle canvas wrapper harmless if present
    const nextStyle = normalizeInlineStyleCss(styleVal, { isButtonOrLogo: isBtn });
    return `<${tag}${before} style="${nextStyle}"${after}>`;
  });

  // 3. Remove emoji hero particle canvas element if present
  html = html.replace(/\s*<canvas id="hero-particles-canvas"[^>]*><\/canvas>\n?/g, '\n');

  // 4. Clean inline pill style in index.html header CTA buttons if colored background has black text override
  html = html.replace(/background:\s*linear-gradient\(135deg,\s*var\(--accent-amber\),\s*#d97706\);\s*color:\s*#000;/gi, 'background: var(--accent-amber); border-color: var(--accent-amber); color: #ffffff;');
  html = html.replace(/background:\s*linear-gradient\([^)]+\)/gi, (g) => {
    if (g.includes('--accent-emerald')) return 'background: var(--accent-emerald); border-color: var(--accent-emerald); color: #ffffff';
    if (g.includes('--accent-rose')) return 'background: var(--accent-rose); border-color: var(--accent-rose); color: #ffffff';
    if (g.includes('--accent-purple')) return 'background: var(--accent-purple); color: #ffffff';
    if (g.includes('--accent-indigo')) return 'background: var(--accent-indigo); color: #ffffff';
    return g;
  });

  // 5. Point relative Markdown theory links inside simulations/*.html to their companion .html pages
  html = html.replace(/href="(\.\.\/(?:docs|papers)\/[^"#]+)\.md((?:#[^"]*)?)"/gi, 'href="$1.html$2"');

  fs.writeFileSync(filePath, html, 'utf-8');
}

function normalizeJsFile(filePath) {
  // Never alter Canvas 2D ctx drawing colors (which live on dark .canvas-stage background)
  const lines = fs.readFileSync(filePath, 'utf-8').split('\n');
  const out = lines.map(line => {
    const trimmed = line.trim();
    if (/^(ctx\.|const .*Color|let .*color|.*fillStyle|.*strokeStyle|.*shadowColor|.*rgba\(255,\s*255,\s*255.*ctx)/.test(trimmed)) {
      return line;
    }
    if (trimmed.includes('ctx.') || trimmed.includes('createLinearGradient')) {
      return line;
    }
    // Only normalize HTML fragment lines containing style="..." or innerHTML HTML markup
    if (line.includes('style=') || line.includes('background') || line.includes('innerHTML') || line.includes('color:')) {
      return normalizeInlineStyleCss(line, { isButtonOrLogo: false });
    }
    return line;
  });
  fs.writeFileSync(filePath, out.join('\n'), 'utf-8');
}

function main() {
  const htmlFiles = fs.readdirSync(SIM_DIR).filter(f => f.endsWith('.html'));
  htmlFiles.forEach(f => normalizeHtmlFile(path.join(SIM_DIR, f)));

  const jsFiles = fs.readdirSync(SCRIPTS_DIR).filter(f => f.endsWith('.js') && !f.startsWith('book_'));
  jsFiles.forEach(f => normalizeJsFile(path.join(SCRIPTS_DIR, f)));

  console.log(`✅ Normalized theme styles across ${htmlFiles.length} HTML files and ${jsFiles.length} JS simulator scripts.`);
}

main();
