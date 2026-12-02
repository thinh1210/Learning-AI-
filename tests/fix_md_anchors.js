#!/usr/bin/env node
/**
 * Fix/verify GitHub-style anchor links in a Markdown file.
 *
 * Usage:
 *   node tests/fix_md_anchors.js <file.md>            # report mismatches
 *   node tests/fix_md_anchors.js <file.md> --write    # rewrite #anchor-p-nn placeholders
 *
 * Anchor algorithm (mirrors GitHub/GFM slugger):
 *   1. lowercase
 *   2. strip everything that is not a letter, number, space, hyphen or underscore
 *   3. replace runs of spaces with a single hyphen
 *
 * Vietnamese diacritics are letters and are preserved.
 */
const fs = require('fs');

const LETTER = /[\p{L}\p{N}\s_-]/u;

function slugify(heading) {
  const h = heading.trim().toLowerCase();
  let out = '';
  for (const ch of h) {
    if (LETTER.test(ch)) out += ch;
  }
  return out.replace(/\s/g, '-');
}

function main() {
  const file = process.argv[2];
  const write = process.argv.includes('--write');
  if (!file) {
    console.error('Usage: node tests/fix_md_anchors.js <file.md> [--write]');
    process.exit(1);
  }
  const raw = fs.readFileSync(file, 'utf-8');

  // Collect headings outside fenced code blocks
  const lines = raw.split('\n');
  let inFence = false;
  const headings = [];
  for (const line of lines) {
    if (/^\s*```/.test(line)) { inFence = !inFence; continue; }
    if (inFence) continue;
    const m = /^(#{1,6})\s+(.*\S)\s*$/.exec(line);
    if (m) headings.push(m[2]);
  }

  // Map code -> slug, using the heading that starts with [P-nn]
  const byCode = new Map();
  for (const h of headings) {
    const m = /^\[(P-\d{2})\b/.exec(h);
    if (m) byCode.set(m[1], slugify(h));
  }

  let content = raw;
  const missing = [];
  content = content.replace(/#anchor-(p-\d{2})/g, (full, code) => {
    const key = code.toUpperCase();
    if (!byCode.has(key)) { missing.push(key); return full; }
    return '#' + byCode.get(key);
  });

  // Verify every produced anchor exists
  const anchors = new Set(headings.map(slugify));
  const linked = [...content.matchAll(/\]\(#([^)]+)\)/g)].map(m => m[1]);
  const broken = linked.filter(a => !anchors.has(a));

  if (write && content !== raw) {
    fs.writeFileSync(file, content, 'utf-8');
    console.log('✅ Rewrote anchors in', file);
  }

  console.log('Headings:', headings.length, '| P-codes found:', byCode.size);
  console.log('Anchor links:', linked.length, '| broken:', broken.length);
  if (missing.length) console.log('❌ Placeholders with no matching heading:', missing.join(', '));
  if (broken.length) {
    console.log('❌ Broken anchors:');
    broken.forEach(b => console.log('   -', b));
  }
  if (!missing.length && !broken.length) console.log('✅ All anchor links resolve to a heading.');

  process.exit(missing.length || broken.length ? 1 : 0);
}

main();
