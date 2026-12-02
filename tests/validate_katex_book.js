#!/usr/bin/env node
/**
 * Cổng 1 — Kiểm định cú pháp KaTeX cho toàn bộ công thức trong docs/book/**\/*.md
 *
 * Dùng lại cùng logic trích xuất với tests/validate_katex.js nhưng:
 *   - đệ quy qua mọi thư mục con của docs/book
 *   - bổ sung kiểm tra các macro bị cấm trong bộ sách (\begin{align}, \tag, \label)
 *
 * Cách chạy:
 *   node tests/validate_katex_book.js
 *   node tests/validate_katex_book.js --verbose
 *   node tests/validate_katex_book.js --dir docs/book
 */

const fs = require('fs');
const path = require('path');

function loadKatex() {
  try {
    return require('katex');
  } catch (err1) {
    try {
      return require('/tmp/katex-test/node_modules/katex');
    } catch (err2) {
      console.error('❌ Không tìm thấy module "katex".');
      process.exit(1);
    }
  }
}
const katex = loadKatex();

const ROOT = path.resolve(__dirname, '..');
const FORBIDDEN_MACROS = [
  { re: /\\begin\{align\*?\}/, name: '\\begin{align}' },
  { re: /\\tag\b/, name: '\\tag' },
  { re: /\\label\b/, name: '\\label' },
  { re: /\\begin\{equation\*?\}/, name: '\\begin{equation}' },
];

function stripMarkdownExclusions(content) {
  let cleaned = content.replace(/```[\s\S]*?```/g, '');
  cleaned = cleaned.replace(/`[^`\n]+`/g, '');
  cleaned = cleaned.replace(/<!--[\s\S]*?-->/g, '');
  return cleaned;
}

function extractMath(content) {
  const display = [];
  const inline = [];
  const syntaxErrors = [];

  const displayMarks = (content.match(/\$\$/g) || []).length;
  if (displayMarks % 2 !== 0) {
    syntaxErrors.push({ type: 'DELIMITER', error: `Số dấu '$$' là số lẻ (${displayMarks}) — có công thức display chưa đóng.` });
  }

  const displayRegex = /\$\$([\s\S]*?)\$\$/g;
  const sanitized = content.replace(displayRegex, (match, formula, offset) => {
    const trimmed = formula.trim();
    if (trimmed.length > 0) {
      display.push({ formula: trimmed, line: content.substring(0, offset).split('\n').length });
    }
    return ' DISPLAY_MATH_PLACEHOLDER ';
  });

  const inlineRegex = /(?<![\$\\])\$([^\s\$][^\$\n]*?[^\s\$]|[^\s\$])\$(?!\$)/g;
  let m;
  while ((m = inlineRegex.exec(sanitized)) !== null) {
    const formula = m[1].trim();
    if (!/^\d+(\.\d+)?$/.test(formula) && formula.length > 0) {
      inline.push({ formula, line: sanitized.substring(0, m.index).split('\n').length });
    }
  }
  return { display, inline, syntaxErrors };
}

function validateFormula(formula, displayMode) {
  try {
    katex.renderToString(formula, { displayMode, throwOnError: true, strict: false });
    return { valid: true };
  } catch (err) {
    return { valid: false, error: err.message };
  }
}

function walk(dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...walk(p));
    else if (entry.isFile() && entry.name.endsWith('.md')) out.push(p);
  }
  return out.sort();
}

function main() {
  const args = process.argv.slice(2);
  const verbose = args.includes('--verbose');
  const dirIdx = args.indexOf('--dir');
  const target = path.resolve(ROOT, dirIdx >= 0 ? args[dirIdx + 1] : 'markdown/docs/book');

  console.log('='.repeat(78));
  console.log('📐 CỔNG 1 — KIỂM ĐỊNH KATEX CHO docs/book');
  console.log('Thư mục:', target);
  console.log('='.repeat(78));

  if (!fs.existsSync(target)) {
    console.error(`❌ Không thấy thư mục: ${target}`);
    process.exit(1);
  }

  const files = walk(target);
  let nDisplay = 0, nInline = 0, nErrors = 0, nForbidden = 0;
  const failures = [];

  for (const file of files) {
    const rel = path.relative(ROOT, file);
    const raw = fs.readFileSync(file, 'utf-8');
    const cleaned = stripMarkdownExclusions(raw);
    const { display, inline, syntaxErrors } = extractMath(cleaned);

    for (const se of syntaxErrors) {
      nErrors++;
      failures.push({ file: rel, line: '—', kind: se.type, formula: '—', error: se.error });
    }

    const all = [
      ...display.map(f => ({ ...f, displayMode: true })),
      ...inline.map(f => ({ ...f, displayMode: false })),
    ];

    for (const f of all) {
      for (const fm of FORBIDDEN_MACROS) {
        if (fm.re.test(f.formula)) {
          nForbidden++;
          failures.push({
            file: rel, line: f.line, kind: 'MACRO_CẤM',
            formula: f.formula.slice(0, 90),
            error: `Dùng ${fm.name} — bộ sách cấm macro này (xem README §5).`,
          });
        }
      }
      const res = validateFormula(f.formula, f.displayMode);
      if (f.displayMode) nDisplay++; else nInline++;
      if (!res.valid) {
        nErrors++;
        failures.push({
          file: rel, line: f.line,
          kind: f.displayMode ? 'DISPLAY' : 'INLINE',
          formula: f.formula.slice(0, 140),
          error: res.error,
        });
      }
    }

    if (verbose) {
      console.log(`  · ${rel}: ${display.length} display, ${inline.length} inline`);
    }
  }

  console.log('');
  console.log(`📄 Tệp đã quét           : ${files.length}`);
  console.log(`🧮 Công thức display     : ${nDisplay}`);
  console.log(`🧮 Công thức inline      : ${nInline}`);
  console.log(`🚫 Macro bị cấm          : ${nForbidden}`);
  console.log(`❌ Lỗi cú pháp KaTeX     : ${nErrors}`);
  console.log('');

  if (failures.length === 0) {
    console.log('✅ CỔNG 1 ĐẠT — 0 lỗi KaTeX, 0 macro bị cấm.');
    process.exit(0);
  }

  console.log(`⚠️  ${failures.length} vấn đề cần sửa:`);
  for (const f of failures.slice(0, 200)) {
    console.log(`\n  [${f.kind}] ${f.file}:${f.line}`);
    console.log(`    công thức: ${f.formula}`);
    console.log(`    lỗi      : ${f.error.split('\n')[0]}`);
  }
  if (failures.length > 200) console.log(`\n  ... và ${failures.length - 200} vấn đề nữa.`);
  console.log('\n❌ CỔNG 1 KHÔNG ĐẠT.');
  process.exit(1);
}

main();
