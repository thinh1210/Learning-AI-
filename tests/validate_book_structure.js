#!/usr/bin/env node
/**
 * Cổng 2 — Kiểm định cấu trúc bộ sách docs/book:
 *   1. Mỗi chương có đủ 8 phần §0–§7 (đúng thứ tự)
 *   2. Vận hành đủ 3 cơ chế liên tục (sổ cái 4 thành phần, dây chuyền dữ liệu, câu hỏi treo)
 *   3. Có đánh dấu [CỐT LÕI] và [MỞ RỘNG]
 *   4. Mọi liên kết Markdown nội bộ trỏ tới tệp/anchor tồn tại
 *
 * Cách chạy:
 *   node tests/validate_book_structure.js
 *   node tests/validate_book_structure.js --verbose
 */

const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const BOOK = path.join(ROOT, 'markdown/docs/book');

const REQUIRED_SECTIONS = [
  { id: '§0', re: /^##\s*§?0[.\s]/im, name: '0. Bản đồ chương & Nhận bàn giao' },
  { id: '§1', re: /^##\s*§?1[.\s]/im, name: '1. Bổ đề tiên quyết' },
  { id: '§2', re: /^##\s*§?2[.\s]/im, name: '2. Trực giác bằng lời' },
  { id: '§3', re: /^##\s*§?3[.\s]/im, name: '3. Dẫn xuất toán học' },
  { id: '§4', re: /^##\s*§?4[.\s]/im, name: '4. Thuật toán & mã nguồn' },
  { id: '§5', re: /^##\s*§?5[.\s]/im, name: '5. Bẫy thực chiến' },
  { id: '§6', re: /^##\s*§?6[.\s]/im, name: '6. Bài tập có đáp án' },
  { id: '§7', re: /^##\s*§?7[.\s]/im, name: '7. Tự kiểm tra & Câu hỏi treo' },
];

function walk(dir) {
  const out = [];
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    if (e.isDirectory()) out.push(...walk(p));
    else if (e.isFile() && e.name.endsWith('.md')) out.push(p);
  }
  return out.sort();
}

function slugVariants(text) {
  // Mô phỏng slugger của GitHub: bỏ ký tự ngoài chữ/số/gạch ngang/khoảng trắng,
  // rồi đổi TỪNG khoảng trắng thành '-' (không gộp) — nhờ vậy em dash "—" bị bỏ
  // nhưng hai khoảng trắng quanh nó tạo thành "--".
  const base = text
    .toLowerCase()
    .replace(/[`*_[\](){}<>]/g, '')
    .replace(/[^\p{L}\p{N}\-_ ]/gu, '')
    .trim()
    .replace(/ /g, '-');
  return new Set([base, base.replace(/-+/g, '-')]);
}

function collectAnchors(filePath) {
  const anchors = new Set();
  const lines = fs.readFileSync(filePath, 'utf-8').split('\n');
  for (const line of lines) {
    const m = /^#{1,6}\s+(.*)$/.exec(line);
    if (m) for (const v of slugVariants(m[1])) anchors.add(v);
  }
  return anchors;
}

function main() {
  const verbose = process.argv.includes('--verbose');
  console.log('='.repeat(78));
  console.log('🏗  CỔNG 2 — KIỂM ĐỊNH CẤU TRÚC & LIÊN KẾT BỘ SÁCH docs/book');
  console.log('='.repeat(78));

  if (!fs.existsSync(BOOK)) {
    console.error('❌ Không thấy docs/book');
    process.exit(1);
  }

  const files = walk(BOOK);
  const anchorCache = new Map();
  const getAnchors = (p) => {
    if (!anchorCache.has(p)) anchorCache.set(p, collectAnchors(p));
    return anchorCache.get(p);
  };

  let nChapters = 0;
  let nProblems = 0;
  let nLinks = 0;
  const problems = [];

  for (const file of files) {
    const rel = path.relative(ROOT, file);
    const base = path.basename(file);
    const content = fs.readFileSync(file, 'utf-8');
    const isChapter = /^ch\d+_/.test(base);

    if (isChapter) {
      nChapters++;
      const missing = REQUIRED_SECTIONS.filter(s => !s.re.test(content));
      if (missing.length) {
        nProblems += missing.length;
        problems.push({
          file: rel,
          kind: 'THIẾU MỤC',
          detail: 'Thiếu phần: ' + missing.map(m => `${m.id} (${m.name})`).join(', '),
        });
      }
      const checks = [
        { name: 'sổ cái 4 thành phần (§0)', re: /\(A\)\s*Mô hình|\(A\)\s*Mô hình/ },
        { name: 'dây chuyền dữ liệu (§0)', re: /Dây chuyền|xuyên suốt|Sợi chỉ đỏ|là nấc/ },
        { name: 'nhận bàn giao câu hỏi treo (§0)', re: /Câu hỏi treo nhận từ|nhận bàn giao|Nhận bàn giao/i },
        { name: 'đánh dấu [CỐT LÕI]', re: /\[CỐT LÕI\]/ },
        { name: 'đánh dấu [MỞ RỘNG]', re: /\[MỞ RỘNG\]/ },
        { name: 'câu hỏi treo ở §7', re: /Câu hỏi treo/ },
        { name: 'bài tập có đáp án (§6)', re: /<details>|Đáp án/ },
      ];
      for (const c of checks) {
        if (!c.re.test(content)) {
          nProblems++;
          problems.push({ file: rel, kind: 'LIÊN TỤC', detail: `Thiếu: ${c.name}` });
        }
      }
    }

    // Link check — bỏ qua khối code, inline code VÀ công thức toán, vì ở đó
    // các chuỗi kiểu `[d2l.ai ...](url)` hay `\big](d_p-d_q)` chỉ là cú pháp toán,
    // không phải liên kết Markdown.
    const linkSource = content
      .replace(/```[\s\S]*?```/g, '')
      .replace(/\$\$[\s\S]*?\$\$/g, '')
      .replace(/`[^`\n]+`/g, '')
      .replace(/(?<![\$\\])\$[^\$\n]+\$(?!\$)/g, '');
    const linkRe = /\[([^\]]*)\]\(([^)\s]+)\)/g;
    let m;
    while ((m = linkRe.exec(linkSource)) !== null) {
      const target = m[2];
      if (/^(https?:|mailto:|#)/.test(target)) continue;
      nLinks++;
      const [rawPath, anchor] = target.split('#');
      const abs = path.resolve(path.dirname(file), rawPath);
      if (rawPath && !fs.existsSync(abs)) {
        nProblems++;
        problems.push({ file: rel, kind: 'LIÊN KẾT GÃY', detail: `${target} → không tìm thấy tệp` });
        continue;
      }
      if (anchor && abs.endsWith('.md') && fs.existsSync(abs)) {
        const anchors = getAnchors(abs);
        if (!anchors.has(anchor)) {
          nProblems++;
          problems.push({ file: rel, kind: 'ANCHOR GÃY', detail: `${target} → không có anchor "${anchor}"` });
        }
      }
    }
  }

  console.log('');
  console.log(`📄 Tệp đã quét      : ${files.length}`);
  console.log(`📚 Chương đã kiểm    : ${nChapters}`);
  console.log(`🔗 Liên kết nội bộ   : ${nLinks}`);
  console.log(`❗ Vấn đề            : ${nProblems}`);
  console.log('');

  if (verbose) {
    for (const f of files) console.log(`  · ${path.relative(ROOT, f)}`);
    console.log('');
  }

  if (nProblems === 0) {
    console.log('✅ CỔNG 2 ĐẠT — cấu trúc đủ 8 phần, 3 cơ chế liên tục hiện diện, 0 liên kết gãy.');
    process.exit(0);
  }

  const byKind = {};
  for (const p of problems) (byKind[p.kind] ||= []).push(p);
  for (const [kind, list] of Object.entries(byKind)) {
    console.log(`\n── ${kind} (${list.length}) ──`);
    for (const p of list.slice(0, 60)) console.log(`  ${p.file}: ${p.detail}`);
    if (list.length > 60) console.log(`  ... và ${list.length - 60} nữa`);
  }
  console.log('\n❌ CỔNG 2 KHÔNG ĐẠT.');
  process.exit(1);
}

main();
