#!/usr/bin/env node
/**
 * Sinh BÁO CÁO TRẠNG THÁI bộ sách docs/book:
 *   - với mỗi chương: đếm §0..§7 hiện diện, số bổ đề, số bài tập, số dòng
 *   - kiểm tra 3 cơ chế liên tục
 *   - in ra bảng Markdown sẵn sàng dán vào README (--matrix)
 *
 * Cách chạy:
 *   node tests/book_status.js
 *   node tests/book_status.js --matrix
 *   node tests/book_status.js --csv
 */

const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const BOOK = path.join(ROOT, 'markdown/docs/book');

const SECTIONS = [
  { id: '§0', re: /^##\s*§?0[.\s]/im },
  { id: '§1', re: /^##\s*§?1[.\s]/im },
  { id: '§2', re: /^##\s*§?2[.\s]/im },
  { id: '§3', re: /^##\s*§?3[.\s]/im },
  { id: '§4', re: /^##\s*§?4[.\s]/im },
  { id: '§5', re: /^##\s*§?5[.\s]/im },
  { id: '§6', re: /^##\s*§?6[.\s]/im },
  { id: '§7', re: /^##\s*§?7[.\s]/im },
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

function analyse(file) {
  const content = fs.readFileSync(file, 'utf-8');
  const lines = content.split('\n').length;
  const sections = {};
  for (const s of SECTIONS) sections[s.id] = s.re.test(content);

  const lemmas = (content.match(/^###\s*Bổ đề\s+\d+\.L\d+/gm) || []).length;
  const exercises = (content.match(/<details>/g) || []).length;
  const core = (content.match(/\[CỐT LÕI\]/g) || []).length;
  const ext = (content.match(/\[MỞ RỘNG\]/g) || []).length;
  const display = (content.match(/\$\$/g) || []).length / 2;
  const inline = (content.match(/(?<![\$\\])\$[^\$\n]+\$(?!\$)/g) || []).length;

  const continuity = {
    ledger: /\(A\)\s*Mô hình/.test(content) && /\(D\)\s*Cập nhật/.test(content),
    pipeline: /Dây chuyền dữ liệu|xuyên suốt|là nấc/i.test(content),
    handover: /Câu hỏi treo nhận từ|nhận bàn giao|Nhận bàn giao/i.test(content),
    dangling: /###\s*7\.2/.test(content) && /Câu hỏi treo/i.test(content),
  };

  return { lines, sections, lemmas, exercises, core, ext, display, inline, continuity };
}

function main() {
  const matrix = process.argv.includes('--matrix');
  const csv = process.argv.includes('--csv');
  const files = walk(BOOK).filter(f => /\/ch\d+_/.test(f));

  const rows = [];
  for (const f of files) {
    const m = path.basename(f).match(/^ch(\d+)_(.+)\.md$/);
    if (!m) continue;
    const a = analyse(f);
    const missing = SECTIONS.filter(s => !a.sections[s.id]).map(s => s.id);
    const contOk = Object.values(a.continuity).every(Boolean);
    rows.push({
      num: parseInt(m[1], 10),
      name: m[2],
      rel: path.relative(BOOK, f),
      ...a,
      missing,
      contOk,
      state: missing.length === 0 && a.lines >= 300 ? 'XONG' : 'LỖI',
    });
  }

  rows.sort((x, y) => x.num - y.num);

  if (matrix) {
    console.log('| Chương | §0 | §1 | §2 | §3 | §4 | §5 | §6 | §7 | Liên tục | Bổ đề | Bài tập | Dòng | Trạng thái |');
    console.log('|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|--:|--:|--:|---|');
    for (const r of rows) {
      const tick = (id) => (r.sections[id] ? '☑' : '☐');
      console.log(
        `| ch${String(r.num).padStart(2, '0')} ${r.name.replace(/_/g, ' ')} | ${tick('§0')} | ${tick('§1')} | ${tick('§2')} | ${tick('§3')} | ${tick('§4')} | ${tick('§5')} | ${tick('§6')} | ${tick('§7')} | ${r.contOk ? '☑' : '☐'} | ${r.lemmas} | ${r.exercises} | ${r.lines} | ${r.state} |`
      );
    }
    return;
  }

  if (csv) {
    console.log('num,name,lines,lemmas,exercises,core,ext,display,inline,missing_sections,continuity_ok,state');
    for (const r of rows) {
      console.log([r.num, r.name, r.lines, r.lemmas, r.exercises, r.core, r.ext, r.display, r.inline,
        `"${r.missing.join(' ')}"`, r.contOk, r.state].join(','));
    }
    return;
  }

  console.log('='.repeat(96));
  console.log('📚 TRẠNG THÁI BỘ SÁCH docs/book');
  console.log('='.repeat(96));
  console.log('');
  console.log('Ch  Tệp                                                              Dòng  Bổ đề  Bài  §  Liên tục');
  console.log('-'.repeat(96));
  let totalLines = 0, totalLemmas = 0, totalEx = 0;
  for (const r of rows) {
    totalLines += r.lines; totalLemmas += r.lemmas; totalEx += r.exercises;
    const secOk = `${8 - r.missing.length}/8`;
    const cont = r.contOk ? 'ĐỦ' : 'THIẾU';
    console.log(
      `ch${String(r.num).padStart(2, '0')}  ${r.rel.padEnd(64).slice(0, 64)} ${String(r.lines).padStart(5)} ${String(r.lemmas).padStart(6)} ${String(r.exercises).padStart(4)} ${secOk.padStart(4)}  ${cont}`
    );
  }
  console.log('-'.repeat(96));
  console.log(`TỔNG: ${rows.length} chương · ${totalLines} dòng · ${totalLemmas} bổ đề cục bộ · ${totalEx} bài tập có đáp án`);

  const bad = rows.filter(r => r.state !== 'XONG' || !r.contOk);
  if (bad.length) {
    console.log('');
    console.log('⚠️  Cần xem lại:');
    for (const r of bad) {
      console.log(`  ch${r.num} (${r.rel}): thiếu ${r.missing.join(',') || '—'}${r.contOk ? '' : ' · THIẾU cơ chế liên tục'}`);
    }
  } else {
    console.log('');
    console.log('✅ Mọi chương đã có đủ 8 phần và đủ 3 cơ chế liên tục.');
  }
}

main();
