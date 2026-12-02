#!/usr/bin/env node
/**
 * Đồng bộ khối <nav class="main-nav"> trên TOÀN BỘ trang mô phỏng.
 *
 * Vì sao cần: bộ mô phỏng đã tăng từ 7 lên 12 lab. Nếu mỗi trang tự khai báo nav
 * thì sẽ lệch nhau (thiếu lab, sai thứ tự, sai trạng thái active). Script này
 * ghi đè nav bằng MỘT bản chuẩn duy nhất, và tự đánh dấu "active" theo tên tệp.
 *
 * Cách chạy:
 *   node tests/sync_sim_nav.js            # ghi đè nav
 *   node tests/sync_sim_nav.js --check    # chỉ kiểm tra, exit 1 nếu lệch
 */

const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const SIM_DIR = path.join(ROOT, 'html/simulations');

// Phân nhóm danh mục theo thanh dọc (không dùng emoji rối mắt)
const NAV_GROUPS = [
  {
    label: 'Tổng quan & Lý thuyết',
    items: [
      ['Tổng quan hệ thống', 'index.html'],
      ['Thư viện Lý thuyết HTML', '../docs/index.html'],
      ['Trình đọc Giáo trình', 'book_reader.html'],
    ],
  },
  {
    label: 'Nền tảng & Toán học',
    items: [
      ['01 · Foundations', 'foundations_simulations.html'],
      ['02 · Optimization', 'optimization_simulations.html'],
      ['03 · Math & Probability', 'math_simulations.html'],
    ],
  },
  {
    label: 'Kiến trúc Học sâu',
    items: [
      ['04 · Vision (CNN & ViT)', 'vision_simulations.html'],
      ['05 · Object Detection', 'detection_simulations.html'],
      ['06 · Sequence (RNN/LSTM)', 'sequence_simulations.html'],
      ['07 · NLP & Transformer', 'nlp_simulations.html'],
      ['08 · RL & Reasoning', 'rl_simulations.html'],
    ],
  },
  {
    label: 'Huấn luyện & Hệ thống',
    items: [
      ['09 · AI Training', 'ai_training_simulations.html'],
      ['10 · LLM Engineering', 'llm_engineering_simulations.html'],
      ['11 · Metrics & MLOps', 'metrics_simulations.html'],
      ['12 · Hardware & ROCm', 'hardware_simulations.html'],
      ['13 · Lịch sử & 45 Papers', 'evolution_tree.html'],
    ],
  },
];

const NAV_ITEMS = NAV_GROUPS.flatMap(g => g.items);

function buildNav(currentFile) {
  const groupsHtml = NAV_GROUPS.map(group => {
    const links = group.items.map(([label, href]) => {
      const active = href === currentFile ? ' active' : '';
      return `        <a href="${href}" class="nav-link${active}">${label}</a>`;
    });
    return `      <div class="nav-group">\n        <div class="nav-group-label">${group.label}</div>\n${links.join('\n')}\n      </div>`;
  });
  return `    <nav class="main-nav">\n${groupsHtml.join('\n')}\n    </nav>`;
}

function main() {
  const checkOnly = process.argv.includes('--check');
  const files = fs.readdirSync(SIM_DIR).filter(f => f.endsWith('.html')).sort();

  let changed = 0;
  let missing = [];
  let stale = [];

  for (const f of files) {
    const p = path.join(SIM_DIR, f);
    let html = fs.readFileSync(p, 'utf-8');
    const navRe = /<nav class="main-nav">[\s\S]*?<\/nav>/;
    if (!navRe.test(html)) {
      missing.push(f);
      continue;
    }
    const desired = buildNav(f);
    const current = html.match(navRe)[0];
    if (current.trim() === desired.trim()) continue;

    stale.push(f);
    if (!checkOnly) {
      html = html.replace(navRe, desired);
      fs.writeFileSync(p, html, 'utf-8');
      changed++;
    }
  }

  console.log('='.repeat(78));
  console.log('🧭 ĐỒNG BỘ NAV MÔ PHỎNG');
  console.log('   Bản chuẩn:', NAV_ITEMS.length, 'lab');
  console.log('   Tệp HTML :', files.length);
  console.log('='.repeat(78));

  if (missing.length) {
    console.log('⚠️  Không tìm thấy khối <nav class="main-nav"> trong:');
    missing.forEach(f => console.log('   ·', f));
  }

  if (checkOnly) {
    if (stale.length) {
      console.log(`❌ ${stale.length} tệp lệch nav: ${stale.join(', ')}`);
      console.log('   → chạy: node tests/sync_sim_nav.js');
      process.exit(1);
    }
    // Kiểm tra tệp được nhắc trong nav có tồn tại
    const absent = NAV_ITEMS.filter(([, href]) => !fs.existsSync(path.join(SIM_DIR, href)));
    if (absent.length) {
      console.log('❌ Nav trỏ tới tệp chưa tồn tại:');
      absent.forEach(([l, h]) => console.log('   ·', h, '(' + l + ')'));
      process.exit(1);
    }
    console.log('✅ Nav đồng bộ trên mọi trang, mọi lab đều tồn tại.');
    return;
  }

  console.log(`✅ Đã cập nhật nav cho ${changed} tệp.`);
  const absent = NAV_ITEMS.filter(([, href]) => !fs.existsSync(path.join(SIM_DIR, href)));
  if (absent.length) {
    console.log('ℹ️  Lab chưa có tệp (nav vẫn trỏ tới, sẽ hết khi tệp được tạo):');
    absent.forEach(([l, h]) => console.log('   ·', h));
  }
}

main();
