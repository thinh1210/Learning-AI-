/**
 * Common Utilities, HiDPI Canvas & Math Engines for AI Simulation Suite
 */

const MathEngine = {
  // Softmax with temperature
  softmax: function(arr, temperature = 1.0) {
    const t = Math.max(0.001, temperature);
    const maxVal = Math.max(...arr);
    const exps = arr.map(x => Math.exp((x - maxVal) / t));
    const sumExps = exps.reduce((a, b) => a + b, 0);
    return exps.map(x => x / sumExps);
  },

  // 2D Softmax row-wise
  softmax2D: function(matrix, temperature = 1.0) {
    return matrix.map(row => this.softmax(row, temperature));
  },

  // Dot product of two vectors
  dotProduct: function(a, b) {
    let sum = 0;
    for (let i = 0; i < a.length; i++) {
      sum += a[i] * b[i];
    }
    return sum;
  },

  // Matrix multiplication: A (m x k) * B (k x n) = C (m x n)
  matMul: function(A, B) {
    const m = A.length;
    const k = A[0].length;
    const n = B[0].length;
    const C = Array.from({ length: m }, () => Array(n).fill(0));

    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        let sum = 0;
        for (let l = 0; l < k; l++) {
          sum += A[i][l] * B[l][j];
        }
        C[i][j] = sum;
      }
    }
    return C;
  },

  // Transpose matrix
  transpose: function(A) {
    const m = A.length;
    const n = A[0].length;
    const T = Array.from({ length: n }, () => Array(m).fill(0));
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        T[j][i] = A[i][j];
      }
    }
    return T;
  },

  // Generate standard normal Gaussian variable (Box-Muller transform)
  randn: function(mean = 0, std = 1) {
    let u = 1 - Math.random();
    let v = Math.random();
    let z = Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
    return z * std + mean;
  },

  // Random matrix (m x n)
  randomMatrix: function(m, n, std = 1.0) {
    return Array.from({ length: m }, () => 
      Array.from({ length: n }, () => this.randn(0, std))
    );
  }
};

/**
 * HiDPI / Retina Canvas Optimization Helper
 * Ensures razor-sharp vector lines on high-resolution displays.
 */
function setupHiDPICanvas(canvas) {
  if (!canvas || !canvas.getContext) return null;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  const dpr = (typeof window !== 'undefined' && window.devicePixelRatio) || 1;
  const rect = (canvas.getBoundingClientRect && canvas.getBoundingClientRect()) || { width: canvas.width, height: canvas.height };
  const width = rect.width || canvas.width;
  const height = rect.height || canvas.height;

  if (dpr > 1 && !canvas._isHiDPISetup) {
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = width + 'px';
    canvas.style.height = height + 'px';
    if (ctx.scale) ctx.scale(dpr, dpr);
    canvas._isHiDPISetup = true;
  }
  return ctx;
}

// Tab Switcher Controller — hỗ trợ DEEP-LINK qua hash (#tab-xxx)
function activateTab(targetId) {
  if (!targetId || typeof document === 'undefined') return false;
  const id = String(targetId).replace(/^#/, '');
  const content = document.getElementById(id);
  if (!content || !content.classList || !content.classList.contains('tab-content')) return false;

  const parent = content.closest('.tabs-wrapper') || document;
  parent.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  parent.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));

  content.classList.add('active');
  const btn = parent.querySelector('.tab-btn[data-target="' + id + '"]');
  if (btn) btn.classList.add('active');
  if (typeof TheoryEmbed !== 'undefined' && TheoryEmbed.ensureMountedInTab) {
    TheoryEmbed.ensureMountedInTab(content);
  }
  return true;
}

function initTabs() {
  if (typeof document === 'undefined') return;
  const tabButtons = document.querySelectorAll('.tab-btn');
  tabButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      const targetId = btn.getAttribute('data-target');
      if (!targetId) return;
      activateTab(targetId);
      // Đồng bộ hash để URL chia sẻ được: ...html#tab-attention
      if (typeof window !== 'undefined' && window.history && window.history.replaceState) {
        try { window.history.replaceState(null, '', '#' + targetId.replace(/^#/, '')); } catch (e) { /* file:// */ }
      }
    });
  });

  // Mở đúng tab nếu trang được mở bằng deep-link (chapters link tới #tab-xxx)
  const initialHash = (typeof window !== 'undefined' && window.location && window.location.hash) ? window.location.hash : '';
  if (initialHash) activateTab(initialHash);

  if (typeof window !== 'undefined' && window.addEventListener) {
    window.addEventListener('hashchange', () => {
      if (window.location && window.location.hash) activateTab(window.location.hash);
    });
  }
}

// Cho phép gọi từ bất kỳ trang nào: aiSim.openTab('nlp_simulations.html#tab-attention')
const aiSim = {
  openTab: function (href) { 
    if (href && typeof window !== 'undefined') window.location.href = href; 
  }
};

// Lecture & Code UI Utilities (JSDOM-safe)
const UIUtils = {
  copyText: function (text, btnEl) {
    let hasClipboard = false;
    if (typeof navigator !== 'undefined' && navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      hasClipboard = true;
      try {
        Promise.resolve(navigator.clipboard.writeText(String(text || ''))).catch(() => {});
      } catch (e) { /* ignore clipboard failure in sandbox */ }
    }
    if (btnEl) {
      const orig = btnEl.getAttribute('data-orig-label') || btnEl.textContent;
      btnEl.setAttribute('data-orig-label', orig);
      btnEl.textContent = '✓ Đã chép';
      if (hasClipboard && typeof setTimeout !== 'undefined') {
        setTimeout(() => { btnEl.textContent = orig; }, 1400);
      }
    }
  },

  copyCodeFromButton: function (btnEl) {
    if (!btnEl || typeof document === 'undefined') return;
    const panel = btnEl.closest('.code-panel');
    if (!panel) return;
    const pre = panel.querySelector('pre');
    if (!pre) return;
    this.copyText(pre.textContent || '', btnEl);
  },

  initCodeTabs: function (rootEl) {
    if (typeof document === 'undefined') return;
    const scope = rootEl || document;
    const groups = scope.querySelectorAll('.code-tabs-group');
    groups.forEach(group => {
      if (group.getAttribute('data-tabs-bound') === '1') return;
      group.setAttribute('data-tabs-bound', '1');
      const btns = group.querySelectorAll('.code-tab-btn');
      btns.forEach(btn => {
        btn.addEventListener('click', () => {
          const targetId = btn.getAttribute('data-code-target');
          if (!targetId) return;
          group.querySelectorAll('.code-tab-btn').forEach(b => b.classList.remove('active'));
          group.querySelectorAll('.code-tab-pane').forEach(p => p.classList.remove('active'));
          btn.classList.add('active');
          const pane = group.querySelector('#' + targetId) || document.getElementById(targetId);
          if (pane) pane.classList.add('active');
        });
      });
    });
  }
};

// Modal Manager
const ModalManager = {
  open: function(title, contentHtml) {
    if (typeof document === 'undefined') return;
    let modal = document.getElementById('global-modal');
    if (!modal) {
      modal = document.createElement('div');
      modal.id = 'global-modal';
      modal.className = 'modal-backdrop';
      modal.innerHTML = `
        <div class="modal-box">
          <div class="modal-header">
            <h3 id="modal-title"></h3>
            <button class="modal-close" onclick="ModalManager.close()">&times;</button>
          </div>
          <div class="modal-body" id="modal-body"></div>
        </div>
      `;
      document.body.appendChild(modal);

      // Add modal styles dynamically if needed
      const style = document.createElement('style');
      style.textContent = `
        .modal-backdrop {
          position: fixed; top: 0; left: 0; width: 100vw; height: 100vh;
          background: rgba(20, 18, 16, 0.55);
          display: flex; align-items: center; justify-content: center;
          z-index: 9999; opacity: 0; pointer-events: none; transition: opacity 0.2s ease;
        }
        .modal-backdrop.show { opacity: 1; pointer-events: auto; }
        .modal-box {
          background: #ffffff; border: 1px solid #dcd6ca; border-top: 3px solid #1e3a5f;
          border-radius: 6px; width: 94%; max-width: min(960px, 94vw); max-height: 88vh;
          overflow-y: auto; padding: 1.5rem; box-shadow: 0 10px 30px rgba(20, 18, 16, 0.2);
          color: #262320; font-family: var(--font-sans);
        }
        .modal-header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #dcd6ca; padding-bottom: 0.75rem; margin-bottom: 1rem; }
        .modal-header h3 { color: #141210; font-family: var(--font-sans); font-size: 1.25rem; font-weight: 700; }
        .modal-close { background: transparent; border: none; font-size: 1.4rem; color: #57534e; cursor: pointer; }
        .modal-close:hover { color: #141210; }
      `;
      document.head.appendChild(style);
    }

    const titleEl = document.getElementById('modal-title');
    const bodyEl = document.getElementById('modal-body');
    if (titleEl) titleEl.textContent = title;
    if (bodyEl) bodyEl.innerHTML = contentHtml;
    modal.classList.add('show');
  },

  close: function() {
    if (typeof document === 'undefined') return;
    const modal = document.getElementById('global-modal');
    if (modal) modal.classList.remove('show');
  }
};

function initSidebarToggle() {
  if (typeof document === 'undefined') return;
  if (document.documentElement && document.documentElement.classList && document.documentElement.classList.contains('is-embedded-theory')) return;
  const header = document.querySelector('header.app-header');
  if (!header || document.getElementById('sidebar-mobile-toggle')) return;

  const isDesktop = () => ((typeof window !== 'undefined' && window.innerWidth) ? window.innerWidth : 1280) > 960;

  let backdrop = document.getElementById('sidebar-backdrop');
  if (!backdrop) {
    backdrop = document.createElement('div');
    backdrop.id = 'sidebar-backdrop';
    backdrop.className = 'sidebar-backdrop';
    document.body.appendChild(backdrop);
  }

  const collapseBtn = document.createElement('button');
  collapseBtn.id = 'sidebar-collapse-inside';
  collapseBtn.type = 'button';
  collapseBtn.className = 'sidebar-collapse-inner-btn';
  collapseBtn.textContent = '⇤ Toàn màn hình (Ẩn menu)';
  collapseBtn.addEventListener('click', () => {
    if (isDesktop()) {
      document.body.classList.add('sidebar-collapsed');
    } else {
      header.classList.remove('open');
      backdrop.classList.remove('show');
    }
  });
  const brand = header.querySelector('.brand-container');
  if (brand && brand.nextSibling) {
    header.insertBefore(collapseBtn, brand.nextSibling);
  } else {
    header.insertBefore(collapseBtn, header.firstChild);
  }

  const btn = document.createElement('button');
  btn.id = 'sidebar-mobile-toggle';
  btn.type = 'button';
  btn.className = 'sidebar-toggle-btn';
  btn.textContent = '☰ Danh mục';
  btn.addEventListener('click', () => {
    if (isDesktop()) {
      document.body.classList.toggle('sidebar-collapsed');
    } else {
      const openNow = header.classList.toggle('open');
      backdrop.classList.toggle('show', openNow);
    }
  });
  backdrop.addEventListener('click', () => {
    header.classList.remove('open');
    backdrop.classList.remove('show');
  });
  document.body.insertBefore(btn, document.body.firstChild);

  if (document.body && document.body.getAttribute('data-esc-bound') !== '1') {
    document.body.setAttribute('data-esc-bound', '1');
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        document.querySelectorAll('.is-fullscreen-panel').forEach(el => {
          el.classList.remove('is-fullscreen-panel');
          const fsBtn = el.querySelector('.embedded-fullscreen-btn, #docs-fullscreen-btn, #reader-fullscreen-btn');
          if (fsBtn) fsBtn.textContent = '⛶ Toàn màn hình';
        });
        header.classList.remove('open');
        backdrop.classList.remove('show');
      }
    });
  }
}

/**
 * Editorial static canvas handler (particle animations disabled)
 */
function initHeroParticles() {
  return;
}

/**
 * Inline Companion HTML Theory Embedder
 * Embeds pre-rendered companion .html theory directly inside the current tab/page
 * instead of navigating away to raw Markdown files.
 */
const TheoryEmbed = {
  normalizeKey: function (href) {
    if (!href) return '';
    const clean = String(href).split('#')[0].trim();
    if (!clean || /^https?:|^mailto:|^javascript:/i.test(clean)) return '';
    let normalized = clean.replace(/\.md$/i, '.html');
    if (normalized.startsWith('../')) {
      normalized = normalized.replace(/^(\.\.\/)+/, '');
    } else if (normalized === 'SIMULATION_MAP.html' || normalized === 'AUTHORING_GUIDE.html') {
      normalized = 'simulations/' + normalized;
    } else if (!normalized.includes('/')) {
      return '';
    }
    return normalized;
  },

  adaptHtml: function (entry, isDocsIndex) {
    const simRel = isDocsIndex ? '../simulations/' : '';
    const rootRel = '../';
    return String(entry && entry.bodyHtml ? entry.bodyHtml : '')
      .replace(/@@SIM_REL@@\//g, simRel)
      .replace(/@@ROOT_REL@@/g, rootRel);
  },

  collectTabDocs: function (tabEl) {
    const bundle = (typeof window !== 'undefined' && window.THEORY_HTML_BUNDLE) ? window.THEORY_HTML_BUNDLE : null;
    if (!bundle || !tabEl) return [];
    const seen = new Set();
    const docs = [];
    tabEl.querySelectorAll('a[href]').forEach(a => {
      if (a.classList && (a.classList.contains('embedded-standalone-link') || a.classList.contains('btn-sim-jump'))) return;
      const key = this.normalizeKey(a.getAttribute('href'));
      if (key && bundle[key] && !seen.has(key)) {
        seen.add(key);
        docs.push(bundle[key]);
      }
    });
    return docs;
  },

  renderEntryIntoPanel: function (sectionEl, entry) {
    if (!sectionEl || !entry) return;
    const titleEl = sectionEl.querySelector('.embedded-theory-doc-title');
    const standEl = sectionEl.querySelector('.embedded-standalone-link');
    const bodyEl = sectionEl.querySelector('.embedded-theory-body');

    if (titleEl) titleEl.textContent = entry.title || entry.relHtml;
    if (standEl) standEl.href = '../' + entry.relHtml;
    sectionEl.querySelectorAll('.embedded-doc-pill').forEach(pill => {
      pill.classList.toggle('active', pill.getAttribute('data-doc-key') === entry.relHtml);
    });

    if (bodyEl) {
      let frame = bodyEl.querySelector('iframe.embedded-theory-frame');
      if (!frame) {
        bodyEl.innerHTML = '';
        frame = document.createElement('iframe');
        frame.className = 'embedded-theory-frame';
        frame.loading = 'lazy';
        bodyEl.appendChild(frame);
      }
      frame.title = entry.title || 'Tài liệu lý thuyết HTML nhúng trực tiếp';
      frame.src = '../' + entry.relHtml + '?embed=1';
    }
    sectionEl.setAttribute('data-active-key', entry.relHtml);
  },

  createPanelElement: function (docs, initialEntry, defaultOpen) {
    const section = document.createElement('section');
    section.className = 'embedded-theory-section';

    const pillsHtml = docs.length > 1
      ? `<div class="embedded-theory-doc-pills">${docs.map(d =>
          `<button type="button" class="embedded-doc-pill${d.relHtml === initialEntry.relHtml ? ' active' : ''}" data-doc-key="${d.relHtml}">${(d.title || d.relHtml).replace(/</g, '&lt;')}</button>`
        ).join('')}</div>`
      : '';

    section.innerHTML = `
      <div class="embedded-theory-header">
        <div class="embedded-theory-title-group">
          <span class="embedded-theory-eyebrow">📖 Lý Thuyết HTML Nhúng Trực Tiếp (Đồng bộ Bài giảng)</span>
          <div class="embedded-theory-doc-title"></div>
        </div>
        <div class="embedded-theory-actions">
          <button type="button" class="copy-code-btn embedded-toggle-btn">${defaultOpen ? '▾ Thu gọn Lý thuyết' : '▸ Xem Lý thuyết tại đây'}</button>
          <button type="button" class="copy-code-btn embedded-expand-btn">↕ Mở rộng toàn khung</button>
          <button type="button" class="copy-code-btn embedded-fullscreen-btn">⛶ Toàn màn hình</button>
          <a href="../${initialEntry.relHtml}" class="btn btn-outline embedded-standalone-link" style="font-size:0.76rem;padding:0.24rem 0.6rem;">Mở trang HTML riêng ↗</a>
        </div>
      </div>
      ${pillsHtml}
      <div class="embedded-theory-body${defaultOpen ? '' : ' collapsed'}"></div>
    `;

    const toggleBtn = section.querySelector('.embedded-toggle-btn');
    const expandBtn = section.querySelector('.embedded-expand-btn');
    const fsBtn = section.querySelector('.embedded-fullscreen-btn');
    const bodyEl = section.querySelector('.embedded-theory-body');

    if (toggleBtn && bodyEl) {
      toggleBtn.addEventListener('click', () => {
        const isCollapsed = bodyEl.classList.toggle('collapsed');
        toggleBtn.textContent = isCollapsed ? '▸ Xem Lý thuyết tại đây' : '▾ Thu gọn Lý thuyết';
        if (isCollapsed && section.classList.contains('is-fullscreen-panel')) {
          section.classList.remove('is-fullscreen-panel');
          if (fsBtn) fsBtn.textContent = '⛶ Toàn màn hình';
        }
      });
    }
    if (expandBtn && bodyEl) {
      expandBtn.addEventListener('click', () => {
        bodyEl.classList.remove('collapsed');
        if (toggleBtn) toggleBtn.textContent = '▾ Thu gọn Lý thuyết';
        const isExpanded = bodyEl.classList.toggle('expanded');
        expandBtn.textContent = isExpanded ? '↕ Thu gọn chiều cao' : '↕ Mở rộng toàn khung';
      });
    }
    if (fsBtn && bodyEl) {
      fsBtn.addEventListener('click', () => {
        bodyEl.classList.remove('collapsed');
        if (toggleBtn) toggleBtn.textContent = '▾ Thu gọn Lý thuyết';
        const isFs = section.classList.toggle('is-fullscreen-panel');
        fsBtn.textContent = isFs ? '✕ Thoát toàn màn hình' : '⛶ Toàn màn hình';
      });
    }

    section.querySelectorAll('.embedded-doc-pill').forEach(pill => {
      pill.addEventListener('click', () => {
        const bundle = window.THEORY_HTML_BUNDLE || {};
        const key = pill.getAttribute('data-doc-key');
        if (key && bundle[key]) {
          this.renderEntryIntoPanel(section, bundle[key]);
          if (bodyEl && bodyEl.classList.contains('collapsed')) {
            bodyEl.classList.remove('collapsed');
            if (toggleBtn) toggleBtn.textContent = '▾ Thu gọn Lý thuyết';
          }
        }
      });
    });

    this.renderEntryIntoPanel(section, initialEntry);
    return section;
  },

  ensureMountedInTab: function (tabEl) {
    if (!tabEl || typeof window === 'undefined' || !window.THEORY_HTML_BUNDLE) return null;
    let existing = tabEl.querySelector(':scope > .embedded-theory-section');
    if (existing) return existing;
    const docs = this.collectTabDocs(tabEl);
    if (!docs.length) return null;
    const panel = this.createPanelElement(docs, docs[0], true);
    tabEl.appendChild(panel);
    return panel;
  },

  openInlineForKey: function (bundleKey, contextEl) {
    const bundle = (typeof window !== 'undefined' && window.THEORY_HTML_BUNDLE) ? window.THEORY_HTML_BUNDLE : null;
    if (!bundle || !bundle[bundleKey]) return false;
    const entry = bundle[bundleKey];
    const tabEl = contextEl && contextEl.closest ? contextEl.closest('.tab-content') : null;

    if (tabEl) {
      let panel = this.ensureMountedInTab(tabEl);
      if (!panel) {
        panel = this.createPanelElement([entry], entry, true);
        tabEl.appendChild(panel);
      } else {
        const docs = this.collectTabDocs(tabEl);
        if (!docs.some(d => d.relHtml === entry.relHtml)) docs.push(entry);
        this.renderEntryIntoPanel(panel, entry, docs);
      }
      const bodyEl = panel.querySelector('.embedded-theory-body');
      const toggleBtn = panel.querySelector('.embedded-toggle-btn');
      if (bodyEl) bodyEl.classList.remove('collapsed');
      if (toggleBtn) toggleBtn.textContent = '▾ Thu gọn Lý thuyết';
      if (panel.scrollIntoView) {
        try { panel.scrollIntoView({ behavior: 'smooth', block: 'nearest' }); } catch (e) {}
      }
      return true;
    }

    const mainEl = document.querySelector('main.container');
    if (!mainEl) return false;
    let pagePanel = document.getElementById('page-embedded-theory-section');
    if (pagePanel) pagePanel.remove();
    pagePanel = this.createPanelElement([entry], entry, true);
    pagePanel.id = 'page-embedded-theory-section';
    const heroEl = mainEl.querySelector('.hero-section') || mainEl.firstElementChild;
    if (heroEl && heroEl.nextSibling) {
      mainEl.insertBefore(pagePanel, heroEl.nextSibling);
    } else {
      mainEl.appendChild(pagePanel);
    }
    if (pagePanel.scrollIntoView) {
      try { pagePanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' }); } catch (e) {}
    }
    return true;
  },

  init: function () {
    if (typeof document === 'undefined' || typeof window === 'undefined' || !window.THEORY_HTML_BUNDLE) return;
    if (document.getElementById('docs-embedded-frame') || document.getElementById('docs-embedded-viewer') || document.getElementById('markdown-viewer')) return;
    if (document.documentElement && document.documentElement.classList && document.documentElement.classList.contains('is-embedded-theory')) return;

    document.querySelectorAll('.tab-content').forEach(tabEl => {
      this.ensureMountedInTab(tabEl);
    });

    if (document.body && document.body.getAttribute('data-theory-embed-bound') === '1') return;
    if (document.body) document.body.setAttribute('data-theory-embed-bound', '1');

    document.addEventListener('click', (e) => {
      const anchor = e.target && e.target.closest ? e.target.closest('a[href]') : null;
      if (!anchor) return;
      if (e.ctrlKey || e.metaKey || e.shiftKey) return;
      if (anchor.classList.contains('embedded-standalone-link') || anchor.classList.contains('nav-link') || anchor.classList.contains('brand-container')) return;
      const key = this.normalizeKey(anchor.getAttribute('href'));
      if (!key || !window.THEORY_HTML_BUNDLE[key]) return;
      if (e.preventDefault) e.preventDefault();
      this.openInlineForKey(key, anchor);
    });
  }
};

if (typeof document !== 'undefined') {
  document.addEventListener('DOMContentLoaded', () => {
    initTabs();
    initSidebarToggle();
    UIUtils.initCodeTabs(document);
    TheoryEmbed.init();
  });
}
