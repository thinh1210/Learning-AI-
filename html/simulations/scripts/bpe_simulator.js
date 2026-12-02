/**
 * Interactive Byte-Pair Encoding (BPE) Simulator
 */

// Escape ký tự do người dùng nhập trước khi chèn bằng innerHTML.
// Không có hàm này, ngữ liệu chứa '<' hoặc '>' (ví dụ token '</w>') sẽ bị
// trình duyệt hiểu là thẻ HTML: hoặc làm vỡ bảng, hoặc chèn mã lạ.
function bpeEscapeHtml(value) {
  return String(value === undefined || value === null ? '' : value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

class BPESimulator {
  constructor() {
    this.initialCorpus = "low lower newest widest low lower newest widest";
    this.words = [];
    this.vocab = new Map(); // token -> id
    this.mergeRules = []; // array of { pair: [a, b], merged: "ab", freq: count }
    this.history = [];
    this.stepIndex = 0;
    this.autoPlayInterval = null;

    this.initElements();
    this.reset();
  }

  initElements() {
    this.inputElem = document.getElementById('bpe-corpus-input');
    this.tokenDisplayElem = document.getElementById('bpe-tokens-display');
    this.vocabTableElem = document.getElementById('bpe-vocab-body');
    this.pairsTableElem = document.getElementById('bpe-pairs-body');
    this.stepCounterElem = document.getElementById('bpe-step-counter');
    this.statusElem = document.getElementById('bpe-status-msg');

    if (this.inputElem) {
      this.inputElem.value = this.initialCorpus;
    }
  }

  reset() {
    if (this.autoPlayInterval) {
      clearInterval(this.autoPlayInterval);
      this.autoPlayInterval = null;
    }

    const rawText = this.inputElem ? this.inputElem.value : this.initialCorpus;
    const text = (rawText || '').trim();

    // Tokenize into words, then split into characters + </w>
    const rawWords = text.length > 0 ? text.split(/\s+/).filter(w => w.length > 0) : [];
    this.words = rawWords.map(w => {
      const chars = w.split('');
      chars[chars.length - 1] += '</w>';
      return chars;
    });

    // Initial base vocabulary (all unique individual characters)
    this.vocab = new Map();
    let currentId = 0;
    const charSet = new Set();
    this.words.forEach(wordTokens => {
      wordTokens.forEach(t => charSet.add(t));
    });

    Array.from(charSet).sort().forEach(token => {
      this.vocab.set(token, currentId++);
    });

    this.mergeRules = [];
    this.history = [];
    this.stepIndex = 0;

    this.saveState();
    this.render();
    if (this.statusElem) {
      this.statusElem.textContent = this.words.length > 0
        ? "Khởi tạo thành công với từ vựng ký tự cơ sở."
        : "Ngữ liệu rỗng: hãy nhập ít nhất một từ để bắt đầu.";
    }
  }

  saveState() {
    this.history.push({
      words: JSON.parse(JSON.stringify(this.words)),
      vocab: new Map(this.vocab),
      mergeRules: [...this.mergeRules]
    });
  }

  getAdjacentPairs() {
    const pairCounts = new Map();
    this.words.forEach(wordTokens => {
      for (let i = 0; i < wordTokens.length - 1; i++) {
        const pairKey = `${wordTokens[i]}|||${wordTokens[i + 1]}`;
        pairCounts.set(pairKey, (pairCounts.get(pairKey) || 0) + 1);
      }
    });

    const sortedPairs = [];
    pairCounts.forEach((count, key) => {
      const [first, second] = key.split('|||');
      sortedPairs.push({ first, second, count });
    });

    sortedPairs.sort((a, b) => b.count - a.count);
    return sortedPairs;
  }

  stepForward() {
    const pairs = this.getAdjacentPairs();
    if (pairs.length === 0 || pairs[0].count < 1) {
      if (this.statusElem) {
        this.statusElem.textContent = "Đã hoàn thành! Không còn cặp ký tự nào để gộp.";
      }
      if (this.autoPlayInterval) {
        clearInterval(this.autoPlayInterval);
        this.autoPlayInterval = null;
      }
      return false;
    }

    const bestPair = pairs[0];
    const mergedToken = bestPair.first + bestPair.second;

    // Apply merge across all words
    this.words = this.words.map(wordTokens => {
      const newTokens = [];
      let i = 0;
      while (i < wordTokens.length) {
        if (i < wordTokens.length - 1 && wordTokens[i] === bestPair.first && wordTokens[i + 1] === bestPair.second) {
          newTokens.push(mergedToken);
          i += 2;
        } else {
          newTokens.push(wordTokens[i]);
          i += 1;
        }
      }
      return newTokens;
    });

    // Add new token to vocabulary
    const newId = this.vocab.size;
    this.vocab.set(mergedToken, newId);

    // Record rule
    this.mergeRules.push({
      pair: [bestPair.first, bestPair.second],
      merged: mergedToken,
      freq: bestPair.count,
      id: newId
    });

    this.stepIndex++;
    this.saveState();
    this.render();

    if (this.statusElem) {
      this.statusElem.innerHTML = `Bước ${this.stepIndex}: Đã hợp nhất cặp <strong style="color:var(--accent-cyan);">'${bpeEscapeHtml(bestPair.first)}' + '${bpeEscapeHtml(bestPair.second)}'</strong> ➔ <strong style="color:var(--accent-emerald);">'${bpeEscapeHtml(mergedToken)}'</strong> (Tần suất xuất hiện: ${bestPair.count} lần).`;
    }
    return true;
  }

  stepBackward() {
    if (this.history.length > 1) {
      this.history.pop();
      const prev = this.history[this.history.length - 1];
      this.words = JSON.parse(JSON.stringify(prev.words));
      this.vocab = new Map(prev.vocab);
      this.mergeRules = [...prev.mergeRules];
      this.stepIndex--;
      this.render();
      if (this.statusElem) {
        this.statusElem.textContent = `Quay lại bước ${this.stepIndex}.`;
      }
    }
  }

  toggleAutoPlay() {
    if (this.autoPlayInterval) {
      clearInterval(this.autoPlayInterval);
      this.autoPlayInterval = null;
      const btn = document.getElementById('bpe-play-btn');
      if (btn) btn.innerHTML = '▶ Tự động Chạy';
    } else {
      const btn = document.getElementById('bpe-play-btn');
      if (btn) btn.innerHTML = '⏸ Tạm dừng';
      this.autoPlayInterval = setInterval(() => {
        const canContinue = this.stepForward();
        if (!canContinue) {
          if (btn) btn.innerHTML = '▶ Tự động Chạy';
        }
      }, 700);
    }
  }

  render() {
    if (this.stepCounterElem) {
      this.stepCounterElem.textContent = `Bước ${this.stepIndex} | Kích thước từ vựng: ${this.vocab.size}`;
    }

    // Render tokens in corpus
    if (this.tokenDisplayElem) {
      this.tokenDisplayElem.innerHTML = '';
      this.words.forEach((wordTokens, wIdx) => {
        const wordDiv = document.createElement('div');
        wordDiv.style.display = 'inline-flex';
        wordDiv.style.flexWrap = 'wrap';
        wordDiv.style.margin = '4px 8px 4px 0';
        wordDiv.style.padding = '4px';
        wordDiv.style.background = 'rgba(255, 255, 255, 0.04)';
        wordDiv.style.borderRadius = '6px';
        wordDiv.style.border = '1px solid rgba(255, 255, 255, 0.08)';

        wordTokens.forEach(t => {
          const chip = document.createElement('span');
          chip.className = 'token-chip';
          // Color differently if it's a merged subword
          if (t.length > 1 && !t.endsWith('</w>')) {
            chip.style.background = 'rgba(16, 185, 129, 0.2)';
            chip.style.borderColor = 'rgba(16, 185, 129, 0.5)';
            chip.style.color = '#a7f3d0';
          } else if (t.endsWith('</w>') && t.length > 5) {
            chip.style.background = 'rgba(244, 63, 94, 0.2)';
            chip.style.borderColor = 'rgba(244, 63, 94, 0.5)';
            chip.style.color = '#fecdd3';
          }
          const id = this.vocab.get(t);
          chip.innerHTML = `${bpeEscapeHtml(t)} <span class="token-id">#${id !== undefined ? id : '?'}</span>`;
          wordDiv.appendChild(chip);
        });

        this.tokenDisplayElem.appendChild(wordDiv);
      });
    }

    // Render Pairs Table
    if (this.pairsTableElem) {
      const pairs = this.getAdjacentPairs();
      this.pairsTableElem.innerHTML = '';
      pairs.slice(0, 6).forEach((p, idx) => {
        const tr = document.createElement('tr');
        if (idx === 0) tr.style.background = 'rgba(6, 182, 212, 0.15)';
        tr.innerHTML = `
          <td><strong>('${bpeEscapeHtml(p.first)}', '${bpeEscapeHtml(p.second)}')</strong></td>
          <td><span style="color:var(--accent-amber); font-weight:700;">${p.count}</span></td>
          <td>${idx === 0 ? '<span style="color:var(--accent-cyan); font-weight:600;">➔ Cặp tiếp theo</span>' : '-'}</td>
        `;
        this.pairsTableElem.appendChild(tr);
      });
      if (pairs.length === 0) {
        this.pairsTableElem.innerHTML = '<tr><td colspan="3" style="color:var(--text-dim);">Không còn cặp nào.</td></tr>';
      }
    }

    // Render Vocab Table
    if (this.vocabTableElem) {
      this.vocabTableElem.innerHTML = '';
      const recentTokens = Array.from(this.vocab.entries()).slice(-10);
      recentTokens.forEach(([tok, id]) => {
        const tr = document.createElement('tr');
        tr.innerHTML = `
          <td><code>#${id}</code></td>
          <td><strong style="color: var(--text-main);">${bpeEscapeHtml(tok)}</strong></td>
          <td>${tok.length > 1 ? '<span style="color:var(--accent-emerald);">Merged Subword</span>' : 'Base Character'}</td>
        `;
        this.vocabTableElem.appendChild(tr);
      });
    }
  }
}

let bpeInstance = null;
function initBPESimulator() {
  if (document.getElementById('bpe-corpus-input')) {
    bpeInstance = new BPESimulator();
  }
}
document.addEventListener('DOMContentLoaded', initBPESimulator);
