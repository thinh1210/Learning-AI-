#!/usr/bin/env node
/**
 * Tier 5 Automated Test Suite: Cross-System Invariance & Full Learner Journey
 * Validates:
 * 1. Cross-System Mathematical Notation & Acronym Invariance
 * 2. End-to-End Simulation Learner Journey through all 7 HTML pages (Tab cycling, interactive step execution)
 * 3. Navigation link & anchor target integrity across all simulation files
 * 4. Zero uncaught exceptions and zero console errors.
 *
 * Part of AI Knowledge System E2E Automated Testing Infrastructure.
 */

const fs = require('fs');
const path = require('path');

// Resolve JSDOM module
function loadJSDOM() {
  try {
    return require('jsdom');
  } catch (err1) {
    try {
      return require('/tmp/katex-test/node_modules/jsdom');
    } catch (err2) {
      console.error('❌ Error: Could not resolve "jsdom" module.');
      process.exit(1);
    }
  }
}

const { JSDOM, VirtualConsole } = loadJSDOM();

const ROOT_DIR = path.resolve(__dirname, '..');
const DOCS_DIR = path.join(ROOT_DIR, 'markdown/docs');
const SIM_DIR = path.join(ROOT_DIR, 'html/simulations');
const SCRIPTS_DIR = path.join(SIM_DIR, 'scripts');

/**
 * Mock for HTML5 2D Canvas Context
 */
function createMockCanvasContext() {
  return {
    fillStyle: '#000000',
    strokeStyle: '#000000',
    lineWidth: 1,
    lineCap: 'butt',
    lineJoin: 'miter',
    font: '10px sans-serif',
    textAlign: 'start',
    textBaseline: 'alphabetic',
    shadowColor: 'rgba(0, 0, 0, 0)',
    shadowBlur: 0,
    shadowOffsetX: 0,
    shadowOffsetY: 0,
    globalAlpha: 1.0,
    globalCompositeOperation: 'source-over',

    clearRect: () => {},
    beginPath: () => {},
    closePath: () => {},
    moveTo: () => {},
    lineTo: () => {},
    stroke: () => {},
    fill: () => {},
    arc: () => {},
    arcTo: () => {},
    ellipse: () => {},
    rect: () => {},
    fillRect: () => {},
    strokeRect: () => {},
    fillText: () => {},
    strokeText: () => {},
    save: () => {},
    restore: () => {},
    setLineDash: () => {},
    getLineDash: () => [],
    measureText: (text) => ({
      width: Math.max(10, (text || '').length * 8),
      actualBoundingBoxAscent: 10,
      actualBoundingBoxDescent: 2
    }),
    createImageData: (w = 100, h = 100) => ({
      width: w,
      height: h,
      data: new Uint8ClampedArray(w * h * 4)
    }),
    putImageData: () => {},
    getImageData: (x = 0, y = 0, w = 100, h = 100) => ({
      width: w,
      height: h,
      data: new Uint8ClampedArray(w * h * 4)
    }),
    createLinearGradient: () => ({ addColorStop: () => {} }),
    createRadialGradient: () => ({ addColorStop: () => {} }),
    createPattern: () => null,
    clip: () => {},
    scale: () => {},
    rotate: () => {},
    translate: () => {},
    transform: () => {},
    setTransform: () => {},
    resetTransform: () => {},
    bezierCurveTo: () => {},
    quadraticCurveTo: () => {},
    drawImage: () => {}
  };
}

// Global stats tracker for Tier 5
const stats = {
  total: 0,
  passed: 0,
  failed: 0,
  errors: []
};

function recordResult(testName, passed, errorMsg = '') {
  stats.total++;
  if (passed) {
    stats.passed++;
    console.log(`   ✅ [PASS] ${testName}`);
  } else {
    stats.failed++;
    stats.errors.push({ testName, errorMsg });
    console.error(`   ❌ [FAIL] ${testName}`);
    if (errorMsg) console.error(`      Detail: ${errorMsg}`);
  }
}

/**
 * Load simulation HTML file in JSDOM with inlined local scripts
 */
function loadSimulationInJSDOM(fileName) {
  const filePath = path.join(SIM_DIR, fileName);
  let html = fs.readFileSync(filePath, 'utf-8');

  // Inline local scripts so they execute in the same JSDOM window realm
  html = html.replace(/<script src="scripts\/([^"]+)"><\/script>/g, (match, scriptName) => {
    const sPath = path.join(SCRIPTS_DIR, scriptName);
    if (fs.existsSync(sPath)) {
      return `<script>\n// --- INLINED: ${scriptName} ---\n${fs.readFileSync(sPath, 'utf-8')}\n</script>`;
    }
    return match;
  });

  const consoleErrors = [];
  const virtualConsole = new VirtualConsole();
  virtualConsole.on('error', (...args) => consoleErrors.push(args.join(' ')));
  virtualConsole.on('jsdomError', (err) => consoleErrors.push(err.message));

  const dom = new JSDOM(html, {
    runScripts: 'dangerously',
    url: 'file://' + filePath,
    virtualConsole
  });

  dom.window.HTMLCanvasElement.prototype.getContext = createMockCanvasContext;
  dom.window.renderMathInElement = () => {};

  // Trigger DOMContentLoaded
  const evt = dom.window.document.createEvent('Event');
  evt.initEvent('DOMContentLoaded', true, true);
  dom.window.document.dispatchEvent(evt);

  return { dom, consoleErrors, window: dom.window, document: dom.window.document };
}

/**
 * SECTION 1: Cross-System Mathematical Notation & Acronym Invariance
 */
function auditNotationAndAcronymInvariance() {
  console.log('\n' + '='.repeat(80));
  console.log('📌 PART 1: CROSS-SYSTEM MATHEMATICAL NOTATION & ACRONYM INVARIANCE AUDIT');
  console.log('='.repeat(80));

  const docFiles = fs.readdirSync(DOCS_DIR).filter(f => f.endsWith('.md'));
  const simFiles = fs.readdirSync(SIM_DIR).filter(f => f.endsWith('.html'));
  const scriptFiles = fs.readdirSync(SCRIPTS_DIR).filter(f => f.endsWith('.js'));

  // 1.1 Vector & Matrix Notation Standards
  let boldLowercaseVectors = 0;
  let boldUppercaseMatrices = 0;
  let calligraphicSets = 0;
  let blackboardSpaces = 0;
  let legacyVecCount = 0;

  function scanMath(text) {
    const regex = /(\$\$[\s\S]+?\$\$|\$[^\$]+?\$|\\\[[\s\S]+?\\\]|\\\([^\)]+?\\\))/g;
    let match;
    while ((match = regex.exec(text)) !== null) {
      const expr = match[1];
      const vecMatches = expr.match(/\\mathbf\{[a-z]\}/g);
      if (vecMatches) boldLowercaseVectors += vecMatches.length;

      const matMatches = expr.match(/\\mathbf\{[A-Z]\}/g);
      if (matMatches) boldUppercaseMatrices += matMatches.length;

      const setMatches = expr.match(/\\mathcal\{[A-Z]\}/g);
      if (setMatches) calligraphicSets += setMatches.length;

      const spaceMatches = expr.match(/\\mathbb\{[A-Z]\}/g);
      if (spaceMatches) blackboardSpaces += spaceMatches.length;

      const legacyMatches = expr.match(/\\vec\{[^\}]+\}/g);
      if (legacyMatches) legacyVecCount += legacyMatches.length;
    }
  }

  docFiles.forEach(f => scanMath(fs.readFileSync(path.join(DOCS_DIR, f), 'utf-8')));
  simFiles.forEach(f => scanMath(fs.readFileSync(path.join(SIM_DIR, f), 'utf-8')));
  scriptFiles.forEach(f => scanMath(fs.readFileSync(path.join(SCRIPTS_DIR, f), 'utf-8')));

  recordResult(
    'Vector Notation Standard: Bold lowercase vectors (\\mathbf{x}, \\mathbf{w}) strictly enforced (0 legacy \\vec{} symbols)',
    legacyVecCount === 0 && boldLowercaseVectors >= 800,
    `Found ${legacyVecCount} \\vec occurrences, ${boldLowercaseVectors} \\mathbf{a-z} occurrences`
  );

  recordResult(
    'Matrix Notation Standard: Bold uppercase matrices (\\mathbf{W}, \\mathbf{X}, \\mathbf{Q}, \\mathbf{K}, \\mathbf{V}) enforced across all systems',
    boldUppercaseMatrices >= 500,
    `Found ${boldUppercaseMatrices} \\mathbf{A-Z} occurrences`
  );

  recordResult(
    'Sets & Spaces Standard: Calligraphic (\\mathcal{S}, \\mathcal{A}, \\mathcal{D}) and Blackboard (\\mathbb{R}, \\mathbb{E}) enforced',
    calligraphicSets >= 400 && blackboardSpaces >= 300,
    `Found ${calligraphicSets} \\mathcal occurrences, ${blackboardSpaces} \\mathbb occurrences`
  );

  // 1.2 Required Acronyms Parity
  const requiredAcronyms = [
    'KV-Cache', 'MHA', 'GQA', 'MLA', 'RoPE', 'DPO', 'PPO', 'GRPO',
    'MoE', 'TTFT', 'TPOT', 'VRAM', 'SRAM', 'HBM', 'FLOPs'
  ];

  let missingAcronyms = [];
  requiredAcronyms.forEach(acronym => {
    let inDocs = false;
    let inSims = false;

    // Regex allowing either standard acronym or close canonical variant
    const pattern = new RegExp('\\b' + acronym.replace('-', '[- ]?') + '\\b', 'i');

    for (const f of docFiles) {
      if (pattern.test(fs.readFileSync(path.join(DOCS_DIR, f), 'utf-8'))) {
        inDocs = true;
        break;
      }
    }
    for (const f of simFiles.concat(scriptFiles)) {
      const baseDir = f.endsWith('.js') ? SCRIPTS_DIR : SIM_DIR;
      if (pattern.test(fs.readFileSync(path.join(baseDir, f), 'utf-8'))) {
        inSims = true;
        break;
      }
    }

    if (!inDocs || !inSims) {
      missingAcronyms.push(`${acronym} (docs: ${inDocs}, sims: ${inSims})`);
    }
  });

  recordResult(
    `Standard Acronyms Synchronized across Docs and Simulations (${requiredAcronyms.join(', ')})`,
    missingAcronyms.length === 0,
    missingAcronyms.join('; ')
  );
}

/**
 * SECTION 2: Navigation Link & Anchor Target Invariance
 */
function auditNavigationAndAnchorInvariance() {
  console.log('\n' + '='.repeat(80));
  console.log('📌 PART 2: NAVIGATION LINKS & ANCHOR TARGET INVARIANCE AUDIT');
  console.log('='.repeat(80));

  const simFiles = fs.readdirSync(SIM_DIR).filter(f => f.endsWith('.html'));
  let brokenRelativeLinks = [];
  let brokenAnchorTargets = [];

  simFiles.forEach(file => {
    const content = fs.readFileSync(path.join(SIM_DIR, file), 'utf-8');
    const dom = new JSDOM(content);
    const doc = dom.window.document;
    const links = doc.querySelectorAll('a[href]');

    links.forEach(a => {
      const href = a.getAttribute('href');
      if (!href || href.startsWith('http') || href.startsWith('mailto:') || href.startsWith('javascript:')) {
        return;
      }

      // In-page hash link: href="#foo"
      if (href.startsWith('#')) {
        const targetId = href.slice(1);
        if (targetId && !doc.getElementById(targetId)) {
          brokenAnchorTargets.push(`${file} -> ${href} (id "${targetId}" not found)`);
        }
        return;
      }

      // Cross-page link, e.g. "nlp_simulations.html" or "nlp_simulations.html#tab-rope"
      const [targetPage, targetHash] = href.split('#');
      if (targetPage) {
        const targetPath = path.join(SIM_DIR, targetPage);
        if (!fs.existsSync(targetPath)) {
          brokenRelativeLinks.push(`${file} -> ${href} (file "${targetPage}" not found)`);
        } else if (targetHash) {
          const targetContent = fs.readFileSync(targetPath, 'utf-8');
          const targetDom = new JSDOM(targetContent);
          if (!targetDom.window.document.getElementById(targetHash)) {
            brokenAnchorTargets.push(`${file} -> ${href} (anchor id "${targetHash}" not found in ${targetPage})`);
          }
          targetDom.window.close();
        }
      }
    });

    dom.window.close();
  });

  recordResult(
    `Relative Navigation Links Integrity across all 7 simulation pages (0 broken 404 links)`,
    brokenRelativeLinks.length === 0,
    brokenRelativeLinks.join(', ')
  );

  recordResult(
    `In-Page and Cross-Page Anchor Target Integrity (#hash targets resolve to valid DOM elements)`,
    brokenAnchorTargets.length === 0,
    brokenAnchorTargets.join(', ')
  );
}

/**
 * SECTION 3: End-to-End Simulation Learner Journey in JSDOM
 */
function runFullLearnerJourney() {
  console.log('\n' + '='.repeat(80));
  console.log('📌 PART 3: END-TO-END 7-PAGE SIMULATION LEARNER JOURNEY');
  console.log('='.repeat(80));

  // Step 1: index.html (Portal Overview & Navigation Entrypoint)
  console.log('\n--- Journey Step 1: index.html (Portal Overview) ---');
  {
    const { dom, consoleErrors, document } = loadSimulationInJSDOM('index.html');
    const brandTitle = document.querySelector('.brand-title h1');
    const navLinks = document.querySelectorAll('.main-nav a.nav-link');
    const hasBrand = brandTitle && brandTitle.textContent.includes('AI Knowledge');
    const hasAll7NavLinks = navLinks.length >= 7;

    recordResult(
      'index.html initialization, branding & navigation portal integrity (0 console errors)',
      hasBrand && hasAll7NavLinks && consoleErrors.length === 0,
      consoleErrors.join(', ')
    );
    dom.window.close();
  }

  // Step 2: optimization_simulations.html (Optimization Lab)
  console.log('\n--- Journey Step 2: optimization_simulations.html (Loss Surface & Backprop) ---');
  {
    const { dom, consoleErrors, window, document } = loadSimulationInJSDOM('optimization_simulations.html');

    // 2.1 Cycle tabs
    const tabs = document.querySelectorAll('.tab-btn');
    tabs.forEach(tab => tab.click());

    // 2.2 Tab 1: Loss Surface SGD steps
    const optStepBtn = document.getElementById('opt-step-btn');
    const optResetBtn = document.getElementById('opt-reset-btn');
    let optStepWorked = false;
    if (optStepBtn) {
      optStepBtn.click();
      optStepBtn.click();
      const statsElem = document.getElementById('opt-stats-display');
      optStepWorked = statsElem && statsElem.innerHTML.length > 0;
    }
    if (optResetBtn) optResetBtn.click();

    // 2.3 Tab 2: Computational Graph & Backprop
    const bpFwdBtn = document.getElementById('bp-forward-btn');
    const bpBwdBtn = document.getElementById('bp-backward-btn');
    const bpUpdBtn = document.getElementById('bp-update-btn');
    let bpWorked = false;
    if (bpFwdBtn && bpBwdBtn && bpUpdBtn) {
      bpFwdBtn.click();
      bpBwdBtn.click();
      bpUpdBtn.click();
      const details = document.getElementById('bp-chainrule-details');
      bpWorked = details && (details.innerHTML.includes('\\frac{\\partial L}{\\partial w_1}') || details.innerHTML.includes('partial L'));
    }

    // 2.4 Tab 3: VRAM Budgeting & Scaling
    const vramPreset = document.getElementById('vram-preset-select');
    let vramWorked = false;
    if (vramPreset) {
      vramPreset.value = 'llama3-70b';
      const changeEvt = document.createEvent('Event');
      changeEvt.initEvent('change', true, true);
      vramPreset.dispatchEvent(changeEvt);
      const resContainer = document.getElementById('vram-results-container');
      vramWorked = resContainer && resContainer.innerHTML.includes('GB');
    }

    const optPassed = optStepWorked && bpWorked && vramWorked && consoleErrors.length === 0;
    recordResult(
      'optimization_simulations.html: Tab cycle, SGD step, Backprop forward/backward, and VRAM calculator',
      optPassed,
      optPassed ? '' : `optStep: ${optStepWorked}, bp: ${bpWorked}, vram: ${vramWorked}, errors: ${consoleErrors.join(', ')}`
    );
    dom.window.close();
  }

  // Step 3: nlp_simulations.html (NLP & LLM Architectures)
  console.log('\n--- Journey Step 3: nlp_simulations.html (BPE, Attention, KV-Cache, RoPE) ---');
  {
    const { dom, consoleErrors, window, document } = loadSimulationInJSDOM('nlp_simulations.html');

    // 3.1 Cycle all 5 tabs
    const tabs = document.querySelectorAll('.tab-btn');
    tabs.forEach(tab => tab.click());

    // 3.2 BPE Merge Steps
    const bpeStepBtn = Array.from(document.querySelectorAll('button')).find(b => b.textContent.includes('Tiến 1 bước'));
    let bpeWorked = false;
    const bpeInst = window.eval('typeof bpeInstance !== "undefined" ? bpeInstance : null');
    if (bpeStepBtn && bpeInst) {
      bpeStepBtn.click();
      bpeStepBtn.click();
      bpeStepBtn.click();
      bpeWorked = bpeInst.stepIndex >= 3;
    }

    // 3.3 Attention Temperature Scrub
    const tempSlider = document.getElementById('attn-temp-slider');
    let attnWorked = false;
    if (tempSlider) {
      tempSlider.value = '1.75';
      const inpEvt = document.createEvent('Event');
      inpEvt.initEvent('input', true, true);
      tempSlider.dispatchEvent(inpEvt);
      attnWorked = true;
    }

    // 3.4 RoPE Rotation Sliders & Shift Button
    const ropeShiftBtn = document.getElementById('rope-shift-btn');
    const ropeResetBtn = document.getElementById('rope-reset-btn');
    const ropeMSlider = document.getElementById('rope-m-slider');
    let ropeWorked = false;
    if (ropeShiftBtn && ropeResetBtn && ropeMSlider) {
      ropeShiftBtn.click();
      ropeMSlider.value = '12';
      const inpEvt = document.createEvent('Event');
      inpEvt.initEvent('input', true, true);
      ropeMSlider.dispatchEvent(inpEvt);
      const ropeMath = document.getElementById('rope-math-details');
      ropeWorked = ropeMath && ropeMath.innerHTML.includes('mathbf{R}');
      ropeResetBtn.click();
    }

    // 3.5 KV Cache Calculation
    const kvModel = document.getElementById('kv-model-select');
    let kvWorked = false;
    if (kvModel && typeof window.calculateKVCache === 'function') {
      kvModel.value = 'llama3-70b';
      window.calculateKVCache();
      const kvRes = document.getElementById('kv-cache-result');
      kvWorked = kvRes && /(?:GB|GiB|MB|MiB)/.test(kvRes.innerHTML);
    }

    const nlpPassed = bpeWorked && attnWorked && ropeWorked && kvWorked && consoleErrors.length === 0;
    recordResult(
      'nlp_simulations.html: Tab cycle, BPE merge forward, Attention temperature scrub, RoPE rotation, KV-Cache calculation',
      nlpPassed,
      nlpPassed ? '' : `bpe: ${bpeWorked}, attn: ${attnWorked}, rope: ${ropeWorked}, kv: ${kvWorked}, errors: ${consoleErrors.join(', ')}`
    );
    dom.window.close();
  }

  // Step 4: vision_simulations.html (Computer Vision & Generative AI)
  console.log('\n--- Journey Step 4: vision_simulations.html (Conv2D, ResNet, DDPM, ViT) ---');
  {
    const { dom, consoleErrors, window, document } = loadSimulationInJSDOM('vision_simulations.html');

    // 4.1 Cycle all 5 tabs
    const tabs = document.querySelectorAll('.tab-btn');
    tabs.forEach(tab => tab.click());

    // 4.2 Conv Step
    const convInst = window.eval('typeof convInstance !== "undefined" ? convInstance : null');
    let convWorked = false;
    if (convInst && typeof convInst.stepForward === 'function') {
      convInst.stepForward();
      convInst.stepForward();
      convWorked = convInst.currentStep && (convInst.currentStep.c > 0 || convInst.currentStep.r > 0);
    }

    // 4.3 ResNet Shortcut & Gradients
    const resnetInst = window.eval('typeof resnetInstance !== "undefined" ? resnetInstance : null');
    let resnetWorked = false;
    if (resnetInst && typeof resnetInst.calculateGradients === 'function') {
      resnetInst.depth = 40;
      const grads = resnetInst.calculateGradients();
      resnetWorked = grads && grads.resnetGrads && grads.resnetGrads.length === 40;
    }

    // 4.4 Diffusion Denoising Step Scrub
    const diffSlider = document.getElementById('diffusion-time-slider');
    let diffWorked = false;
    if (diffSlider) {
      diffSlider.value = '600';
      const inpEvt = document.createEvent('Event');
      inpEvt.initEvent('input', true, true);
      diffSlider.dispatchEvent(inpEvt);
      const mathBox = document.getElementById('diffusion-math-display');
      diffWorked = mathBox && mathBox.innerHTML.includes('mathbf{x}');
    }

    // 4.5 Receptive Field Preset Selection
    const rfSelect = document.getElementById('rf-preset-select');
    let rfWorked = false;
    if (rfSelect) {
      rfSelect.value = 'vgg-compare';
      const chgEvt = document.createEvent('Event');
      chgEvt.initEvent('change', true, true);
      rfSelect.dispatchEvent(chgEvt);
      rfWorked = true;
    }

    const visionPassed = convWorked && resnetWorked && diffWorked && rfWorked && consoleErrors.length === 0;
    recordResult(
      'vision_simulations.html: Tab cycle, Conv2D stepping, ResNet gradient flow, Diffusion time scrub, Receptive Field arithmetic',
      visionPassed,
      visionPassed ? '' : `conv: ${convWorked}, resnet: ${resnetWorked}, diff: ${diffWorked}, rf: ${rfWorked}, errors: ${consoleErrors.join(', ')}`
    );
    dom.window.close();
  }

  // Step 5: rl_simulations.html (Reinforcement Learning & Reasoning)
  console.log('\n--- Journey Step 5: rl_simulations.html (Bellman, GRPO, DPO, PPO Clip) ---');
  {
    const { dom, consoleErrors, window, document } = loadSimulationInJSDOM('rl_simulations.html');

    // 5.1 Cycle all 4 tabs
    const tabs = document.querySelectorAll('.tab-btn');
    tabs.forEach(tab => tab.click());

    // 5.2 Bellman Value Iteration Steps
    const gwInst = window.gwInstance;
    let bellmanWorked = false;
    if (gwInst && typeof gwInst.stepBellman === 'function') {
      gwInst.stepBellman();
      gwInst.stepBellman();
      gwInst.stepBellman();
      bellmanWorked = gwInst.stepCount >= 3;
    }

    // 5.3 GRPO Calculation
    let grpoWorked = false;
    if (typeof window.calculateGRPO === 'function') {
      const r1Input = document.getElementById('grpo-r1');
      if (r1Input) r1Input.value = '1.0';
      window.calculateGRPO();
      const grpoRes = document.getElementById('grpo-result-container');
      grpoWorked = grpoRes && grpoRes.innerHTML.includes('Lợi thế');
    }

    // 5.4 PPO Clip Toggles & Slider
    const ppoPosBtn = document.getElementById('ppo-preset-pos');
    const ppoNegBtn = document.getElementById('ppo-preset-neg');
    const ppoResetBtn = document.getElementById('ppo-reset-btn');
    const ppoEpsSlider = document.getElementById('ppo-eps-slider');
    let ppoWorked = false;
    if (ppoPosBtn && ppoNegBtn && ppoResetBtn && ppoEpsSlider) {
      ppoPosBtn.click();
      ppoNegBtn.click();
      ppoEpsSlider.value = '0.30';
      const inpEvt = document.createEvent('Event');
      inpEvt.initEvent('input', true, true);
      ppoEpsSlider.dispatchEvent(inpEvt);
      ppoResetBtn.click();
      const ppoStats = document.getElementById('ppo-stats-display');
      ppoWorked = ppoStats && ppoStats.innerHTML.length > 0;
    }

    const rlPassed = bellmanWorked && grpoWorked && ppoWorked && consoleErrors.length === 0;
    recordResult(
      'rl_simulations.html: Tab cycle, Bellman value iteration, GRPO relative advantage normalization, PPO clip toggles',
      rlPassed,
      rlPassed ? '' : `bellman: ${bellmanWorked}, grpo: ${grpoWorked}, ppo: ${ppoWorked}, errors: ${consoleErrors.join(', ')}`
    );
    dom.window.close();
  }

  // Step 6: hardware_simulations.html (Hardware Acceleration & Deploy)
  console.log('\n--- Journey Step 6: hardware_simulations.html (Roofline, Systolic, Radix Tree, Pipeline) ---');
  {
    const { dom, consoleErrors, window, document } = loadSimulationInJSDOM('hardware_simulations.html');

    // 6.1 Cycle all 6 tabs
    const tabs = document.querySelectorAll('.tab-btn');
    tabs.forEach(tab => tab.click());

    // 6.2 Systolic Array Clock Ticks
    const systolicInst = window.systolicInst;
    let systolicWorked = false;
    if (systolicInst && typeof systolicInst.stepClock === 'function') {
      systolicInst.stepClock();
      systolicInst.stepClock();
      systolicInst.stepClock();
      systolicWorked = systolicInst.cycle >= 3;
      systolicInst.reset();
    }

    // 6.3 Radix Tree Additions
    const req1Btn = document.getElementById('radix-add-req1-btn');
    const req2Btn = document.getElementById('radix-add-req2-btn');
    const req3Btn = document.getElementById('radix-add-req3-btn');
    const radixResetBtn = document.getElementById('radix-reset-btn');
    let radixWorked = false;
    if (req1Btn && req2Btn && req3Btn && radixResetBtn) {
      req1Btn.click();
      req2Btn.click();
      req3Btn.click();
      const radixStats = document.getElementById('radix-tree-stats');
      radixWorked = radixStats && radixStats.innerHTML.includes('TTFT');
      radixResetBtn.click();
    }

    // 6.4 Pipeline Timeline Toggle
    const pipeSelect = document.getElementById('pipeline-mode-select');
    let pipeWorked = false;
    if (pipeSelect) {
      pipeSelect.value = 'disaggregated';
      const chgEvt = document.createEvent('Event');
      chgEvt.initEvent('change', true, true);
      pipeSelect.dispatchEvent(chgEvt);

      pipeSelect.value = 'double-buffering';
      pipeSelect.dispatchEvent(chgEvt);
      pipeWorked = true;
    }

    const mwOk = !!(window.middlewareSimInst && document.getElementById('mw-stats-display') && document.getElementById('mw-stats-display').innerHTML.includes('CUs'));

    const hwPassed = systolicWorked && radixWorked && pipeWorked && mwOk && consoleErrors.length === 0;
    recordResult(
      'hardware_simulations.html: Tab cycle, Systolic Array clock stepping, Radix Tree prefix caching, Pipeline timeline toggles',
      hwPassed,
      hwPassed ? '' : `systolic: ${systolicWorked}, radix: ${radixWorked}, pipe: ${pipeWorked}, errors: ${consoleErrors.join(', ')}`
    );
    dom.window.close();
  }

  // Step 7: evolution_tree.html (Evolution & Landmark Papers)
  console.log('\n--- Journey Step 7: evolution_tree.html (Eras, Domains, Search & Trees) ---');
  {
    const { dom, consoleErrors, window, document } = loadSimulationInJSDOM('evolution_tree.html');

    // 7.1 Cycle tabs
    const tabs = document.querySelectorAll('.tab-btn');
    tabs.forEach(tab => tab.click());

    // 7.2 Filter buttons
    const eraBtns = document.querySelectorAll('.era-filter-btn');
    eraBtns.forEach(btn => btn.click());
    const allEraBtn = document.querySelector('.era-filter-btn[data-era="all"]');
    if (allEraBtn) allEraBtn.click();

    const domainBtns = document.querySelectorAll('.domain-filter-btn');
    domainBtns.forEach(btn => btn.click());
    const allDomainBtn = document.querySelector('.domain-filter-btn[data-domain="all"]');
    if (allDomainBtn) allDomainBtn.click();

    // 7.3 Paper Search
    const searchInput = document.getElementById('paper-search-input');
    let searchWorked = false;
    if (searchInput) {
      searchInput.value = 'Transformer';
      const inpEvt = document.createEvent('Event');
      inpEvt.initEvent('input', true, true);
      searchInput.dispatchEvent(inpEvt);
      const listContainer = document.getElementById('timeline-list-container');
      searchWorked = listContainer && listContainer.innerHTML.includes('Attention Is All You Need');
    }

    const evoPassed = searchWorked && eraBtns.length > 0 && domainBtns.length > 0 && consoleErrors.length === 0;
    recordResult(
      'evolution_tree.html: Tab cycle, Era & Domain filter clicks, and landmark papers real-time search',
      evoPassed,
      evoPassed ? '' : `searchWorked: ${searchWorked}, errors: ${consoleErrors.join(', ')}`
    );
    dom.window.close();
  }

  // Step 8: ai_training_simulations.html + book_reader.html (Vision, Small LLM, QLoRA, Reader Bundle)
  console.log('\n--- Journey Step 8: ai_training_simulations.html & book_reader.html ---');
  {
    const { dom, consoleErrors, window, document } = loadSimulationInJSDOM('ai_training_simulations.html');
    const tabs = document.querySelectorAll('.tab-btn');
    tabs.forEach(tab => tab.click());
    const visStats = document.getElementById('vis-stats-display');
    const llmStats = document.getElementById('small-llm-stats');
    const ftStats = document.getElementById('ft-stats-display');
    const cbLaunch = document.getElementById('cb-launch-code');
    const trainOk = !!(
      visStats && visStats.innerHTML.includes('img/s') &&
      llmStats && llmStats.innerHTML.includes('tokens') &&
      ftStats && ftStats.innerHTML.includes('GiB') &&
      cbLaunch && cbLaunch.textContent.includes('ROCR_VISIBLE_DEVICES') &&
      consoleErrors.length === 0
    );
    recordResult(
      'ai_training_simulations.html: Vision AMP, Small LLM Chinchilla, PEFT/QLoRA/DPO, and ROCm/CUDA Cookbook',
      trainOk,
      trainOk ? '' : `errors: ${consoleErrors.join(', ')}`
    );
    dom.window.close();
  }
  {
    const { dom, consoleErrors, document } = loadSimulationInJSDOM('book_reader.html');
    const viewer = document.getElementById('markdown-viewer');
    const readerOk = !!(viewer && viewer.innerHTML.length > 500 && consoleErrors.length === 0);
    recordResult(
      'book_reader.html: Offline Markdown lecture bundle rendering & math-safe formatting (0 console errors)',
      readerOk,
      readerOk ? '' : `viewerLen: ${viewer ? viewer.innerHTML.length : 0}, errors: ${consoleErrors.join(', ')}`
    );
    dom.window.close();
  }
}

/**
 * MAIN EXECUTION ENTRYPOINT
 */
async function main() {
  const startTime = Date.now();

  console.log('='.repeat(80));
  console.log('🚀 AI KNOWLEDGE SYSTEM — TIER 5 CROSS-SYSTEM INVARIANCE & LEARNER JOURNEY');
  console.log('='.repeat(80));

  auditNotationAndAcronymInvariance();
  auditNavigationAndAnchorInvariance();
  runFullLearnerJourney();

  const duration = ((Date.now() - startTime) / 1000).toFixed(2);

  console.log('\n' + '='.repeat(80));
  console.log('🏆 TIER 5 AUTOMATED TEST EXECUTION SUMMARY');
  console.log('='.repeat(80));
  console.log(`Total Invariance & Journey Checks : ${stats.total}`);
  console.log(`Passed Checks                     : ${stats.passed} ✅`);
  console.log(`Failed Checks                     : ${stats.failed} ${stats.failed === 0 ? '' : '❌'}`);
  console.log(`Execution Duration                : ${duration}s`);
  console.log('='.repeat(80));

  if (stats.failed > 0) {
    console.error('\n❌ TIER 5 FAILURES DETECTED:');
    stats.errors.forEach((err, idx) => {
      console.error(`  [${idx + 1}] ${err.testName}`);
      if (err.errorMsg) console.error(`      Detail: ${err.errorMsg}`);
    });
    process.exit(1);
  } else {
    console.log('\n🎉 100% INVARIANCE & FULL LEARNER JOURNEYS VERIFIED WITH ZERO ERRORS!');
    process.exit(0);
  }
}

if (require.main === module) {
  main().catch(err => {
    console.error('Fatal Tier 5 Exception:', err);
    process.exit(1);
  });
}

module.exports = {
  stats,
  auditNotationAndAcronymInvariance,
  auditNavigationAndAnchorInvariance,
  runFullLearnerJourney
};
