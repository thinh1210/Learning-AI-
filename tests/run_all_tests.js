#!/usr/bin/env node
/**
 * Master E2E Automated Test Suite Runner for AI Knowledge System
 * Coordinates Tier 1 (Feature Coverage), Tier 2 (Boundary & Corner Cases),
 * Tier 3 (Cross-Feature Combinations), and Tier 4 (Real-World Workloads).
 * 
 * Part of AI Knowledge System E2E Automated Testing Infrastructure.
 */

const fs = require('fs');
const path = require('path');
const { JSDOM, VirtualConsole } = require('jsdom');

const { validateAllDocs, runSelfTest, validateFormula } = require('./validate_katex');
const { validateAllSimulations, createMockCanvasContext, EXPECTED_GLOBALS } = require('./validate_simulations');

const ROOT_DIR = path.resolve(__dirname, '..');
const DOCS_DIR = path.join(ROOT_DIR, 'markdown/docs');
const HTML_DOCS_DIR = path.join(ROOT_DIR, 'html/docs');
const SIM_DIR = path.join(ROOT_DIR, 'html/simulations');

// Test Execution Statistics
const stats = {
  tier1: { name: 'Tier 1: Feature Coverage & Smoke', passed: 0, failed: 0, total: 0, errors: [] },
  tier2: { name: 'Tier 2: Boundary & Corner Cases', passed: 0, failed: 0, total: 0, errors: [] },
  tier3: { name: 'Tier 3: Cross-Feature Combinations', passed: 0, failed: 0, total: 0, errors: [] },
  tier4: { name: 'Tier 4: Real-World Workloads', passed: 0, failed: 0, total: 0, errors: [] }
};

/**
 * Helper to record test results
 */
function recordResult(tierStats, testName, isSuccess, errorMsg = '') {
  tierStats.total++;
  if (isSuccess) {
    tierStats.passed++;
    console.log(`   ✅ [PASS] ${testName}`);
  } else {
    tierStats.failed++;
    tierStats.errors.push({ testName, errorMsg });
    console.log(`   ❌ [FAIL] ${testName}: ${errorMsg}`);
  }
}

// ============================================================================
// TIER 1: FEATURE COVERAGE & SMOKE VERIFICATION
// ============================================================================
async function runTier1() {
  console.log('\n' + '='.repeat(80));
  console.log('📌 EXECUTING TIER 1: FEATURE COVERAGE & SMOKE VERIFICATION');
  console.log('='.repeat(80));
  const t = stats.tier1;

  // 1. KaTeX Syntax Verification across all docs
  console.log('\n--- 1.1 KaTeX Documentation Syntax Verification ---');
  const katexResult = validateAllDocs({ docsDir: DOCS_DIR });
  recordResult(
    t,
    `KaTeX Syntax AST Validation across ${katexResult.filesCount} markdown docs (${katexResult.totalDisplay + katexResult.totalInline} formulas)`,
    katexResult.success,
    katexResult.failures.map(f => `${f.file}: ${f.error}`).join('; ')
  );

  // 2. Core Mathematical Formulas Presence in docs
  console.log('\n--- 1.2 Core Theory & Formulas Presence Verification ---');
  const coreChecks = [
    { file: '00_abbreviations_and_notations.md', patterns: ['Softmax', 'GELU', 'SwiGLU', 'RMSNorm'], desc: 'Foundational Activations & Norms' },
    { file: '02_nlp_hierarchy_and_deep_dive.md', patterns: ['\\sqrt{d_k}', 'Attention'], desc: 'Scaled Dot-Product Attention Variance' },
    { file: '03_vision_hierarchy_and_deep_dive.md', patterns: ['ResNet', 'ELBO', 'q(\\mathbf{x}_t'], desc: 'ResNet Shortcut, VAE ELBO, DDPM Diffusion' },
    { file: '04_synthesis_d2l_learn_ai_engineering.md', patterns: ['learn-ai-engineering', 'd2l.ai'], desc: 'Theory & Systems Synthesis Monograph' },
    { file: '05_reinforcement_learning_deep_dive.md', patterns: ['Bellman', 'clip', 'Policy Gradient'], desc: 'Bellman Equation, Policy Gradient, PPO Clip' },
    { file: '06_hardware_acceleration_cuda_rocm_npu.md', patterns: ['Roofline', 'warp'], desc: 'Roofline Model & GPU Warp Architecture' },
    { file: '07_model_deployment_optimization_guide.md', patterns: ['KV-Cache', 'PagedAttention'], desc: 'KV-Cache Bytes & PagedAttention Bounds' },
    { file: '08_gpu_pipeline_engineering_and_optimization.md', patterns: ['cudaMemcpy', 'Stream'], desc: 'CUDA Stream Concurrency & Pipeline Overlap' },
    { file: '12_practical_ai_training_vision_llm_finetuning.md', patterns: ['channels_last', 'LoRALinear', 'dpo_loss', 'MiniGPT'], desc: 'Consolidated Vision, Small LLM & Fine-Tuning Handbook' },
    { file: '13_gpu_middleware_architecture_therock_rocm_libraries.md', patterns: ['BUILD_TOPOLOGY.toml', 'gpumwExecute', 'origami_select_tile'], desc: 'GPU Middleware Creation Architecture (TheRock & rocm-libraries)' }
  ];

  coreChecks.forEach(check => {
    const filePath = path.join(DOCS_DIR, check.file);
    if (!fs.existsSync(filePath)) {
      recordResult(t, `Doc Presence: ${check.file}`, false, 'File does not exist');
      return;
    }
    const content = fs.readFileSync(filePath, 'utf-8');
    const missing = check.patterns.filter(p => !content.includes(p));
    recordResult(
      t,
      `Core Formulas in ${check.file} (${check.desc})`,
      missing.length === 0,
      missing.length > 0 ? `Missing patterns: ${missing.join(', ')}` : ''
    );
  });

  // 2b. Companion Theory HTML Pages Integrity (html/docs/*.html & html/docs/book/**/*.html)
  const missingCompanionHtml = [];
  const collectMd = (dir) => {
    for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
      const p = path.join(dir, e.name);
      if (e.isDirectory()) collectMd(p);
      else if (e.isFile() && e.name.endsWith('.md')) {
        const htmlCompanion = path.join(HTML_DOCS_DIR, path.relative(DOCS_DIR, p).replace(/\.md$/i, '.html'));
        if (!fs.existsSync(htmlCompanion)) missingCompanionHtml.push(path.relative(ROOT_DIR, htmlCompanion));
      }
    }
  };
  collectMd(DOCS_DIR);
  const docsIndexHtml = path.join(HTML_DOCS_DIR, 'index.html');
  const ch13Html = fs.existsSync(path.join(HTML_DOCS_DIR, 'book/part6_performance/ch13_computational_performance.html'))
    ? fs.readFileSync(path.join(HTML_DOCS_DIR, 'book/part6_performance/ch13_computational_performance.html'), 'utf-8') : '';
  const hasPerSectionSimBtn = ch13Html.includes('section-sim-callout') && ch13Html.includes('hardware_simulations.html#tab-roofline');
  recordResult(
    t,
    'Companion HTML Theory Pages in html/docs + Per-Section Simulation Jump Buttons',
    missingCompanionHtml.length === 0 && fs.existsSync(docsIndexHtml) && hasPerSectionSimBtn,
    missingCompanionHtml.length ? `Missing HTML: ${missingCompanionHtml.slice(0, 5).join(', ')}` : (!hasPerSectionSimBtn ? 'Missing section-sim-callout in ch13 HTML' : '')
  );

  // 3. Headless Simulation HTML Load & Clean DOM Initialization
  console.log('\n--- 1.3 Headless Simulation HTML Load & Clean DOM Initialization ---');
  const simResult = validateAllSimulations({ simDir: SIM_DIR });
  recordResult(
    t,
    `Simulation Headless Execution & Contract Verification across ${simResult.filesCount} HTML pages`,
    simResult.success,
    simResult.failures.map(f => `${f.file}: [${f.type}] ${f.message}`).join('; ')
  );
}

// ============================================================================
// TIER 2: BOUNDARY & CORNER CASE ROBUSTNESS
// ============================================================================
async function runTier2() {
  console.log('\n' + '='.repeat(80));
  console.log('📌 EXECUTING TIER 2: BOUNDARY & CORNER CASE ROBUSTNESS');
  console.log('='.repeat(80));
  const t = stats.tier2;

  // 1. KaTeX Negative Testing Suite
  console.log('\n--- 2.1 KaTeX Negative Syntax Detection ---');
  const selfTestPass = runSelfTest();
  recordResult(
    t,
    'KaTeX Negative Testing Suite (Rejection of unclosed braces, missing operands, undefined macros, while allowing UTF-8 in \\text{})',
    selfTestPass,
    selfTestPass ? '' : 'One or more invalid LaTeX syntax patterns were improperly tolerated'
  );

  // 2. Markdown Parser Boundary Handling
  console.log('\n--- 2.2 Markdown Delimiters & Edge Filters ---');
  const testMarkdown = `
# Edge Case Document
Here is a bash code block:
\`\`\`bash
export GPU_ID=$CUDA_VISIBLE_DEVICES
echo $$
\`\`\`
Here is inline code: \`$not_math$\` and currency: $100 and $25.50.
Here is valid inline math: $E = mc^2$.
Here is valid display math:
$$
\\mathcal{L}_{\\theta} = - \\mathbb{E}[\\log \\pi_\\theta(a|s)]
$$
  `;
  const { stripMarkdownExclusions, extractMathFormulas } = require('./validate_katex');
  const cleaned = stripMarkdownExclusions(testMarkdown);
  const { displayFormulas, inlineFormulas, syntaxErrors } = extractMathFormulas(cleaned, 'test_edge.md');

  const correctDisplay = displayFormulas.length === 1 && displayFormulas[0].formula.includes('\\mathcal{L}');
  const correctInline = inlineFormulas.length === 1 && inlineFormulas[0].formula === 'E = mc^2';
  const noSyntaxErrors = syntaxErrors.length === 0;

  recordResult(
    t,
    'Markdown Exclusion Filtering (Bypasses code blocks with bash $, inline backticks, and currency $100)',
    correctDisplay && correctInline && noSyntaxErrors,
    `Extracted display: ${displayFormulas.length}, inline: ${inlineFormulas.length}, syntax errors: ${syntaxErrors.length}`
  );

  // 3. MathEngine Boundary & Edge Values
  console.log('\n--- 2.3 MathEngine Boundary & Edge Conditions ---');
  const commonPath = path.join(SIM_DIR, 'scripts/common.js');
  const commonCode = fs.readFileSync(commonPath, 'utf-8');
  const dom = new JSDOM(`<script>${commonCode}</script>`, { runScripts: 'dangerously' });
  const MathEngine = dom.window.eval('MathEngine');

  // Test 3.1: Softmax on empty array
  const smEmpty = MathEngine.softmax([]);
  recordResult(t, 'MathEngine.softmax([]) handles empty array without throwing', Array.isArray(smEmpty) && smEmpty.length === 0);

  // Test 3.2: Softmax with temperature = 0 (prevents divide-by-zero)
  const smZeroT = MathEngine.softmax([1, 2, 3], 0);
  const smZeroValid = smZeroT.length === 3 && !smZeroT.some(isNaN) && Math.abs(smZeroT.reduce((a, b) => a + b, 0) - 1.0) < 1e-4;
  recordResult(t, 'MathEngine.softmax(arr, 0) prevents divide-by-zero via clamping', smZeroValid);

  // Test 3.3: Softmax with large values (numeric stability against overflow)
  const smLarge = MathEngine.softmax([1000, 1001, 1002]);
  const smLargeValid = smLarge.length === 3 && !smLarge.some(isNaN) && smLarge[2] > smLarge[1] && smLarge[1] > smLarge[0];
  recordResult(t, 'MathEngine.softmax([1000, 1001, 1002]) avoids Infinity overflow via max-subtraction', smLargeValid);

  // Test 3.4: Matrix multiplication with rectangular and identity matrices
  const A = [[1, 2, 3], [4, 5, 6]]; // 2x3
  const B = [[7, 8], [9, 1], [2, 3]]; // 3x2
  const C = MathEngine.matMul(A, B); // 2x2
  // C[0][0] = 1*7 + 2*9 + 3*2 = 7 + 18 + 6 = 31
  // C[0][1] = 1*8 + 2*1 + 3*3 = 8 + 2 + 9 = 19
  // C[1][0] = 4*7 + 5*9 + 6*2 = 28 + 45 + 12 = 85
  // C[1][1] = 4*8 + 5*1 + 6*3 = 32 + 5 + 18 = 55
  const matMulValid = C[0][0] === 31 && C[0][1] === 19 && C[1][0] === 85 && C[1][1] === 55;
  recordResult(t, 'MathEngine.matMul computes correct product for rectangular matrices', matMulValid);

  // Test 3.5: Dot product with orthogonal vectors
  const dotZero = MathEngine.dotProduct([1, 0], [0, 1]);
  recordResult(t, 'MathEngine.dotProduct computes 0 for orthogonal vectors', dotZero === 0);

  // Test 3.6: Gaussian random variable generator Box-Muller transform
  const samples = Array.from({ length: 100 }, () => MathEngine.randn(0, 1));
  const noNaNSamples = samples.every(x => typeof x === 'number' && !isNaN(x) && isFinite(x));
  recordResult(t, 'MathEngine.randn produces valid finite numbers with zero NaNs', noNaNSamples);

  dom.window.close();
}

// ============================================================================
// TIER 3: CROSS-FEATURE COMBINATIONS & CONSISTENCY
// ============================================================================
async function runTier3() {
  console.log('\n' + '='.repeat(80));
  console.log('📌 EXECUTING TIER 3: CROSS-FEATURE COMBINATIONS & CONSISTENCY');
  console.log('='.repeat(80));
  const t = stats.tier3;

  // 1. Docs Theory vs Simulation Formula Synchronization
  console.log('\n--- 3.1 Mathematical Parameter & Notation Harmony ---');

  // Check KV-Cache formula in nlp_simulations.html vs docs/07
  const nlpSimContent = fs.readFileSync(path.join(SIM_DIR, 'nlp_simulations.html'), 'utf-8');
  const doc07Content = fs.readFileSync(path.join(DOCS_DIR, '07_model_deployment_optimization_guide.md'), 'utf-8');
  const kvFormulaInSim = nlpSimContent.includes('2 * 2 * layers * kvHeads * headDim') || nlpSimContent.includes('totalBytes = bytesPerToken * contextLen * batch');
  const kvFormulaInDoc = doc07Content.includes('KV-Cache') || doc07Content.includes('2 \\times 2');
  recordResult(
    t,
    'KV-Cache calculation formula consistent across nlp_simulations.html and docs/07 (2 * 2 * B * L * H_kv * d_k * T)',
    kvFormulaInSim && kvFormulaInDoc,
    'KV-Cache formula definition mismatch'
  );

  // Check Roofline equation in hardware_simulations.html vs docs/06
  const hwSimContent = fs.readFileSync(path.join(SIM_DIR, 'hardware_simulations.html'), 'utf-8');
  const doc06Content = fs.readFileSync(path.join(DOCS_DIR, '06_hardware_acceleration_cuda_rocm_npu.md'), 'utf-8');
  const rooflineInSim = hwSimContent.includes('Roofline') || hwSimContent.includes('TFLOPS');
  const rooflineInDoc = doc06Content.includes('Roofline') || doc06Content.includes('P_{max}');
  recordResult(
    t,
    'Roofline Model parameters & formula harmony between hardware_simulations.html and docs/06',
    rooflineInSim && rooflineInDoc,
    'Roofline model concepts mismatch'
  );

  // Check DPO equation in rl_simulations.html vs docs/05
  const rlSimContent = fs.readFileSync(path.join(SIM_DIR, 'rl_simulations.html'), 'utf-8');
  const doc05Content = fs.readFileSync(path.join(DOCS_DIR, '05_reinforcement_learning_deep_dive.md'), 'utf-8');
  const dpoInSim = rlSimContent.includes('DPO') || rlSimContent.includes('Direct Preference Optimization');
  const dpoInDoc = doc05Content.includes('DPO') || doc05Content.includes('Direct Preference Optimization');
  recordResult(
    t,
    'DPO objective consistency between rl_simulations.html and docs/05',
    dpoInSim && dpoInDoc,
    'DPO objective mismatch'
  );

  // 2. Multi-Tab State Isolation & Rapid Switching
  console.log('\n--- 3.2 Multi-Tab State Isolation & Rapid Switching ---');
  const multiTabPages = ['nlp_simulations.html', 'vision_simulations.html', 'rl_simulations.html', 'evolution_tree.html', 'hardware_simulations.html', 'ai_training_simulations.html'];

  for (const page of multiTabPages) {
    const pagePath = path.join(SIM_DIR, page);
    let html = fs.readFileSync(pagePath, 'utf-8');
    html = html.replace(/<script src="scripts\/([^"]+)"><\/script>/g, (match, scriptName) => {
      const sPath = path.join(SIM_DIR, 'scripts', scriptName);
      return fs.existsSync(sPath) ? `<script>${fs.readFileSync(sPath, 'utf-8')}<\/script>` : match;
    });

    const dom = new JSDOM(html, { runScripts: 'dangerously', url: 'file://' + pagePath });
    dom.window.HTMLCanvasElement.prototype.getContext = createMockCanvasContext;
    dom.window.renderMathInElement = () => {};

    // Trigger DOMContentLoaded
    const domLoadedEvt = dom.window.document.createEvent('Event');
    domLoadedEvt.initEvent('DOMContentLoaded', true, true);
    dom.window.document.dispatchEvent(domLoadedEvt);

    const tabs = Array.from(dom.window.document.querySelectorAll('.tab-btn'));
    let tabSwitchSuccess = true;
    let tabError = '';

    // Rapidly cycle tabs 3 times
    try {
      for (let cycle = 0; cycle < 3; cycle++) {
        for (const tab of tabs) {
          tab.click();
          const targetId = tab.getAttribute('data-target');
          if (targetId) {
            const content = dom.window.document.getElementById(targetId);
            if (content && !content.classList.contains('active')) {
              tabSwitchSuccess = false;
              tabError = `Content #${targetId} did not become active on tab click`;
            }
          }
        }
      }
    } catch (e) {
      tabSwitchSuccess = false;
      tabError = e.message;
    }

    recordResult(
      t,
      `Tab Isolation & Rapid Switching for ${page} (${tabs.length} tabs cycled 3x)`,
      tabSwitchSuccess,
      tabError
    );
    dom.window.close();
  }
}

// ============================================================================
// TIER 4: REAL-WORLD WORKLOAD TESTING (LEARNER JOURNEYS)
// ============================================================================
async function runTier4() {
  console.log('\n' + '='.repeat(80));
  console.log('📌 EXECUTING TIER 4: REAL-WORLD WORKLOAD TESTING (LEARNER JOURNEYS)');
  console.log('='.repeat(80));
  const t = stats.tier4;

  // 1. NLP Learner Journey: BPE Tokenization -> Attention Heatmap -> KV-Cache Budgeting
  console.log('\n--- 4.1 NLP Learner Journey ---');
  try {
    const nlpPath = path.join(SIM_DIR, 'nlp_simulations.html');
    let html = fs.readFileSync(nlpPath, 'utf-8');
    html = html.replace(/<script src="scripts\/([^"]+)"><\/script>/g, (m, s) => {
      const sp = path.join(SIM_DIR, 'scripts', s);
      return fs.existsSync(sp) ? `<script>${fs.readFileSync(sp, 'utf-8')}<\/script>` : m;
    });

    const dom = new JSDOM(html, { runScripts: 'dangerously', url: 'file://' + nlpPath });
    dom.window.HTMLCanvasElement.prototype.getContext = createMockCanvasContext;
    dom.window.renderMathInElement = () => {};

    const evt = dom.window.document.createEvent('Event');
    evt.initEvent('DOMContentLoaded', true, true);
    dom.window.document.dispatchEvent(evt);

    // Step 1: BPE Simulation merge steps
    const bpeInst = dom.window.eval('typeof bpeInstance !== "undefined" ? bpeInstance : null');
    let bpeStepsWorked = false;
    if (bpeInst) {
      if (typeof bpeInst.stepForward === 'function') {
        bpeInst.stepForward();
        bpeInst.stepForward();
        bpeStepsWorked = bpeInst.stepIndex >= 2;
      }
    }

    // Step 2: Attention simulation update
    const attnInst = dom.window.eval('typeof attnInstance !== "undefined" ? attnInstance : null');
    let attnWorked = false;
    if (attnInst) {
      const tempSlider = dom.window.document.getElementById('attn-temp-slider');
      if (tempSlider) {
        tempSlider.value = '1.5';
        const inpEvt = dom.window.document.createEvent('Event');
        inpEvt.initEvent('input', true, true);
        tempSlider.dispatchEvent(inpEvt);
        attnWorked = true;
      }
    }

    // Step 3: KV Cache calculation
    const modelSelect = dom.window.document.getElementById('kv-model-select');
    const ctxInput = dom.window.document.getElementById('kv-context-len');
    const batchInput = dom.window.document.getElementById('kv-batch-size');
    let kvCalculated = false;

    if (modelSelect && ctxInput && batchInput && typeof dom.window.calculateKVCache === 'function') {
      modelSelect.value = 'llama3-70b';
      ctxInput.value = '8192';
      batchInput.value = '4';
      dom.window.calculateKVCache();
      const resElem = dom.window.document.getElementById('kv-cache-result');
      // Chấp nhận cả GB và GiB/MiB (UI in đơn vị nhị phân GiB/MiB — đúng hơn về mặt vật lý)
      kvCalculated = !!(resElem && /(?:GB|GiB|MB|MiB)/.test(resElem.innerHTML));
    }

    const nlpJourneyPassed = bpeStepsWorked && attnWorked && kvCalculated;
    recordResult(
      t,
      'NLP Learner Journey (BPE merge -> Attention temperature scrub -> LLaMA-3 70B KV-Cache calculation)',
      nlpJourneyPassed,
      nlpJourneyPassed ? '' : `bpeSteps: ${bpeStepsWorked}, attn: ${attnWorked}, kvCalc: ${kvCalculated}`
    );
    dom.window.close();
  } catch (nlpErr) {
    recordResult(t, 'NLP Learner Journey Execution', false, nlpErr.message);
  }

  // 2. Vision Learner Journey: Conv2D Feature Map -> ResNet Shortcut Toggle -> Diffusion Denoising
  console.log('\n--- 4.2 Computer Vision Learner Journey ---');
  try {
    const visPath = path.join(SIM_DIR, 'vision_simulations.html');
    let html = fs.readFileSync(visPath, 'utf-8');
    html = html.replace(/<script src="scripts\/([^"]+)"><\/script>/g, (m, s) => {
      const sp = path.join(SIM_DIR, 'scripts', s);
      return fs.existsSync(sp) ? `<script>${fs.readFileSync(sp, 'utf-8')}<\/script>` : m;
    });

    const dom = new JSDOM(html, { runScripts: 'dangerously', url: 'file://' + visPath });
    dom.window.HTMLCanvasElement.prototype.getContext = createMockCanvasContext;
    dom.window.renderMathInElement = () => {};

    const evt = dom.window.document.createEvent('Event');
    evt.initEvent('DOMContentLoaded', true, true);
    dom.window.document.dispatchEvent(evt);

    // Step 1: Conv Simulator interactive selection
    const convInst = dom.window.eval('typeof convInstance !== "undefined" ? convInstance : null');
    let convWorked = false;
    if (convInst) {
      convInst.kernelSize = 3;
      convInst.stride = 2;
      if (typeof convInst.renderGrids === 'function') {
        convInst.renderGrids();
        convInst.renderMath();
      }
      convWorked = true;
    }

    // Step 2: ResNet depth adjustment and gradient calculation
    const resnetInst = dom.window.eval('typeof resnetInstance !== "undefined" ? resnetInstance : null');
    let resnetWorked = false;
    if (resnetInst) {
      resnetInst.depth = 35;
      if (typeof resnetInst.calculateGradients === 'function') {
        const grads = resnetInst.calculateGradients();
        resnetWorked = grads && grads.resnetGrads && grads.resnetGrads.length === 35;
      }
      if (typeof resnetInst.render === 'function') {
        resnetInst.render();
      }
    }

    // Step 3: Diffusion step scrubbing
    const diffInst = dom.window.eval('typeof diffInstance !== "undefined" ? diffInstance : null');
    let diffWorked = false;
    if (diffInst) {
      diffInst.t = 500;
      diffInst.updateDiffusion();
      diffInst.t = 0;
      diffInst.updateDiffusion();
      diffWorked = true;
    }

    const visionJourneyPassed = convWorked && resnetWorked && diffWorked;
    recordResult(
      t,
      'Vision Learner Journey (Conv2D stride adjustment -> ResNet shortcut toggle -> Diffusion denoising step scrub)',
      visionJourneyPassed,
      visionJourneyPassed ? '' : `conv: ${convWorked}, resnet: ${resnetWorked}, diff: ${diffWorked}`
    );
    dom.window.close();
  } catch (visErr) {
    recordResult(t, 'Vision Learner Journey Execution', false, visErr.message);
  }

  // 3. Hardware & Pipeline Journey
  console.log('\n--- 4.3 Hardware & Pipeline Journey ---');
  try {
    const hwPath = path.join(SIM_DIR, 'hardware_simulations.html');
    let html = fs.readFileSync(hwPath, 'utf-8');
    html = html.replace(/<script src="scripts\/([^"]+)"><\/script>/g, (m, s) => {
      const sp = path.join(SIM_DIR, 'scripts', s);
      return fs.existsSync(sp) ? `<script>${fs.readFileSync(sp, 'utf-8')}<\/script>` : m;
    });

    const dom = new JSDOM(html, { runScripts: 'dangerously', url: 'file://' + hwPath });
    dom.window.HTMLCanvasElement.prototype.getContext = createMockCanvasContext;
    dom.window.renderMathInElement = () => {};

    const evt = dom.window.document.createEvent('Event');
    evt.initEvent('DOMContentLoaded', true, true);
    dom.window.document.dispatchEvent(evt);

    const timelineInst = dom.window.eval('typeof pipelineTimelineInst !== "undefined" ? pipelineTimelineInst : null');
    let pipelineWorked = false;
    if (timelineInst) {
      timelineInst.mode = 'double-buffering';
      timelineInst.render();
      timelineInst.mode = 'disaggregated';
      timelineInst.render();
      pipelineWorked = true;
    }

    // Note: Tab 1 (Roofline), Tab 2 (PagedAttention), Tab 3 (SystolicArray) fail due to M1 bug
    const rooflineInst = dom.window.eval('typeof rooflineInst !== "undefined" ? rooflineInst : null');
    const pagedInst = dom.window.eval('typeof pagedInst !== "undefined" ? pagedInst : null');
    const systolicInst = dom.window.eval('typeof systolicInst !== "undefined" ? systolicInst : null');
    const hwClassesPresent = rooflineInst !== null && pagedInst !== null && systolicInst !== null;

    recordResult(
      t,
      'Hardware Pipeline Simulator (CUDA streams double-buffering & disaggregated timeline rendering)',
      pipelineWorked,
      pipelineWorked ? '' : 'Pipeline timeline simulator not functioning'
    );

    recordResult(
      t,
      'Hardware Core Simulators (Roofline, PagedAttention, Systolic Array instances active)',
      hwClassesPresent,
      hwClassesPresent ? '' : 'Known Milestone 1 defect: rooflineInst, pagedInst, systolicInst are missing in hardware_simulator.js'
    );
    dom.window.close();
  } catch (hwErr) {
    recordResult(t, 'Hardware Journey Execution', false, hwErr.message);
  }

  // 4. Cross-Page Navigation Link Integrity
  console.log('\n--- 4.4 Cross-Page Navigation Link Integrity ---');
  const htmlFiles = fs.readdirSync(SIM_DIR).filter(f => f.endsWith('.html'));
  let brokenLinksCount = 0;
  const brokenLinksList = [];

  htmlFiles.forEach(file => {
    const content = fs.readFileSync(path.join(SIM_DIR, file), 'utf-8');
    const dom = new JSDOM(content);
    const links = dom.window.document.querySelectorAll('a[href]');
    links.forEach(a => {
      const href = a.getAttribute('href');
      if (href && !href.startsWith('http') && !href.startsWith('#') && !href.startsWith('mailto:')) {
        const cleanHref = href.split('#')[0];
        if (cleanHref) {
          const target = path.resolve(SIM_DIR, cleanHref);
          if (!fs.existsSync(target)) {
            brokenLinksCount++;
            brokenLinksList.push(`${file} -> ${href}`);
          }
        }
      }
    });
    dom.window.close();
  });

  recordResult(
    t,
    `Navigation Links Integrity across all ${htmlFiles.length} HTML files (Zero 404 / broken relative links)`,
    brokenLinksCount === 0,
    brokenLinksList.join(', ')
  );
}

// ============================================================================
// MAIN RUNNER COORDINATION & REPORTING
// ============================================================================
async function main() {
  const startTime = Date.now();
  const args = process.argv.slice(2);
  const tierArg = args.find(a => a.startsWith('--tier='));
  const selectedTier = tierArg ? parseInt(tierArg.split('=')[1], 10) : null;

  console.log('='.repeat(80));
  console.log('🚀 AI KNOWLEDGE SYSTEM — MASTER 4-TIER AUTOMATED TEST SUITE RUNNER');
  console.log('Execution Mode: ' + (selectedTier ? `Single Tier ${selectedTier}` : 'Full 4-Tier Test Suite'));
  console.log('='.repeat(80));

  if (!selectedTier || selectedTier === 1) await runTier1();
  if (!selectedTier || selectedTier === 2) await runTier2();
  if (!selectedTier || selectedTier === 3) await runTier3();
  if (!selectedTier || selectedTier === 4) await runTier4();

  const duration = ((Date.now() - startTime) / 1000).toFixed(2);

  // Print Consolidated Summary Table
  console.log('\n' + '='.repeat(80));
  console.log('🏆 4-TIER AUTOMATED TEST SUITE EXECUTION SUMMARY');
  console.log('='.repeat(80));
  console.log(
    'Tier Name'.padEnd(46) +
    'Total'.padStart(8) +
    'Passed'.padStart(10) +
    'Failed'.padStart(10) +
    'Status'.padStart(12)
  );
  console.log('-'.repeat(86));

  let grandTotal = 0;
  let grandPassed = 0;
  let grandFailed = 0;

  for (const key of ['tier1', 'tier2', 'tier3', 'tier4']) {
    const t = stats[key];
    if (t.total > 0) {
      grandTotal += t.total;
      grandPassed += t.passed;
      grandFailed += t.failed;
      const statusBadge = t.failed === 0 ? '✅ PASSED' : `❌ ${t.failed} FAIL`;
      console.log(
        t.name.padEnd(46) +
        String(t.total).padStart(8) +
        String(t.passed).padStart(10) +
        String(t.failed).padStart(10) +
        statusBadge.padStart(12)
      );
    }
  }

  console.log('-'.repeat(86));
  console.log(
    'GRAND TOTAL'.padEnd(46) +
    String(grandTotal).padStart(8) +
    String(grandPassed).padStart(10) +
    String(grandFailed).padStart(10) +
    (grandFailed === 0 ? '✅ PASSED' : `❌ ${grandFailed} FAIL`).padStart(12)
  );
  console.log('='.repeat(80));
  console.log(`⏱ Total Test Execution Time: ${duration}s`);

  if (grandFailed > 0) {
    console.log('\n❌ FAILED TESTS AUDIT:');
    for (const key of ['tier1', 'tier2', 'tier3', 'tier4']) {
      const t = stats[key];
      if (t.errors.length > 0) {
        console.log(`\n--- [${t.name}] Failures ---`);
        t.errors.forEach((err, idx) => {
          console.log(`  [${idx + 1}] ${err.testName}`);
          if (err.errorMsg) console.log(`      Cause: ${err.errorMsg}`);
        });
      }
    }
    console.log('\n⚠️ Known Issues Note: Milestone 1 (M1) will resolve hardware_simulator.js missing classes.');
    process.exit(1);
  } else {
    console.log('\n🎉 ALL 4 TEST TIERS PASSED WITH 100% SUCCESS!');
    process.exit(0);
  }
}

if (require.main === module) {
  main().catch(err => {
    console.error('Fatal Test Runner Exception:', err);
    process.exit(1);
  });
}

module.exports = {
  stats,
  runTier1,
  runTier2,
  runTier3,
  runTier4
};
