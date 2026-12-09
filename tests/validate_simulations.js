#!/usr/bin/env node
/**
 * Automated Headless Simulation Validator for HTML/JS Simulation Suite
 * Validates zero JavaScript console errors, clean initialization, and interactive stability.
 * 
 * Part of AI Knowledge System E2E Automated Testing Infrastructure.
 */

const fs = require('fs');
const path = require('path');

// Resolve JSDOM module with fallback to system/tmp node_modules
function loadJSDOM() {
  try {
    return require('jsdom');
  } catch (err1) {
    try {
      return require('/tmp/katex-test/node_modules/jsdom');
    } catch (err2) {
      console.error('❌ Error: Could not resolve "jsdom" module in standard node_modules or /tmp/katex-test/node_modules.');
      process.exit(1);
    }
  }
}

const { JSDOM, VirtualConsole } = loadJSDOM();
const DEFAULT_SIM_DIR = path.resolve(__dirname, '../simulations');

/**
 * Complete Mock for HTML5 2D Canvas Context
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

/**
 * Expected global instances per interface contracts in PROJECT.md
 * Supports both full and shorthand variable names
 */
const EXPECTED_GLOBALS = {
  'hardware_simulations.html': [
    ['rooflineInst', 'rooflineInstance'],
    ['pagedInst', 'pagedInstance'],
    ['systolicInst', 'systolicInstance'],
    ['timelineInst', 'pipelineTimelineInst', 'pipelineTimelineInstance'],
    ['rocmHipInst'],
    ['middlewareSimInst'],
    ['modelGpuMapInst']
  ],
  'ai_training_simulations.html': [
    ['visionTrainInst'],
    ['smallLlmInst'],
    ['peftSimInst'],
    ['aiTrainInst']
  ],
  'nlp_simulations.html': [
    ['bpeInst', 'bpeInstance'],
    ['attnInst', 'attnInstance']
  ],
  'vision_simulations.html': [
    ['convInst', 'convInstance'],
    ['resnetInst', 'resnetInstance'],
    ['diffInst', 'diffInstance']
  ],
  'rl_simulations.html': [
    ['gridInst', 'gwInstance', 'gridInstance'],
    ['actionFlowInst'],
    ['wamSimInst'],
    ['vlaRlInst']
  ],
  'foundations_simulations.html': [
    ['foundationsInst'],
    ['lsInst', 'lsInstance'],
    ['softmaxInst', 'softmaxInstance'],
    ['actInst', 'actInstance'],
    ['xorInst', 'xorInstance'],
    ['initInst', 'initInstance'],
    ['bvInst', 'bvInstance']
  ],
  'math_simulations.html': [
    ['mathInst', 'mathInstance'],
    ['eigenInst', 'eigenInstance'],
    ['infoInst', 'infoInstance'],
    ['gpInst', 'gpInstance'],
    ['hpoInst', 'hpoInstance'],
    ['ganInst', 'ganInstance'],
    ['mfInst', 'mfInstance']
  ],
  'metrics_simulations.html': [
    ['metricsInst', 'metricsInstance'],
    ['confusionInst', 'confusionInstance'],
    ['ciInst', 'ciInstance'],
    ['retrievalInst', 'retrievalInstance'],
    ['latencyInst', 'latencyInstance'],
    ['driftInst', 'driftInstance']
  ],
  'llm_engineering_simulations.html': [
    ['llmEngInst', 'llmEngInstance'],
    ['quantInst', 'quantInstance'],
    ['kvInst', 'kvInstance'],
    ['sampleInst', 'sampleInstance'],
    ['constrainInst', 'constrainInstance'],
    ['ragInst', 'ragInstance'],
    ['agentInst', 'agentInstance']
  ],
  'sequence_simulations.html': [
    ['sequenceInst', 'sequenceInstance'],
    ['rnnInst', 'rnnInstance'],
    ['lstmInst', 'lstmInstance'],
    ['pplInst', 'pplInstance'],
    ['w2vInst', 'w2vInstance'],
    ['seq2seqInst', 'seq2seqInstance']
  ],
  'detection_simulations.html': [
    ['detectionInst', 'detectionInstance'],
    ['iouInst', 'iouInstance'],
    ['anchorInst', 'anchorInstance'],
    ['focalInst', 'focalInstance']
  ]
};

/**
 * Validate a single simulation HTML file in JSDOM
 */
function validateSimulationHtml(htmlFile, options = {}) {
  const simDir = options.simDir || DEFAULT_SIM_DIR;
  const filePath = path.join(simDir, htmlFile);
  let html = fs.readFileSync(filePath, 'utf-8');

  // Inline local scripts to ensure execution in the same JSDOM realm
  html = html.replace(/<script src="scripts\/([^"]+)"><\/script>/g, (match, scriptName) => {
    const sPath = path.join(simDir, 'scripts', scriptName);
    if (fs.existsSync(sPath)) {
      return `<script>\n// --- INLINED: ${scriptName} ---\n${fs.readFileSync(sPath, 'utf-8')}\n</script>`;
    }
    return match;
  });

  const errors = [];
  const warnings = [];

  const virtualConsole = new VirtualConsole();
  virtualConsole.on('error', (...args) => {
    errors.push({ type: 'console.error', message: args.join(' ') });
  });
  virtualConsole.on('warn', (...args) => {
    warnings.push({ type: 'console.warn', message: args.join(' ') });
  });
  virtualConsole.on('jsdomError', (err) => {
    errors.push({ type: 'jsdomError', message: err.message, stack: err.stack });
  });

  let dom;
  try {
    dom = new JSDOM(html, {
      runScripts: 'dangerously',
      virtualConsole,
      url: 'file://' + filePath,
      pretendToBeVisual: true
    });
  } catch (initErr) {
    return {
      file: htmlFile,
      tabsCount: 0,
      buttonsCount: 0,
      selectsCount: 0,
      inputsCount: 0,
      errors: [{ type: 'JSDOM_INIT_ERROR', message: initErr.message }],
      warnings
    };
  }

  const { window } = dom;
  const { document } = window;

  // Mock global KaTeX and auto-render if CDN not reached
  window.katex = {
    render: () => {},
    renderToString: (f) => `<span class="katex">${f}</span>`
  };
  window.renderMathInElement = () => {};

  // Mock Canvas 2D contexts on prototype and individual elements
  window.HTMLCanvasElement.prototype.getContext = createMockCanvasContext;
  const canvases = document.querySelectorAll('canvas');
  canvases.forEach(canvas => {
    canvas.getContext = createMockCanvasContext;
    if (canvas.parentElement) {
      canvas.parentElement.clientWidth = 800;
      canvas.parentElement.clientHeight = 400;
    }
    canvas.width = 800;
    canvas.height = 400;
  });

  // 1. Dispatch DOMContentLoaded
  try {
    const domLoadedEvt = document.createEvent('Event');
    domLoadedEvt.initEvent('DOMContentLoaded', true, true);
    document.dispatchEvent(domLoadedEvt);
  } catch (domErr) {
    errors.push({ type: 'DOMContentLoaded_ERROR', message: domErr.message });
  }

  // 2. Test interactive Tab buttons
  const tabButtons = Array.from(document.querySelectorAll('.tab-btn'));
  tabButtons.forEach(btn => {
    try {
      btn.click();
    } catch (e) {
      errors.push({ type: 'TAB_CLICK_EXCEPTION', message: `Tab [${btn.textContent.trim()}]: ${e.message}` });
    }
  });

  // 3. Test interactive action buttons (both standard and onclick)
  const buttons = Array.from(document.querySelectorAll('button'));
  buttons.forEach(btn => {
    try {
      btn.click();
    } catch (e) {
      errors.push({ type: 'BUTTON_CLICK_EXCEPTION', message: `Button [${btn.textContent.trim() || btn.id}]: ${e.message}` });
    }
  });

  // 4. Test dropdown selects (dispatch change with each option value)
  const selects = Array.from(document.querySelectorAll('select'));
  selects.forEach(sel => {
    try {
      const options = Array.from(sel.querySelectorAll('option'));
      if (options.length > 0) {
        options.forEach(opt => {
          sel.value = opt.value;
          const changeEvt = document.createEvent('Event');
          changeEvt.initEvent('change', true, true);
          sel.dispatchEvent(changeEvt);
        });
      } else {
        const changeEvt = document.createEvent('Event');
        changeEvt.initEvent('change', true, true);
        sel.dispatchEvent(changeEvt);
      }
    } catch (e) {
      errors.push({ type: 'SELECT_CHANGE_EXCEPTION', message: `Select [#${sel.id}]: ${e.message}` });
    }
  });

  // 5. Test range/number/text inputs (min, max, step, input & change events)
  const inputs = Array.from(document.querySelectorAll('input'));
  inputs.forEach(inp => {
    try {
      const inputEvt = document.createEvent('Event');
      inputEvt.initEvent('input', true, true);
      inp.dispatchEvent(inputEvt);

      const changeEvt = document.createEvent('Event');
      changeEvt.initEvent('change', true, true);
      inp.dispatchEvent(changeEvt);

      // Boundary tests for range / number inputs
      if (inp.type === 'range' || inp.type === 'number') {
        const minVal = inp.min !== '' ? inp.min : '0';
        const maxVal = inp.max !== '' ? inp.max : '100';
        inp.value = minVal;
        inp.dispatchEvent(inputEvt);
        inp.value = maxVal;
        inp.dispatchEvent(inputEvt);
      }
    } catch (e) {
      errors.push({ type: 'INPUT_EVENT_EXCEPTION', message: `Input [#${inp.id}]: ${e.message}` });
    }
  });

  // 6. Check global instances contract if specified in PROJECT.md
  const expectedGroups = EXPECTED_GLOBALS[htmlFile];
  if (expectedGroups) {
    expectedGroups.forEach(candidates => {
      const names = Array.isArray(candidates) ? candidates : [candidates];
      const found = names.some(name => {
        try {
          return dom.window.eval(`typeof ${name} !== "undefined" && ${name} !== null`);
        } catch (e) {
          return false;
        }
      });
      if (!found) {
        errors.push({
          type: 'MISSING_CONTRACT_INSTANCE',
          message: `Expected contract instance (${names.join(' or ')}) was not initialized on window in ${htmlFile}.`
        });
      }
    });
  }

  // Cleanup JSDOM window resources to terminate pending timers & prevent event loop hanging
  try {
    window.close();
  } catch (closeErr) {
    // Ignore close errors
  }

  return {
    file: htmlFile,
    tabsCount: tabButtons.length,
    buttonsCount: buttons.length,
    selectsCount: selects.length,
    inputsCount: inputs.length,
    errors,
    warnings
  };
}

/**
 * Validate all simulations in target directory
 */
function validateAllSimulations(options = {}) {
  const simDir = options.simDir || DEFAULT_SIM_DIR;

  console.log('='.repeat(78));
  console.log('🌐 AI KNOWLEDGE SYSTEM — AUTOMATED HEADLESS SIMULATION VALIDATOR');
  console.log('Target directory:', simDir);
  console.log('='.repeat(78));

  if (!fs.existsSync(simDir)) {
    console.error(`❌ Directory not found: ${simDir}`);
    return { success: false, totalErrors: 1, filesCount: 0 };
  }

  const htmlFiles = fs.readdirSync(simDir).filter(f => f.endsWith('.html')).sort();
  let totalErrors = 0;
  const fileReports = [];
  const failureLog = [];

  for (const f of htmlFiles) {
    const res = validateSimulationHtml(f, { simDir });
    const isPassed = res.errors.length === 0;
    const status = isPassed ? '✅ PASSED' : `❌ ${res.errors.length} ERRORS`;

    console.log(
      `[${status}] ${f.padEnd(28)} | Tabs: ${String(res.tabsCount).padStart(2)} | ` +
      `Btns: ${String(res.buttonsCount).padStart(2)} | ` +
      `Selects: ${String(res.selectsCount).padStart(2)} | ` +
      `Inputs: ${String(res.inputsCount).padStart(2)}`
    );

    if (res.errors.length > 0) {
      totalErrors += res.errors.length;
      res.errors.forEach(e => {
        failureLog.push({ file: f, ...e });
        console.log(`   🚨 [${e.type}] ${e.message}`);
      });
    }

    fileReports.push(res);
  }

  console.log('='.repeat(78));
  console.log(`📊 SUMMARY: ${htmlFiles.length} HTML simulation pages tested.`);
  console.log(`   • Total Console / Runtime Errors: ${totalErrors}`);
  console.log('='.repeat(78));

  if (totalErrors > 0) {
    console.log('\n❌ DETAILED FAILURE AUDIT:');
    failureLog.forEach((item, idx) => {
      console.log(`\n[Failure #${idx + 1}] File: ${item.file} | Type: ${item.type}`);
      console.log(`  Message: ${item.message}`);
      if (item.stack) {
        console.log(`  Stack:   ${item.stack.split('\n').slice(0, 3).join('\n           ')}`);
      }
    });
    return {
      success: false,
      filesCount: htmlFiles.length,
      totalErrors,
      failures: failureLog,
      fileReports
    };
  }

  console.log('\n🎉 ALL SIMULATIONS PASSED INITIALIZATION & INTERACTION WITH ZERO CONSOLE ERRORS!');
  return {
    success: true,
    filesCount: htmlFiles.length,
    totalErrors: 0,
    failures: [],
    fileReports
  };
}

// CLI Execution entry point
if (require.main === module) {
  const args = process.argv.slice(2);
  let simDir = DEFAULT_SIM_DIR;

  args.forEach(arg => {
    if (arg.startsWith('--dir=')) {
      simDir = path.resolve(arg.split('=')[1]);
    }
  });

  const result = validateAllSimulations({ simDir });
  process.exit(result.success ? 0 : 1);
}

module.exports = {
  createMockCanvasContext,
  validateSimulationHtml,
  validateAllSimulations,
  EXPECTED_GLOBALS
};
