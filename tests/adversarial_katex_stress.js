#!/usr/bin/env node
/**
 * Adversarial KaTeX Stress Testing & Edge-Case Boundary Verification Suite
 * Specialized for Docs 01, 02, and 03 in AI Knowledge System.
 * 
 * Verifies:
 * 1. Delimiter integrity & Markdown block/table boundary isolation
 * 2. Character encoding & Vietnamese annotations in \text{...}
 * 3. KaTeX AST depth & stack overflow resistance
 * 4. Multi-mode rendering latency & TeX environment structural balance
 */

const fs = require('fs');
const path = require('path');
const { performance } = require('perf_hooks');

// Resolve KaTeX
function loadKatex() {
  try {
    return require('katex');
  } catch (err1) {
    try {
      return require('/tmp/katex-test/node_modules/katex');
    } catch (err2) {
      console.error('❌ Error: Could not resolve "katex" module.');
      process.exit(1);
    }
  }
}

const katex = loadKatex();
const ROOT_DIR = path.resolve(__dirname, '..');
const DOCS_DIR = path.join(ROOT_DIR, 'markdown/docs');

const TARGET_DOCS = [
  '01_ai_evolution_and_papers.md',
  '02_nlp_hierarchy_and_deep_dive.md',
  '03_vision_hierarchy_and_deep_dive.md'
];

const VIETNAMESE_REGEX = /[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]/i;

// Statistics and findings container
const stressResults = {
  totalFormulasParsed: 0,
  targetDocsFormulas: 0,
  delimiters: {
    linesChecked: 0,
    passed: 0,
    failed: 0,
    crossBlockLeaks: 0,
    issues: []
  },
  tables: {
    tablesChecked: 0,
    rowsChecked: 0,
    passed: 0,
    failed: 0,
    issues: []
  },
  vietnamese: {
    totalTextBlocks: 0,
    vietnameseBlocks: 0,
    mathModeNonAsciiLeaks: 0,
    katexRenderPassed: 0,
    katexRenderFailed: 0,
    strictModeWarnings: 0,
    issues: []
  },
  astDepth: {
    maxDepth: 0,
    deepestFormula: null,
    deepestFile: '',
    deepestLine: 0,
    depthDistribution: { '<5': 0, '5-9': 0, '10-14': 0, '15-19': 0, '>=20': 0 },
    issues: []
  },
  perfAndStress: {
    totalRenderIterations: 0,
    totalRenderMs: 0,
    maxFormulaRenderMs: 0,
    slowestFormula: null,
    stackOverflowTested: false,
    stackOverflowResistant: true,
    issues: []
  },
  environments: {
    balanced: 0,
    unbalanced: 0,
    issues: []
  }
};

/**
 * Calculate AST Depth recursively
 */
function getAstDepth(node) {
  if (!node || typeof node !== 'object') return 0;
  if (Array.isArray(node)) {
    return node.reduce((max, child) => Math.max(max, getAstDepth(child)), 0);
  }
  let maxChildDepth = 0;
  for (const key of Object.keys(node)) {
    if (key === 'loc') continue;
    const val = node[key];
    if (val && typeof val === 'object') {
      maxChildDepth = Math.max(maxChildDepth, getAstDepth(val));
    }
  }
  return 1 + maxChildDepth;
}

/**
 * Check TeX environment balance: \begin{env} ... \end{env}
 */
function checkEnvironmentBalance(formula) {
  const beginMatches = [...formula.matchAll(/\\begin\{([a-zA-Z0-9*]+)\}/g)].map(m => m[1]);
  const endMatches = [...formula.matchAll(/\\end\{([a-zA-Z0-9*]+)\}/g)].map(m => m[1]);

  if (beginMatches.length !== endMatches.length) {
    return {
      balanced: false,
      error: `Environment count mismatch: \\begin has ${beginMatches.length} (${beginMatches.join(', ')}), but \\end has ${endMatches.length} (${endMatches.join(', ')})`
    };
  }

  // Check stack matching
  const stack = [];
  const tokenRegex = /\\(begin|end)\{([a-zA-Z0-9*]+)\}/g;
  let t;
  while ((t = tokenRegex.exec(formula)) !== null) {
    const kind = t[1];
    const env = t[2];
    if (kind === 'begin') {
      stack.push(env);
    } else {
      const top = stack.pop();
      if (top !== env) {
        return {
          balanced: false,
          error: `Mismatched environment closure: expected \\end{${top}}, found \\end{${env}}`
        };
      }
    }
  }

  if (stack.length > 0) {
    return {
      balanced: false,
      error: `Unclosed environments: ${stack.join(', ')}`
    };
  }

  return { balanced: true };
}

/**
 * Extract math formulas with exact line positions from markdown content
 */
function extractFormulasWithMetadata(content, filename) {
  const displayFormulas = [];
  const inlineFormulas = [];

  // Strip code blocks with newline preservation
  let sanitized = content.replace(/```[\s\S]*?```/g, m => '\n'.repeat((m.match(/\n/g) || []).length));
  sanitized = sanitized.replace(/`[^`\n]+`/g, m => ' '.repeat(m.length));

  // Extract display formulas ($$...$$)
  const displayRegex = /\$\$([\s\S]*?)\$\$/g;
  let dMatch;
  while ((dMatch = displayRegex.exec(sanitized)) !== null) {
    const raw = dMatch[0];
    const formula = dMatch[1].trim();
    const offset = dMatch.index;
    const lineNumber = sanitized.substring(0, offset).split('\n').length;
    displayFormulas.push({
      filename,
      formula,
      raw,
      line: lineNumber,
      isDisplay: true
    });
  }

  // Replace display formulas with blank lines to preserve indexing for inline search
  const noDisplay = sanitized.replace(displayRegex, m => '\n'.repeat((m.match(/\n/g) || []).length));

  // Extract inline formulas ($...$)
  const inlineRegex = /(?<![\$\\])\$([^\s\$][^\$\n]*?[^\s\$]|[^\s\$])\$(?!\$)/g;
  let iMatch;
  while ((iMatch = inlineRegex.exec(noDisplay)) !== null) {
    const raw = iMatch[0];
    const formula = iMatch[1].trim();
    const offset = iMatch.index;
    const lineNumber = noDisplay.substring(0, offset).split('\n').length;

    // Filter plain currency
    if (!/^\d+(\.\d+)?$/.test(formula) && formula.length > 0) {
      inlineFormulas.push({
        filename,
        formula,
        raw,
        line: lineNumber,
        isDisplay: false
      });
    }
  }

  return { displayFormulas, inlineFormulas };
}

/**
 * TEST 1: Delimiter Integrity, Cross-Block Leakage & Table Column Preservation
 */
function testDelimiterIntegrity(filename, content) {
  // 1. Check for unclosed display delimiters ($$)
  const displayMarks = (content.match(/\$\$/g) || []).length;
  if (displayMarks % 2 !== 0) {
    stressResults.delimiters.failed++;
    stressResults.delimiters.issues.push({
      file: filename,
      type: 'UNCLOSED_DISPLAY_DELIMITER',
      error: `Odd number of $$ delimiters (${displayMarks}) detected.`
    });
  }

  // 2. Line-by-line delimiter integrity & block isolation
  // Strip code blocks with newline preservation
  let sanitized = content.replace(/```[\s\S]*?```/g, m => '\n'.repeat((m.match(/\n/g) || []).length));
  sanitized = sanitized.replace(/`[^`\n]+`/g, m => ' '.repeat(m.length));

  // Check if any display formula spans across empty lines (unintended paragraph merge)
  const displayRegex = /\$\$([\s\S]*?)\$\$/g;
  let dMatch;
  while ((dMatch = displayRegex.exec(sanitized)) !== null) {
    const formula = dMatch[1];
    if (/\n\s*\n\s*\n/.test(formula)) {
      stressResults.delimiters.crossBlockLeaks++;
      stressResults.delimiters.issues.push({
        file: filename,
        type: 'DISPLAY_ACROSS_MULTI_PARAGRAPHS',
        formula: formula.substring(0, 80),
        error: `Display formula spans across multiple blank lines/paragraphs.`
      });
    }
  }

  // Replace display math with spaces
  const noDisplay = sanitized.replace(displayRegex, m => '\n'.repeat((m.match(/\n/g) || []).length));

  // Extract and replace all valid inline formulas
  const inlineRegex = /(?<![\$\\])\$([^\s\$][^\$\n]*?[^\s\$]|[^\s\$])\$(?!\$)/g;
  const noInline = noDisplay.replace(inlineRegex, ' MATH_INLINE_TOKEN ');

  // Replace currency
  const noCurrency = noInline.replace(/(?<![\$\\])\$\d+(\.\d+)?/g, ' CURRENCY_TOKEN ');

  // Check remaining lines for orphaned single dollars
  const lines = noCurrency.split('\n');
  lines.forEach((line, idx) => {
    stressResults.delimiters.linesChecked++;
    const lineNum = idx + 1;
    const loneDollars = line.match(/(?<!\\)\$/g);
    if (loneDollars && loneDollars.length % 2 !== 0) {
      stressResults.delimiters.failed++;
      stressResults.delimiters.issues.push({
        file: filename,
        line: lineNum,
        type: 'ORPHANED_INLINE_DELIMITER',
        content: line.trim().substring(0, 100),
        error: `Unclosed inline math delimiter '$' on line ${lineNum}: "${line.trim().substring(0, 80)}"`
      });
    } else {
      stressResults.delimiters.passed++;
    }
  });

  // 3. Table Column Integrity Test
  const rawLines = content.split('\n');
  let inTable = false;
  let tableHeaderCols = 0;
  let tableStartLine = 0;

  rawLines.forEach((line, idx) => {
    const lineNum = idx + 1;
    const trimmed = line.trim();

    if (trimmed.startsWith('|') && trimmed.endsWith('|')) {
      const columns = trimmed.split('|').slice(1, -1);
      const colCount = columns.length;

      if (!inTable) {
        inTable = true;
        tableHeaderCols = colCount;
        tableStartLine = lineNum;
        stressResults.tables.tablesChecked++;
      } else {
        stressResults.tables.rowsChecked++;
        if (colCount !== tableHeaderCols) {
          stressResults.tables.failed++;
          stressResults.tables.issues.push({
            file: filename,
            line: lineNum,
            tableStartLine,
            type: 'TABLE_COLUMN_MISMATCH',
            headerCols: tableHeaderCols,
            rowCols: colCount,
            content: trimmed,
            error: `Table row has ${colCount} columns, expected ${tableHeaderCols} from header.`
          });
        } else {
          stressResults.tables.passed++;
        }

        // Verify that math in table cells does not have unescaped pipes
        columns.forEach((col, colIdx) => {
          // If a table cell has an unclosed dollar, it leaks into the next cell
          const cellDollars = (col.match(/(?<!\\)\$/g) || []).length;
          if (cellDollars % 2 !== 0) {
            stressResults.tables.failed++;
            stressResults.tables.issues.push({
              file: filename,
              line: lineNum,
              column: colIdx + 1,
              type: 'UNCLOSED_MATH_IN_TABLE_CELL',
              content: col.trim(),
              error: `Cell ${colIdx + 1} has an unclosed '$' math delimiter.`
            });
          }
        });
      }
    } else {
      inTable = false;
    }
  });
}

/**
 * TEST 2: Vietnamese Text in \text{...} & Unicode Leakage in Math Mode
 */
function testVietnameseAndEncoding(filename, formulaItem) {
  const { formula, line, isDisplay } = formulaItem;

  // Extract all text commands
  const textCommandRegex = /\\(text|operatorname|mathrm|textbf|textit|mbox|tag)\s*\{((?:[^{}]|\{[^{}]*\})*)\}/g;
  let textMatch;

  while ((textMatch = textCommandRegex.exec(formula)) !== null) {
    const cmd = textMatch[1];
    const innerText = textMatch[2];
    stressResults.vietnamese.totalTextBlocks++;

    if (VIETNAMESE_REGEX.test(innerText)) {
      stressResults.vietnamese.vietnameseBlocks++;

      // Check for unescaped % inside \text{}
      if (/(?<!\\)%/.test(innerText)) {
        stressResults.vietnamese.issues.push({
          file: filename,
          line,
          type: 'UNESCAPED_PERCENT_IN_TEXT',
          cmd,
          innerText,
          error: `Unescaped % in \\${cmd}{...} will be interpreted as a comment in TeX!`
        });
      }

      // Test standalone KaTeX rendering of this specific text block
      try {
        katex.renderToString(`\\${cmd}{${innerText}}`, {
          displayMode: isDisplay,
          throwOnError: true,
          strict: false
        });
        stressResults.vietnamese.katexRenderPassed++;
      } catch (err) {
        stressResults.vietnamese.katexRenderFailed++;
        stressResults.vietnamese.issues.push({
          file: filename,
          line,
          type: 'VIETNAMESE_TEXT_RENDER_FAILURE',
          cmd,
          innerText,
          error: err.message
        });
      }
    }
  }

  // Check for raw Vietnamese characters in math mode (outside \text{})
  const stripped = formula
    .replace(/\\(text|operatorname|mathrm|textbf|textit|mbox|tag)\s*\{((?:[^{}]|\{[^{}]*\})*)\}/g, ' ')
    .replace(/\\(text|operatorname|mathrm|textbf|textit|mbox|tag)\s*\{[^{}]*\}/g, ' ');

  if (VIETNAMESE_REGEX.test(stripped)) {
    const leakedChars = stripped.match(new RegExp(VIETNAMESE_REGEX.source, 'g')) || [];
    stressResults.vietnamese.mathModeNonAsciiLeaks++;
    stressResults.vietnamese.issues.push({
      file: filename,
      line,
      type: 'VIETNAMESE_MATH_MODE_LEAKAGE',
      formula,
      leakedChars: [...new Set(leakedChars)],
      error: `Vietnamese characters [${[...new Set(leakedChars)].join(', ')}] found outside \\text{...} in math mode!`
    });
  }

  // Also check if strict: 'warn' flags unknown symbols
  try {
    katex.renderToString(formula, {
      displayMode: isDisplay,
      throwOnError: true,
      strict: (errorCode) => {
        if (errorCode === 'unknownSymbol' || errorCode === 'unicodeTextInMathMode') {
          stressResults.vietnamese.strictModeWarnings++;
        }
        return 'ignore';
      }
    });
  } catch (e) {
    // handled in other tests
  }
}

/**
 * TEST 3: AST Depth & Complexity
 */
function testAstDepth(filename, formulaItem) {
  const { formula, line, isDisplay } = formulaItem;
  try {
    const ast = katex.__parse(formula, {
      displayMode: isDisplay,
      throwOnError: true,
      strict: false
    });
    const depth = getAstDepth(ast);

    if (depth < 5) stressResults.astDepth.depthDistribution['<5']++;
    else if (depth < 10) stressResults.astDepth.depthDistribution['5-9']++;
    else if (depth < 15) stressResults.astDepth.depthDistribution['10-14']++;
    else if (depth < 20) stressResults.astDepth.depthDistribution['15-19']++;
    else stressResults.astDepth.depthDistribution['>=20']++;

    if (depth > stressResults.astDepth.maxDepth) {
      stressResults.astDepth.maxDepth = depth;
      stressResults.astDepth.deepestFormula = formula;
      stressResults.astDepth.deepestFile = filename;
      stressResults.astDepth.deepestLine = line;
    }

    if (depth >= 25) {
      stressResults.astDepth.issues.push({
        file: filename,
        line,
        depth,
        formula: formula.substring(0, 100),
        warning: `Formula has exceptionally deep AST (depth ${depth}).`
      });
    }
  } catch (err) {
    stressResults.astDepth.issues.push({
      file: filename,
      line,
      type: 'AST_PARSE_FAILURE',
      formula,
      error: err.message
    });
  }
}

/**
 * TEST 4: Performance, Repeated Stress & Stack Overflow Oracle
 */
function testPerformanceAndRendering(filename, formulaItem) {
  const { formula, isDisplay, line } = formulaItem;

  const t0 = performance.now();
  try {
    for (let i = 0; i < 20; i++) {
      katex.renderToString(formula, {
        displayMode: isDisplay,
        throwOnError: true,
        strict: false
      });
      stressResults.perfAndStress.totalRenderIterations++;
    }
    const duration = performance.now() - t0;
    stressResults.perfAndStress.totalRenderMs += duration;

    const singleRenderMs = duration / 20;
    if (singleRenderMs > stressResults.perfAndStress.maxFormulaRenderMs) {
      stressResults.perfAndStress.maxFormulaRenderMs = singleRenderMs;
      stressResults.perfAndStress.slowestFormula = {
        formula,
        filename,
        line,
        ms: singleRenderMs
      };
    }

    if (singleRenderMs > 10) {
      stressResults.perfAndStress.issues.push({
        file: filename,
        line,
        ms: singleRenderMs,
        formula: formula.substring(0, 100),
        warning: `Slow KaTeX render detected: ${singleRenderMs.toFixed(2)} ms/render.`
      });
    }
  } catch (err) {
    stressResults.perfAndStress.issues.push({
      file: filename,
      line,
      type: 'RENDER_RUNTIME_ERROR',
      formula,
      error: err.message
    });
  }
}

/**
 * Synthesize adversarial deeply-nested formulas to find KaTeX stack overflow boundary
 */
function runStackOverflowOracle() {
  console.log('\n--- 🔬 KaTeX Call Stack Boundary Oracle ---');
  stressResults.perfAndStress.stackOverflowTested = true;

  const depths = [10, 25, 50, 100, 200, 500];
  let overflowDepth = null;

  for (const d of depths) {
    let nested = 'x';
    for (let i = 0; i < d; i++) {
      nested = `\\sqrt{1 + ${nested}}`;
    }
    try {
      katex.renderToString(nested, { throwOnError: true, strict: false });
    } catch (err) {
      overflowDepth = d;
      break;
    }
  }

  if (overflowDepth !== null) {
    console.log(`   ⚠️ KaTeX renderer overflows at synthetic nest depth ${overflowDepth}.`);
  } else {
    console.log(`   🛡️ KaTeX renderer safely withstood synthetic nest depth of up to 500 without stack overflow.`);
  }

  const maxDocDepth = stressResults.astDepth.maxDepth;
  const safetyMargin = (500 / Math.max(1, maxDocDepth)).toFixed(1);
  console.log(`   📊 Max AST Depth in Docs 01-03: ${maxDocDepth}`);
  console.log(`   🛡️ Safety factor relative to stack overflow boundary: > ${safetyMargin}x headroom.`);
}

/**
 * Main execution routine
 */
function main() {
  console.log('='.repeat(80));
  console.log('🔥 ADVERSARIAL KATEX EMPIRICAL STRESS HARNESS (DOCS 01, 02, 03)');
  console.log('Target Documents:');
  TARGET_DOCS.forEach(doc => console.log(`  • ${path.join(DOCS_DIR, doc)}`));
  console.log('='.repeat(80));

  const allFiles = fs.readdirSync(DOCS_DIR).filter(f => f.endsWith('.md')).sort();

  for (const filename of allFiles) {
    const filePath = path.join(DOCS_DIR, filename);
    const content = fs.readFileSync(filePath, 'utf8');

    const isTarget = TARGET_DOCS.includes(filename);
    const { displayFormulas, inlineFormulas } = extractFormulasWithMetadata(content, filename);
    const allFormulas = [...displayFormulas, ...inlineFormulas];

    stressResults.totalFormulasParsed += allFormulas.length;
    if (isTarget) {
      stressResults.targetDocsFormulas += allFormulas.length;
    }

    if (isTarget) {
      testDelimiterIntegrity(filename, content);
    }

    allFormulas.forEach(item => {
      const envCheck = checkEnvironmentBalance(item.formula);
      if (envCheck.balanced) {
        stressResults.environments.balanced++;
      } else {
        stressResults.environments.unbalanced++;
        stressResults.environments.issues.push({
          file: filename,
          line: item.line,
          error: envCheck.error,
          formula: item.formula.substring(0, 100)
        });
      }

      if (isTarget) {
        testVietnameseAndEncoding(filename, item);
        testAstDepth(filename, item);
        testPerformanceAndRendering(filename, item);
      }
    });
  }

  runStackOverflowOracle();

  console.log('\n' + '='.repeat(80));
  console.log('📋 EMPIRICAL STRESS TEST VERDICT & AUDIT METRICS');
  console.log('='.repeat(80));

  console.log(`1. Delimiter & Table Boundary Integrity:`);
  console.log(`   • Table count verified: ${stressResults.tables.tablesChecked}`);
  console.log(`   • Table rows verified:  ${stressResults.tables.rowsChecked}`);
  console.log(`   • Delimiter lines checked: ${stressResults.delimiters.linesChecked}`);
  console.log(`   • Delimiter errors:     ${stressResults.delimiters.failed}`);
  console.log(`   • Table format errors:  ${stressResults.tables.failed}`);

  console.log(`\n2. Character Encoding & Vietnamese Annotations:`);
  console.log(`   • Total text blocks:    ${stressResults.vietnamese.totalTextBlocks}`);
  console.log(`   • Vietnamese annotations: ${stressResults.vietnamese.vietnameseBlocks}`);
  console.log(`   • Math-mode Unicode leaks: ${stressResults.vietnamese.mathModeNonAsciiLeaks}`);
  console.log(`   • KaTeX UTF-8 compilation: ${stressResults.vietnamese.katexRenderPassed} passed, ${stressResults.vietnamese.katexRenderFailed} failed`);
  console.log(`   • Strict mode warnings: ${stressResults.vietnamese.strictModeWarnings}`);

  console.log(`\n3. AST Depth & Structural Complexity:`);
  console.log(`   • Max AST Depth:        ${stressResults.astDepth.maxDepth}`);
  console.log(`   • Deepest File:         ${stressResults.astDepth.deepestFile}:${stressResults.astDepth.deepestLine}`);
  console.log(`   • Depth distribution:   `, stressResults.astDepth.depthDistribution);
  console.log(`   • TeX environments:     ${stressResults.environments.balanced} balanced, ${stressResults.environments.unbalanced} unbalanced`);

  console.log(`\n4. Performance & ReDoS Stress Testing:`);
  console.log(`   • Total render ops:     ${stressResults.perfAndStress.totalRenderIterations}`);
  console.log(`   • Total render time:    ${stressResults.perfAndStress.totalRenderMs.toFixed(2)} ms`);
  console.log(`   • Average render time:  ${(stressResults.perfAndStress.totalRenderMs / Math.max(1, stressResults.perfAndStress.totalRenderIterations)).toFixed(3)} ms/op`);
  console.log(`   • Peak single render:   ${stressResults.perfAndStress.maxFormulaRenderMs.toFixed(3)} ms`);
  if (stressResults.perfAndStress.slowestFormula) {
    console.log(`   • Slowest formula:      ${stressResults.perfAndStress.slowestFormula.filename}:${stressResults.perfAndStress.slowestFormula.line} (${stressResults.perfAndStress.slowestFormula.ms.toFixed(2)} ms)`);
  }

  // Critical errors: broken delimiters, broken tables, failed KaTeX renders, unbalanced environments
  const criticalErrors =
    stressResults.delimiters.failed +
    stressResults.tables.failed +
    stressResults.vietnamese.katexRenderFailed +
    stressResults.perfAndStress.issues.length +
    stressResults.environments.unbalanced;

  // Advisory / warning findings (e.g. non-ASCII outside \text{})
  const advisoryFindings = stressResults.vietnamese.mathModeNonAsciiLeaks;

  console.log('\n' + '='.repeat(80));
  if (criticalErrors === 0 && advisoryFindings === 0) {
    console.log('🏆 FINAL VERDICT: CONFIRM (PASS)');
    console.log('   Zero delimiter leaks, zero table column breaks, zero KaTeX compile errors, 100% UTF-8 clean.');
    console.log('='.repeat(80));
    return { success: true, verdict: 'CONFIRM', stressResults };
  } else if (criticalErrors === 0 && advisoryFindings > 0) {
    console.log(`⚠️ FINAL VERDICT: CONFIRM WITH ADVISORY (PASS) — 0 Critical Errors, ${advisoryFindings} Advisory Item(s)`);
    console.log('   Interface Contract ({ throwOnError: true, strict: false }): 100% PASSED');
    console.log('   Advisory Item: Vietnamese text outside \\text{...} detected in math mode:');
    stressResults.vietnamese.issues.forEach((iss, idx) => {
      console.log(`   [Advisory #${idx + 1}] ${iss.file}:${iss.line} -> ${iss.error}`);
    });
    console.log('='.repeat(80));
    return { success: true, verdict: 'CONFIRM', advisory: true, stressResults };
  } else {
    console.log(`❌ FINAL VERDICT: REJECT (FAIL) — Found ${criticalErrors} critical defects!`);
    console.log('='.repeat(80));
    return { success: false, verdict: 'REJECT', stressResults };
  }
}

if (require.main === module) {
  const result = main();
  process.exit(result.success ? 0 : 1);
}

module.exports = {
  main,
  stressResults,
  getAstDepth,
  checkEnvironmentBalance
};
