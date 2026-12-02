#!/usr/bin/env node
/**
 * Automated KaTeX Syntax Validation Suite for Markdown Documentation
 * Validates 100% of display ($$...$$) and inline ($...$) formulas across docs/*.md
 * 
 * Part of AI Knowledge System E2E Automated Testing Infrastructure.
 */

const fs = require('fs');
const path = require('path');

// Resolve KaTeX module with fallback to local or system node_modules
function loadKatex() {
  try {
    return require('katex');
  } catch (err1) {
    try {
      return require('/tmp/katex-test/node_modules/katex');
    } catch (err2) {
      console.error('❌ Error: Could not resolve "katex" module in standard node_modules or /tmp/katex-test/node_modules.');
      process.exit(1);
    }
  }
}

const katex = loadKatex();
const DEFAULT_DOCS_DIR = path.resolve(__dirname, '../markdown/docs');

/**
 * Remove fenced code blocks, inline code, and HTML comments
 */
function stripMarkdownExclusions(content) {
  // 1. Remove fenced code blocks (```...```)
  let cleaned = content.replace(/```[\s\S]*?```/g, '');
  // 2. Remove inline code snippets (`...`)
  cleaned = cleaned.replace(/`[^`\n]+`/g, '');
  // 3. Remove HTML comments (<!--...-->)
  cleaned = cleaned.replace(/<!--[\s\S]*?-->/g, '');
  return cleaned;
}

/**
 * Extract display ($$...$$) and inline ($...$) math formulas from sanitized content
 */
function extractMathFormulas(content, filename = 'document.md') {
  const displayFormulas = [];
  const inlineFormulas = [];
  const syntaxErrors = [];

  // 1. Check for unclosed display delimiters ($$)
  const displayMarks = (content.match(/\$\$/g) || []).length;
  if (displayMarks % 2 !== 0) {
    syntaxErrors.push({
      type: 'DELIMITER',
      formula: '$$',
      error: `Unclosed display math delimiter '$$' detected (found ${displayMarks} delimiter occurrences, expected even number).`
    });
  }

  // 2. Extract display formulas: $$([\s\S]*?)$$
  const displayRegex = /\$\$([\s\S]*?)\$\$/g;
  const sanitized = content.replace(displayRegex, (match, formula, offset) => {
    const trimmed = formula.trim();
    if (trimmed.length > 0) {
      displayFormulas.push({
        formula: trimmed,
        raw: match,
        offset,
        line: content.substring(0, offset).split('\n').length
      });
    }
    return ' DISPLAY_MATH_PLACEHOLDER ';
  });

  // 3. Extract inline formulas: $([^\s\$][^\$\n]*?[^\s\$]|[^\s\$])$
  // Negative lookbehind ensures no escaped \$ or preceding $
  const inlineRegex = /(?<![\$\\])\$([^\s\$][^\$\n]*?[^\s\$]|[^\s\$])\$(?!\$)/g;
  let match;
  while ((match = inlineRegex.exec(sanitized)) !== null) {
    const formula = match[1].trim();
    // Exclude plain currency (e.g. $100, $10.50, $0)
    if (!/^\d+(\.\d+)?$/.test(formula) && formula.length > 0) {
      inlineFormulas.push({
        formula,
        raw: match[0],
        offset: match.index,
        line: sanitized.substring(0, match.index).split('\n').length
      });
    }
  }

  // 4. Check for orphaned unclosed inline dollars ($)
  // Replace matched inline formulas and currency, then inspect remaining single dollars
  let remainder = sanitized.replace(inlineRegex, ' INLINE_MATH_PLACEHOLDER ');
  remainder = remainder.replace(/(?<![\$\\])\$\d+(\.\d+)?/g, ' CURRENCY_PLACEHOLDER ');
  const remainderLines = remainder.split('\n');
  remainderLines.forEach((line, lineIdx) => {
    const loneDollars = line.match(/(?<!\\)\$/g);
    if (loneDollars && loneDollars.length % 2 !== 0) {
      syntaxErrors.push({
        type: 'DELIMITER',
        formula: line.trim(),
        error: `Unclosed inline math delimiter '$' detected on line ${lineIdx + 1}: "${line.trim().substring(0, 80)}"`
      });
    }
  });

  return { displayFormulas, inlineFormulas, syntaxErrors };
}

/**
 * Validate a formula string with KaTeX
 */
function validateFormula(formula, isDisplayMode, options = {}) {
  const strict = options.strict !== undefined ? options.strict : false;
  try {
    katex.renderToString(formula, {
      displayMode: isDisplayMode,
      throwOnError: true,
      strict: strict
    });
    return { valid: true };
  } catch (err) {
    return { valid: false, error: err.message };
  }
}

/**
 * Run self-tests / negative testing to ensure KaTeX validator catches bad syntax
 */
function runSelfTest() {
  console.log('🧪 Running KaTeX Validator Negative Testing & Self-Checks...');
  const invalidSnippets = [
    { name: 'Unclosed brace', formula: '\\frac{a}{', display: true },
    { name: 'Missing sqrt argument', formula: '\\sqrt', display: false },
    { name: 'Trailing underscore', formula: '\\alpha_', display: false },
    { name: 'Unclosed environment', formula: '\\begin{aligned} a = b', display: true },
    { name: 'Unclosed mathbf', formula: '\\mathbf{x', display: false },
    { name: 'Undefined macro', formula: '\\undefinedMacroThatDoesNotExist{123}', display: true },
    { name: 'Unfinished sum operator', formula: '\\sum_{i=1}^', display: true }
  ];

  let passedChecks = 0;
  for (const item of invalidSnippets) {
    const res = validateFormula(item.formula, item.display);
    if (!res.valid) {
      passedChecks++;
    } else {
      console.error(`❌ Self-test failed: Invalid formula "${item.name}" was unexpectedly accepted!`);
    }
  }

  // Also test Vietnamese Unicode in \text{} with strict: false
  const vietnameseSnippet = '\\mathbf{x} = \\underbrace{\\mathbf{v}}_{\\text{vị trí } i}';
  const vnRes = validateFormula(vietnameseSnippet, true, { strict: false });
  if (vnRes.valid) {
    passedChecks++;
  } else {
    console.error(`❌ Self-test failed: Vietnamese unicode in \\text{} was rejected: ${vnRes.error}`);
  }

  const allPassed = passedChecks === (invalidSnippets.length + 1);
  if (allPassed) {
    console.log(`✅ All ${passedChecks}/${invalidSnippets.length + 1} negative syntax & UTF-8 self-tests passed.\n`);
  } else {
    console.error(`❌ Negative testing failed (${passedChecks}/${invalidSnippets.length + 1} passed).\n`);
  }
  return allPassed;
}

/**
 * Validate all Markdown documents in target directory
 */
function validateAllDocs(options = {}) {
  const docsDir = options.docsDir || DEFAULT_DOCS_DIR;
  const verbose = options.verbose || false;

  console.log('='.repeat(78));
  console.log('📐 AI KNOWLEDGE SYSTEM — AUTOMATED KATEX SYNTAX VALIDATION SUITE');
  console.log('Target directory:', docsDir);
  console.log('='.repeat(78));

  if (!fs.existsSync(docsDir)) {
    console.error(`❌ Directory not found: ${docsDir}`);
    return { success: false, totalErrors: 1, filesCount: 0 };
  }

  function collectMarkdownFiles(dir) {
  let results = [];
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  for (const entry of entries) {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results = results.concat(collectMarkdownFiles(fullPath));
    } else if (entry.isFile() && entry.name.endsWith('.md')) {
      results.push(fullPath);
    }
  }
  return results.sort();
}
const fullFilePaths = collectMarkdownFiles(docsDir);
const files = fullFilePaths.map(p => path.relative(docsDir, p));
  let totalDisplay = 0;
  let totalInline = 0;
  let totalErrors = 0;
  const fileReports = [];
  const failureLog = [];

  for (const file of files) {
    const filePath = path.resolve(docsDir, file);
    const rawContent = fs.readFileSync(filePath, 'utf-8');
    const cleanedContent = stripMarkdownExclusions(rawContent);
    const { displayFormulas, inlineFormulas, syntaxErrors } = extractMathFormulas(cleanedContent, file);

    totalDisplay += displayFormulas.length;
    totalInline += inlineFormulas.length;

    let fileErrors = syntaxErrors.length;
    syntaxErrors.forEach(errItem => {
      failureLog.push({
        file,
        type: errItem.type,
        line: 'N/A',
        formula: errItem.formula,
        error: errItem.error
      });
    });

    displayFormulas.forEach((item, idx) => {
      const res = validateFormula(item.formula, true, options);
      if (!res.valid) {
        fileErrors++;
        failureLog.push({
          file,
          type: 'DISPLAY',
          line: item.line,
          index: idx + 1,
          formula: item.formula,
          error: res.error
        });
      }
    });

    inlineFormulas.forEach((item, idx) => {
      const res = validateFormula(item.formula, false, options);
      if (!res.valid) {
        fileErrors++;
        failureLog.push({
          file,
          type: 'INLINE',
          line: item.line,
          index: idx + 1,
          formula: item.formula,
          error: res.error
        });
      }
    });

    totalErrors += fileErrors;
    fileReports.push({
      file,
      displayCount: displayFormulas.length,
      inlineCount: inlineFormulas.length,
      errors: fileErrors
    });

    const statusBadge = fileErrors === 0 ? '✅ PASSED' : `❌ ${fileErrors} ERRORS`;
    console.log(`[${statusBadge}] ${file.padEnd(46)} (Display: ${String(displayFormulas.length).padStart(3)}, Inline: ${String(inlineFormulas.length).padStart(3)})`);
  }

  console.log('='.repeat(78));
  console.log(`📊 SUMMARY: ${files.length} Markdown files parsed.`);
  console.log(`   • Total Display Formulas ($$...$$): ${totalDisplay}`);
  console.log(`   • Total Inline Formulas  ($...$):   ${totalInline}`);
  console.log(`   • Total Mathematical Formulas:      ${totalDisplay + totalInline}`);
  console.log(`   • Total Syntax & Delimiter Errors:  ${totalErrors}`);
  console.log('='.repeat(78));

  if (totalErrors > 0) {
    console.log('\n❌ DETAILED FAILURE AUDIT:');
    failureLog.forEach((item, idx) => {
      console.log(`\n[Error #${idx + 1}] File: ${item.file} | Type: ${item.type} | Line: ${item.line}`);
      console.log(`  Formula: ${item.formula.replace(/\n/g, ' ').substring(0, 120)}...`);
      console.log(`  Cause:   ${item.error}`);
    });
    return {
      success: false,
      filesCount: files.length,
      totalDisplay,
      totalInline,
      totalErrors,
      failures: failureLog,
      fileReports
    };
  }

  console.log('\n🎉 ALL MATHEMATICAL FORMULAS VALIDATED WITH ZERO SYNTAX & RENDERING ERRORS!');
  return {
    success: true,
    filesCount: files.length,
    totalDisplay,
    totalInline,
    totalErrors: 0,
    failures: [],
    fileReports
  };
}

// CLI Execution entry point
if (require.main === module) {
  const args = process.argv.slice(2);
  let docsDir = DEFAULT_DOCS_DIR;
  let runSelf = false;

  args.forEach(arg => {
    if (arg.startsWith('--dir=')) {
      docsDir = path.resolve(arg.split('=')[1]);
    } else if (arg === '--self-test') {
      runSelf = true;
    }
  });

  if (runSelf) {
    const selfTestPass = runSelfTest();
    if (!selfTestPass) process.exit(1);
  }

  const result = validateAllDocs({ docsDir });
  process.exit(result.success ? 0 : 1);
}

module.exports = {
  stripMarkdownExclusions,
  extractMathFormulas,
  validateFormula,
  runSelfTest,
  validateAllDocs
};
