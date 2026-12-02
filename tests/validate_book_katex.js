const fs = require('fs');
const path = require('path');
const katex = require('katex');

function getFiles(dir) {
  let results = [];
  const list = fs.readdirSync(dir);
  list.forEach(file => {
    file = path.join(dir, file);
    const stat = fs.statSync(file);
    if (stat && stat.isDirectory()) {
      results = results.concat(getFiles(file));
    } else if (file.endsWith('.md')) {
      results.push(file);
    }
  });
  return results;
}

const bookDir = '/home/thinh/ai-knowledge-system/docs/book';
const files = getFiles(bookDir);
console.log(`Found ${files.length} markdown files in docs/book`);

let totalDisplay = 0, totalInline = 0, totalErrors = 0;
const errors = [];

files.forEach(f => {
  const content = fs.readFileSync(f, 'utf-8');
  // strip code blocks
  const cleaned = content.replace(/```[\s\S]*?```/g, '').replace(/`[^`\n]+`/g, '');
  
  // check display math
  const dispRegex = /\$\$([\s\S]*?)\$\$/g;
  let match;
  let rel = path.relative(bookDir, f);
  let fileDisp = 0, fileInl = 0, fileErr = 0;
  
  while ((match = dispRegex.exec(cleaned)) !== null) {
    fileDisp++;
    totalDisplay++;
    try {
      katex.renderToString(match[1].trim(), { throwOnError: true, displayMode: true, strict: false });
    } catch (e) {
      fileErr++;
      totalErrors++;
      errors.push({ file: rel, type: 'display', formula: match[1].slice(0, 100).replace(/\n/g, ' '), err: e.message });
    }
  }

  // strip display math before checking inline
  const withoutDisp = cleaned.replace(dispRegex, '');
  const inlRegex = /(?<!\\)\$([^$\n]+?)(?<!\\)\$/g;
  while ((match = inlRegex.exec(withoutDisp)) !== null) {
    fileInl++;
    totalInline++;
    try {
      katex.renderToString(match[1].trim(), { throwOnError: true, displayMode: false, strict: false });
    } catch (e) {
      fileErr++;
      totalErrors++;
      errors.push({ file: rel, type: 'inline', formula: match[1].slice(0, 100).replace(/\n/g, ' '), err: e.message });
    }
  }
  
  console.log(`[${fileErr === 0 ? '✅' : '❌'}] ${rel.padEnd(55)} | Disp: ${String(fileDisp).padStart(3)} | Inl: ${String(fileInl).padStart(4)} | Err: ${fileErr}`);
});

console.log('\n' + '='.repeat(80));
console.log(`SUMMARY: Total Display: ${totalDisplay}, Total Inline: ${totalInline}, Total Errors: ${totalErrors}`);
console.log('='.repeat(80));

if (errors.length > 0) {
  console.log('\n❌ ERRORS DETAIL:');
  errors.forEach((e, i) => console.log(`${i+1}. [${e.file}] (${e.type}): ${e.err}\n   Formula: ${e.formula}`));
} else {
  console.log('\n🎉 ALL MATHEMATICAL FORMULAS IN DOCS/BOOK VALIDATED PERFECTLY!');
}
