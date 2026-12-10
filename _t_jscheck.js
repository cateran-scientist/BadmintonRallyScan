// 抽 index.html 里的内联脚本做语法检查（只解析，不执行）
const fs = require('fs'), vm = require('vm');
const s = fs.readFileSync(process.argv[2] || 'index.html', 'utf8');
const re = /<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/g;
let m, n = 0, bad = 0;
while ((m = re.exec(s))){
  n++;
  try { new vm.Script(m[1], {filename: 'inline' + n}); }
  catch (e){ bad++; console.log('BLOCK ' + n + ' 语法错: ' + e.message); }
}
console.log('blocks=' + n + ' bad=' + bad);
process.exit(bad ? 1 : 0);
