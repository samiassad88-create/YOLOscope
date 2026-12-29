const fs=require('fs');const Bench=new Function(fs.readFileSync(__dirname+'/engine.js','utf8')+';return Bench')();
for(const t of Bench.runTests())console.log(t.ok?'PASS':'FAIL',t.group,'|',t.name,'|',t.detail)
