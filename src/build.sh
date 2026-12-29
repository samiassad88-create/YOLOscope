#!/usr/bin/env bash
# Builds the bench into OUT (default: the repository root) from these sources.
# Needs: python3, and the npm packages onnxruntime-web@1.22.0, katex and three@0.160.0 in ./node_modules
# (npm install onnxruntime-web@1.22.0 katex three@0.160.0). The practice model is read from OUT/practice-model.js.
set -e
cd "$(dirname "$0")"
OUT=${OUT:-..}
mkdir -p "$OUT"
OUT="$OUT" python3 - <<'P'
u=open('ui.js').read(); assert u.count('/*IMAGE*/')==1
u=u.replace('/*IMAGE*/',open('image.js').read().replace('/*SET*/',open('set.js').read())).replace('/*ABLATE*/',open('ablate.js').read()).replace('/*VIEW3D*/',open('view3d.js').read()).replace('/*INSPECT*/',open('inspect.js').read()).replace('/*ADVISE*/',open('advise.js').read()).replace('/*ALGO*/',open('algoview.js').read()).replace('/*REPORT*/',open('reportview.js').read()).replace('/*BACKBONE*/',open('backboneview.js').read()).replace('/*HELPER*/',open('helperview.js').read()).replace('/*LEARN*/',open('learn.js').read()).replace('/*KERNEL*/',open('kernelview.js').read())
import glob,os
py=''.join('<script type="text/plain" data-py="%s">\n%s</script>\n'%(os.path.basename(f),open(f).read()) for f in sorted(glob.glob('py/*.py')))
assert '</script' not in ''.join(open(f).read() for f in glob.glob('py/*.py'))
p=[open('head.html').read(),py]
for f in (open('engine.js').read(),open('algo.js').read(),open('report.js').read(),open('board.js').read(),open('vision.js').read(),open('ledger.js').read(),open('fusion.js').read(),open('score.js').read(),open('plots.js').read(),u): p.append('<script>\n'+f+'</script>\n')
import os;O=os.environ['OUT'];open(O+'/index.html','w').write(''.join(p)+'</body>\n</html>\n')
P
D=node_modules/onnxruntime-web/dist
cp infer.js "$OUT"/; cp $D/ort.wasm.bundle.min.mjs "$OUT"/ort.js; cp $D/ort-wasm-simd-threaded.mjs "$OUT"/ort-glue.js; cp $D/ort-wasm-simd-threaded.wasm "$OUT"/ort.wasm
K=node_modules/katex/dist; mkdir -p "$OUT"/fonts; cp $K/katex.min.js "$OUT"/katex.js; cp $K/fonts/*.woff2 "$OUT"/fonts/
python3 -c "
import re;c=open('$K/katex.min.css').read();c=re.sub(r'src:url\((fonts/[^)]+\.woff2)\) format\(\"woff2\"\)[^;}]*',r'src:url(\1) format(\"woff2\")',c);assert 'woff)' not in c and '.ttf' not in c;open('$OUT/katex.css','w').write(c)"

cp node_modules/three/build/three.module.min.js "$OUT"/three.js
OUT="$OUT" python3 - <<'P'
import json,base64,os
O=os.environ['OUT'];r=lambda f:open(O+'/'+f,encoding='utf8').read()
d=dict(three=r('three.js'),infer=r('infer.js'),ort=open('node_modules/onnxruntime-web/dist/ort.wasm.min.js',encoding='utf8').read(),glue=r('ort-glue.js'),wasm=base64.b64encode(open(O+'/ort.wasm','rb').read()).decode())
open(O+'/offline.js','w').write('window.BENCH_FILES='+json.dumps(d,ensure_ascii=True)+';\n')
P
