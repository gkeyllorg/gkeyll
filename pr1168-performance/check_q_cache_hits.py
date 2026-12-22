"""Build an untimed, isolated q-cache instrumentation library; do not alter production."""
from pathlib import Path
import subprocess,shlex,json
root=Path.cwd();out=Path('/tmp/pr1168-qhits');out.mkdir(exist_ok=True)
s=(root/'gyrokinetic/zero/tok_geo.c').read_text()
s=s.replace('    return cache->value;','    fprintf(stderr, "Q_CACHE_HIT\\n");\n    return cache->value;',1)
s=s.replace('  cache->valid = false;','  fprintf(stderr, "Q_CACHE_MISS\\n");\n  cache->valid = false;',1)
(out/'tok_geo.c').write_text(s)
lines=subprocess.check_output(['make','-n','-B','build/gyrokinetic/creg/rt_gk_multib_asdex_2x2v_p1'],text=True).splitlines()
compile=shlex.split(next(x for x in lines if ' -c ' in x and ' zero/tok_geo.c ' in x))
compile[compile.index('zero/tok_geo.c')]=str(out/'tok_geo.c');compile[compile.index('-o')+1]=str(out/'tok_geo.o')
subprocess.run(compile,cwd=root/'gyrokinetic',check=True)
link=shlex.split(next(x for x in lines if x.startswith('cc -shared') and 'libg0gyrokinetic.so' in x));expanded=[]
for arg in link:
 if '*' in arg:
  expanded += [str(p) for p in (root/'gyrokinetic').glob(arg) if p.name!='tok_geo.c.o']
 else:expanded.append(arg)
expanded[expanded.index('-o')+1]=str(out/'libg0gyrokinetic.so');expanded.append(str(out/'tok_geo.o'))
subprocess.run(expanded,cwd=root/'gyrokinetic',check=True)
print('Instrumented library:',out,flush=True)
