"""Check the separately refined, reference-map ASDEX input on one/three MPI ranks."""
from pathlib import Path
import os,subprocess,time,json
root=Path.cwd();out=root/'pr1168-performance/reference-geometry-baseline';out.mkdir(exist_ok=True);records=[]
for ranks in [1,3]:
 work=out/f'n{ranks}';work.mkdir(exist_ok=True)
 for name in ['gyrokinetic','core','build']:
  if not (work/name).exists():(work/name).symlink_to(root/name)
 env=os.environ.copy();env.update(OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',DYLD_LIBRARY_PATH='/tmp/pr1168-perf-base-local/build/gyrokinetic'+':'+str(root/'build/core'))
 cmd=[str(root.parent/'gkylsoft/openmpi/bin/mpirun'),'-np',str(ranks),str(root/'pr1168-performance/asdex_reference_geom'),'-M',f'-d{ranks}','-s2']
 start=time.monotonic()
 with (work/'run.log').open('w') as log:p=subprocess.run(cmd,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=300)
 record=dict(command=cmd,returncode=p.returncode,seconds=time.monotonic()-start);records.append(record);(out/'results.json').write_text(json.dumps(records,indent=2)+'\n');print(record,flush=True);assert p.returncode==0
