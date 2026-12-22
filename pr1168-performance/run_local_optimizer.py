"""Small useful/3x/spectator/split optimizer controls for buffer and collective changes."""
from pathlib import Path
import os,subprocess,json,sys
root=Path.cwd();out=root/'pr1168-performance'/sys.argv[1];out.mkdir(exist_ok=True)
mpi=root.parent/'gkylsoft/openmpi/bin/mpirun'
exe=root/'build/gyrokinetic/creg/rt_gk_multib_nstxu_relaxed_xptcut_geom'
env=os.environ.copy();env['DYLD_LIBRARY_PATH']=':'.join(str(root/'build'/s) for s in ['gyrokinetic','core','vlasov','moments'])
results=[]
for name,ranks,args in [('spectator',3,['-o','diagnostics=1,compression=0.98,spectator=1']),('split3x',4,['-d2','-o','diagnostics=1,compression=0.98,cdim=3'])]:
 work=out/name;work.mkdir(exist_ok=True)
 for source in ['gyrokinetic','core']:
  if not (work/source).exists():(work/source).symlink_to(root/source)
 cmd=[str(mpi),'-np',str(ranks),str(exe),'-M','-x2','-y4',*args]
 with (work/'run.log').open('w') as log:
  result=subprocess.run(cmd,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=300)
 record=dict(name=name,returncode=result.returncode,command=cmd)
 assert result.returncode==0,record
 hist=next(work.glob('*optimization.json'));pairs=json.loads(hist.read_text())['pairs'];record['decisions']=[p['decision'] for p in pairs]
 assert any(p['decision']['applied'] for p in pairs),record
 results.append(record);print(record,flush=True)
 (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
