"""Warm-up plus three paired runs for adjacent optimization snapshots."""
from pathlib import Path
import json,os,subprocess,sys,time,signal,statistics
root=Path('/scratch/gpfs/CSD/manaurer/gkeyll/code/gkeyll_gpu3/gkeyll')
base=Path('/scratch/gpfs/CSD/manaurer/pr1168-performance')
versions=sys.argv[1:];label='-'.join(versions);records=[]
os.environ['OMP_NUM_THREADS']='1'
common=':'.join(str(root/'cuda-build'/s) for s in ['gyrokinetic','core','vlasov','moments'])+':'+os.environ.get('LD_LIBRARY_PATH','')
for fixture in ['asdex','optimizer']:
  for ranks in [1,3]:
    for repeat in range(4):
      for version in (versions if repeat%2==0 else versions[::-1]):
        work=base/'runs'/label/f'{fixture}-n{ranks}-r{repeat}-{version}';work.mkdir(parents=True,exist_ok=True)
        for s in ['gyrokinetic','core']:
          if not (work/s).exists():(work/s).symlink_to(root/s)
        env=os.environ.copy();env['LD_LIBRARY_PATH']=str(base/version)+':'+common
        args=['-g','-M','-s2'] if fixture=='asdex' else ['-g','-M','-x2','-y4','-o','compression=0.98,diagnostics=1,spectator=1']
        cmd=['mpirun','-np',str(ranks),'python3',str(base/'rank_measure.py'),str(base/fixture),*args]
        print('START',work.name,flush=True);start=time.monotonic()
        with (work/'run.log').open('w') as log:
          p=subprocess.Popen(cmd,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
          try:rc=p.wait(timeout=240)
          except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGTERM);p.wait();rc=124
        measurements=[json.loads(f.read_text()) for f in work.glob('measure-rank*.json')]
        record=dict(fixture=fixture,ranks=ranks,repeat=repeat,version=version,seconds=time.monotonic()-start,rc=rc,measurements=measurements,command=cmd,job=os.environ.get('SLURM_JOB_ID'))
        records.append(record);(base/f'{label}-results.json').write_text(json.dumps(records,indent=2)+'\n')
        print({k:v for k,v in record.items() if k not in ['measurements','command']},flush=True)
        assert rc==0 and len(measurements)==ranks and all(m['returncode']==0 for m in measurements)
print('ALL BENCHMARK RUNS COMPLETED',flush=True)
