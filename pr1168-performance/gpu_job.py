"""Run GPU acceptance controls when needed, then paired measurements."""
from pathlib import Path
import os,subprocess,sys
base=Path('/scratch/gpfs/CSD/manaurer/pr1168-performance')
root=Path('/scratch/gpfs/CSD/manaurer/gkeyll/code/gkeyll_gpu3/gkeyll')
old,new=sys.argv[1:3]
metadata=base/f'job-{os.environ.get("SLURM_JOB_ID","unknown")}-hardware.txt'
with metadata.open('w') as log:
    subprocess.run(['srun','-N1','-n1','nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv'],stdout=log,stderr=subprocess.STDOUT,check=True)
if new=='v05':
    env=os.environ.copy();env['LD_LIBRARY_PATH']=str(base/new)+':'+':'.join(str(root/'cuda-build'/s) for s in ['gyrokinetic','core','vlasov','moments'])+':'+env.get('LD_LIBRARY_PATH','')
    for n in [1,3]:
        work=base/'05-gpu-surface'/f'n{n}';work.mkdir(parents=True,exist_ok=True)
        with (work/'run.log').open('w') as log:
            subprocess.run(['mpirun','-np',str(n),str(root/'cuda-build/gyrokinetic/creg/rt_gk_geometry_surface_io'),'-g','-M'],cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
        print('GPU surface output/reload passed',n,flush=True)
subprocess.run(['python3',str(base/'run_bench.py'),old,new],check=True)
subprocess.run(['python3',str(base/'compare_snapshots.py'),old,new],check=True)
