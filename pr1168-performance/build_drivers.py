from pathlib import Path
import subprocess,shlex,json
root=Path('/scratch/gpfs/CSD/manaurer/gkeyll/code/gkeyll_gpu3/gkeyll')
out=Path('/scratch/gpfs/CSD/manaurer/pr1168-performance');out.mkdir(exist_ok=True)
lines=subprocess.check_output(['make','-n','-B','ARCH_FLAGS=-march=x86-64-v3','cuda-build/gyrokinetic/creg/rt_gk_multib_asdex_2x2v_p1'],cwd=root,text=True).splitlines()
base=shlex.split(next(x for x in lines if ' -o ' in x and 'creg/rt_gk_multib_asdex_2x2v_p1.c' in x and ' -c ' not in x))
commands=[]
for name,source in [('asdex','/scratch/gpfs/CSD/manaurer/pr1168-performance/asdex_diagnostics.c'),('optimizer',str(root/'gyrokinetic/creg/rt_gk_multib_nstxu_relaxed_xptcut_geom.c'))]:
  cmd=base.copy();cmd[cmd.index('-o')+1]=str(out/name);cmd[cmd.index('creg/rt_gk_multib_asdex_2x2v_p1.c')]=source
  subprocess.run(cmd,cwd=root/'gyrokinetic',check=True);commands.append(cmd)
(out/'driver-build.json').write_text(json.dumps(commands,indent=2)+'\n')
