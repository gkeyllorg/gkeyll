"""Compile the separately refined geometry-only ASDEX benchmark."""
from pathlib import Path
import subprocess,shlex,json
root=Path('/scratch/gpfs/CSD/manaurer/gkeyll/code/gkeyll_gpu3/gkeyll')
base=Path('/scratch/gpfs/CSD/manaurer/pr1168-performance')
lines=subprocess.check_output(['make','-n','-B','ARCH_FLAGS=-march=x86-64-v3','cuda-build/gyrokinetic/creg/rt_gk_multib_asdex_2x2v_p1'],cwd=root,text=True).splitlines()
cmd=shlex.split(next(x for x in lines if ' -o ' in x and 'creg/rt_gk_multib_asdex_2x2v_p1.c' in x and ' -c ' not in x))
cmd[cmd.index('-o')+1]=str(base/'asdex_reference_geom')
cmd[cmd.index('creg/rt_gk_multib_asdex_2x2v_p1.c')]=str(base/'asdex_reference_geom.c')
subprocess.run(cmd,cwd=root/'gyrokinetic',check=True)
(base/'reference-build.json').write_text(json.dumps(cmd,indent=2)+'\n')
