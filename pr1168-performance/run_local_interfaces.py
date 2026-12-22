"""Exercise physical-interface diagnostic packing on whole and split blocks."""
from pathlib import Path
import os,subprocess,sys
root=Path.cwd();out=root/'pr1168-performance'/sys.argv[1];out.mkdir(exist_ok=True)
env=os.environ.copy();env['DYLD_LIBRARY_PATH']=':'.join(str(root/'build'/s) for s in ['gyrokinetic','core','vlasov','moments'])
for n in [1,4]:
 work=out/f'n{n}';work.mkdir(exist_ok=True)
 cmd=[str(root.parent/'gkylsoft/openmpi/bin/mpirun'),'-np',str(n),str(root/'build/gyrokinetic/creg/rt_gk_geometry_interface_diagnostics')]
 with (work/'run.log').open('w') as log:result=subprocess.run(cmd,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=120)
 print(n,result.returncode,flush=True);assert result.returncode==0
