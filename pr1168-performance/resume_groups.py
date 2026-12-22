"""Repeat incomplete fixture/rank groups after an allocation expires."""
from pathlib import Path
import json,sys,shutil
base=Path('/scratch/gpfs/CSD/manaurer/pr1168-performance')
versions=sys.argv[1:]
label='-'.join(versions);path=base/f'{label}-results.json'
records=json.loads(path.read_text());shutil.copyfile(path,base/f'{label}-partial-before-resume.json')
complete=[]
for fixture in ['asdex','optimizer']:
 for ranks in [1,3]:
  group=[r for r in records if r['fixture']==fixture and r['ranks']==ranks and r['rc']==0]
  expected={(v,r) for v in versions for r in range(4)}
  keys={(r['version'],r['repeat']) for r in group}
  valid=all(len(r.get('measurements',[]))==ranks and {m['rank'] for m in r['measurements']}==set(range(ranks)) and all(m['returncode']==0 for m in r['measurements']) for r in group)
  if len(group)==len(expected) and keys==expected and valid:complete+=group
path.write_text(json.dumps(complete,indent=2)+'\n')
print('Retained complete groups:',len(complete),'of',len(records),'records',flush=True)
