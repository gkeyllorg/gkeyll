"""Quantify same-version GPU repeat variability in evolved primary solver fields."""
from pathlib import Path
import json
from gkyl_payload import compare
base=Path('/scratch/gpfs/CSD/manaurer/pr1168-performance')
root=base/'runs/v00-v01';result=[]
for ranks in [1,3]:
 a=root/f'asdex-n{ranks}-r1-v00';b=root/f'asdex-n{ranks}-r2-v00'
 differences={p.name:compare(p,b/p.name) for p in a.glob('*.gkyl') if any(p.name.endswith('-'+q+'_1.gkyl') for q in ['elc','ion','field'])}
 result.append(dict(ranks=ranks,differences=differences,max_relative=max(d['max_relative'] for d in differences.values())))
(base/'baseline-repeat-comparison.json').write_text(json.dumps(result,indent=2)+'\n')
print([(r['ranks'],r['max_relative']) for r in result])
