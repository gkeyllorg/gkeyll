"""Compare same-rank numerical outputs; metadata includes build/date differences."""
from pathlib import Path
import json, struct, sys
from gkyl_payload import compare
base=Path('/scratch/gpfs/CSD/manaurer/pr1168-performance/runs')
old,new=sys.argv[1:3]
fixtures=sys.argv[3:] or ['asdex','optimizer']
assert len(sys.argv)>=3 and all(f in ['asdex','optimizer','asdex_reference_geom'] for f in fixtures)
label=f'{old}-{new}'+('-reference' if fixtures==['asdex_reference_geom'] else '')
root=base/label
results=[]
def payload(path):
    data=path.read_bytes()
    assert data[:5]==b'gkyl0'
    metadata_size=struct.unpack_from('<Q',data,21)[0]
    return data[:21]+data[29+metadata_size:]
for fixture in fixtures:
    for ranks in [1,3]:
        before=root/f'{fixture}-n{ranks}-r1-{old}'
        after=root/f'{fixture}-n{ranks}-r1-{new}'
        assert before.is_dir() and after.is_dir(),(before,after)
        files={p.name:p for p in before.glob('*.gkyl')}
        target={p.name:p for p in after.glob('*.gkyl')}
        assert files and target,(before,after)
        mismatch=[name for name,path in files.items() if name not in target or payload(path)!=payload(target[name])]
        numerical={name:compare(files[name],target[name]) for name in mismatch if name in target}
        histories=list(before.glob('*geometry_xptcut_optimization.json'))
        if fixture=='optimizer':assert len(histories)==1,(before,histories)
        history_equal=all(json.loads(p.read_text())==json.loads((after/p.name).read_text()) for p in histories)
        results.append(dict(fixture=fixture,ranks=ranks,files=len(files),same_files=files.keys()==target.keys(),binary_payload_mismatches=mismatch,numerical_differences=numerical,optimizer_histories_equal=history_equal))
output=base.parent/f'{label}-comparison.json'
output.write_text(json.dumps(results,indent=2)+'\n')
for r in results:
    primary={n:d for n,d in r['numerical_differences'].items() if any(n.endswith('-'+q+'_1.gkyl') for q in ['elc','ion','field'])}
    geometry={n:d for n,d in r['numerical_differences'].items() if '-geo_' in n or '-geometry_' in n}
    print(dict(fixture=r['fixture'],ranks=r['ranks'],files=r['files'],mismatches=len(r['binary_payload_mismatches']),primary=primary,geometry_mismatches=len(geometry),histories_equal=r['optimizer_histories_equal']),flush=True)
# Mismatches require numerical inspection; GPU arithmetic need not be bitwise deterministic.
assert all(r['same_files'] and r['optimizer_histories_equal'] for r in results)
