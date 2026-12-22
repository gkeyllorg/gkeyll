"""Summarize paired end-to-end timing and maximum-per-rank peak memory."""
from pathlib import Path
from statistics import median
import json,sys,re
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
summary=[]
def stats(rows,key):
    values=[]
    for row in rows:
        if key=='seconds':value=row[key]
        else:
            values_rank=[rank[key] for rank in row['measurements'] if rank[key] is not None]
            value=max(values_rank) if values_rank else None
        if value is not None:values.append(value)
    return None if not values else dict(median=median(values),minimum=min(values),maximum=max(values),count=len(values))
for path in sorted(root.glob('v??-v??*-results.json')):
    match=re.fullmatch(r'(v\d{2})-(v\d{2})(-reference)?-results.json',path.name)
    if not match:continue
    old,new=match.group(1,2)
    index=int(new[1:]) if int(new[1:])-int(old[1:])==1 else 'All'
    data=json.loads(path.read_text())
    for fixture in sorted({r['fixture'] for r in data}):
        for ranks in [1,3]:
            row=dict(change=index,fixture=fixture,ranks=ranks)
            for side,version in [('before',old),('after',new)]:
                selected=[r for r in data if r['fixture']==fixture and r['ranks']==ranks and r['version']==version and r['repeat']>0 and r['rc']==0]
                assert len(selected)==3,(path,fixture,ranks,version,len(selected))
                row[side]={key:stats(selected,key) for key in ['seconds','host_peak_rss_kib','gpu_peak_mib']}
                row[side]['per_rank_memory']={str(rank):{key:stats([dict(measurements=[next(m for m in r['measurements'] if m['rank']==rank)]) for r in selected],key) for key in ['host_peak_rss_kib','gpu_peak_mib']} for rank in range(ranks)}
                row[side]['jobs']=sorted({r['job'] for r in selected})
                row[side]['nodes']=sorted({r.get('nodes','sai-n01g3 (job 96310)') for r in selected})
            a,b=row['before'],row['after']
            row['timing_ranges_overlap']=a['seconds']['minimum']<=b['seconds']['maximum'] and b['seconds']['minimum']<=a['seconds']['maximum']
            row['host_peak_ranges_overlap']=a['host_peak_rss_kib']['minimum']<=b['host_peak_rss_kib']['maximum'] and b['host_peak_rss_kib']['minimum']<=a['host_peak_rss_kib']['maximum']
            row['gpu_peak_ranges_overlap']=None if not a['gpu_peak_mib'] or not b['gpu_peak_mib'] else a['gpu_peak_mib']['minimum']<=b['gpu_peak_mib']['maximum'] and b['gpu_peak_mib']['minimum']<=a['gpu_peak_mib']['maximum']
            row['speedup']=a['seconds']['median']/b['seconds']['median']
            row['time_saved_percent']=100*(1-b['seconds']['median']/a['seconds']['median'])
            row['host_peak_saved_mib']=(a['host_peak_rss_kib']['median']-b['host_peak_rss_kib']['median'])/1024
            row['gpu_peak_saved_mib']=None if not a['gpu_peak_mib'] or not b['gpu_peak_mib'] else a['gpu_peak_mib']['median']-b['gpu_peak_mib']['median']
            summary.append(row)
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
lines=['# Paired GPU measurements','', 'Rows compare adjacent frozen libraries, except All, which directly compares baseline with the final version. Times include MPI startup, initialization, diagnostics and two ASDEX steps; optimizer runs are geometry-only. One warm-up is excluded; medians use three runs. The supplemental ASDEX reference-map case is geometry-only and uses refined theta counts 6/12 with one/three partitions per block. Host/GPU memory is the maximum per-rank peak, not simultaneous node usage. GPU memory is sampled once per second. Positive savings mean less time/memory; small changes within the observed ranges are not established gains. Three-run ranges are descriptive; overlap/non-overlap is not a statistical significance test.','', '| Change | Case | GPUs | Before s (range) | After s (range) | Observed median time reduction | Observed median host peak reduction MiB | Observed median GPU peak reduction MiB |','|---:|---|---:|---:|---:|---:|---:|---:|']
for row in summary:
    a,b=row['before']['seconds'],row['after']['seconds']
    gpu='unavailable' if row['gpu_peak_saved_mib'] is None else ('unresolved' if row['gpu_peak_ranges_overlap'] else f"{row['gpu_peak_saved_mib']:.1f}")
    lines.append(f"| {row['change']} | {row['fixture']} | {row['ranks']} | {a['median']:.3f} ({a['minimum']:.3f}–{a['maximum']:.3f}) | {b['median']:.3f} ({b['minimum']:.3f}–{b['maximum']:.3f}) | {row['time_saved_percent']:.2f}% | {row['host_peak_saved_mib']:.2f} | {gpu} |")
(root/'measurements.md').write_text('\n'.join(lines)+'\n')
print('Summarized',len(summary),'case comparisons')

# Keep absolute peak-memory measurements and their spread visible alongside deltas.
lines=['# Peak memory measurements','',
'Medians and ranges use three measured runs. Values are maximum per-rank peaks, not simultaneous node usage. Host RSS includes runtime/shared-library pages. GPU memory is sampled per process once per second and summed across devices if a process uses more than one; brief peaks may be missed. Shared compute-node resources and allocator behavior add variation. Raw per-rank summaries are in summary.json.','',
'| Change | Case | GPUs | Host before MiB (range) | Host after MiB (range) | GPU before MiB (range) | GPU after MiB (range) |',
'|---:|---|---:|---:|---:|---:|---:|']
def fmt(stat,scale):
    if stat is None:return 'unavailable'
    return f"{stat['median']/scale:.1f} ({stat['minimum']/scale:.1f}–{stat['maximum']/scale:.1f})"
for row in summary:
    cells=[fmt(row[side][key],scale) for key,scale in [('host_peak_rss_kib',1024),('gpu_peak_mib',1)] for side in ['before','after']]
    lines.append(f"| {row['change']} | {row['fixture']} | {row['ranks']} | "+' | '.join(cells)+' |')
(root/'memory.md').write_text('\n'.join(lines)+'\n')
