"""Measure one solver rank's wall time, host RSS and sampled device memory."""
import json,os,subprocess,sys,threading,time
rank=int(os.environ.get('OMPI_COMM_WORLD_RANK','0'))
start=time.monotonic();samples=[];done=threading.Event()
p=subprocess.Popen(sys.argv[1:])
def sample():
  while not done.is_set():
    try:
      text=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,stderr=subprocess.DEVNULL,timeout=5)
      values=[float(row.split(',')[1]) for row in text.splitlines() if int(row.split(',')[0])==p.pid]
      if values:samples.append([time.monotonic()-start,sum(values)])
    except (ValueError,subprocess.SubprocessError):pass
    done.wait(1)
thread=threading.Thread(target=sample);thread.start()
_,status,usage=os.wait4(p.pid,0);p.returncode=os.waitstatus_to_exitcode(status)
done.set();thread.join()
result=dict(rank=rank,pid=p.pid,returncode=p.returncode,wall_seconds=time.monotonic()-start,host_peak_rss_kib=usage.ru_maxrss,gpu_peak_mib=max((s[1] for s in samples),default=None),gpu_samples=samples)
with open(f'measure-rank{rank}.json','w') as f:json.dump(result,f,indent=2)
sys.exit(p.returncode)
