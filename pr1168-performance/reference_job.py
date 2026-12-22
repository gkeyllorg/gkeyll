"""Run a paired geometry-only ASDEX comparison, including split block interiors."""
from pathlib import Path
import subprocess,sys
base=Path('/scratch/gpfs/CSD/manaurer/pr1168-performance')
for script in ['run_bench.py','compare_snapshots.py']:
    subprocess.run(['python3',str(base/script),*sys.argv[1:3],'asdex_reference_geom'],check=True)
