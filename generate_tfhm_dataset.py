from pathlib import Path
import argparse
from tfhm_solver import generate

p=argparse.ArgumentParser(description='Generate Ayush TFHM spatiotemporal PyBaMM data')
p.add_argument('--output',type=Path,default=Path('dataset'))
p.add_argument('--tec-root',type=Path,default=Path('.tec-reduced-model'))
p.add_argument('--resolution',type=int,default=1)
p.add_argument('--dt',type=float,default=30.0,help='requested output interval in seconds')
p.add_argument('--overwrite', '--force', action='store_true', help='Force regeneration of existing cases')
a=p.parse_args()
generate(a.output,a.tec_root,a.resolution,a.dt,overwrite=a.overwrite)
