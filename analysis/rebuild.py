"""Run with --sources to reconstruct the analysis."""
from pathlib import Path
import sys,os,subprocess,argparse
ap=argparse.ArgumentParser()
ap.add_argument('--sources',action='store_true',help='Fetch public inputs and rerun original plus matched study')
ap.add_argument('--paper',action='store_true',help='Regenerate the manuscript using Tectonic')
ap.add_argument('--audit',action='store_true',help='Verify the PDF and statistical outputs')
args=ap.parse_args()
if not args.sources or args.paper or args.audit:ap.error('Use --sources to reconstruct the analytical inputs and results')
root=Path(__file__).resolve().parent
if 'LANG50_WORK' not in os.environ:
    os.environ['LANG50_WORK']=str(root.parent.parent/'work'/'lang50' if root.parent.name=='outputs' else root.parent/'lang50-private-inputs')
for v in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[v]='1'
def run(p):
    print('Running',p,flush=True)
    subprocess.run([sys.executable,'-B','-X','utf8',p+'.py'],cwd=root,check=True)
if args.sources:
    for script in ['original','merged','s6_check','inputs','score','analysis','robust','holdout','direction','lens','drop5','rating_sources']:
        run(script)
for script in ['verify','balance','lens_stats']:
    run(script)
if args.sources:
    subprocess.run([sys.executable,'-B','influence_v2.py','--source'],cwd=root,check=True)
else:
    run('influence_v2')
run('plot_rating')
