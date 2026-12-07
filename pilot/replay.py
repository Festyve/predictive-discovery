"""Analyze saved activations and decoded samples. Does not load models or contact the network."""
import os,sys,subprocess
from pathlib import Path
base=Path(__file__).resolve().parent
env=dict(os.environ,OPENBLAS_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="2")
for module in ('probes','evaluate','followup_stats','robustness','check'):
    subprocess.run([sys.executable,str(base/(module+'.py'))],check=True,cwd=base,env=env)
