"""Generate study figures without modifying the archived evidence."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    out = ROOT / 'outputs' / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CM_OUT=str(out), MPLBACKEND='Agg')
    for i in range(1, 6):
        subprocess.run([sys.executable, str(ROOT / 'Analysis' / f'fig{i}.py')], cwd=ROOT, env=env, check=True)
