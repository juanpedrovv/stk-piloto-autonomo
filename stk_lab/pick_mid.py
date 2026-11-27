"""Copia como mid.pt la copia del piloto guardada a mitad de la práctica de refuerzo."""
import glob
import shutil
import sys
from pathlib import Path

d = Path(sys.argv[1])
saves = sorted(glob.glob(str(d / 'rl_*min.pt')))
src = saves[len(saves) // 2] if saves else str(d / 'last.pt')
shutil.copy(src, d / 'mid.pt')
print('piloto intermedio:', src)
