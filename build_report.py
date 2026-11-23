"""Rebuild the HCMUT LaTeX report from the stored experiment records."""
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    report = Path(__file__).resolve().parent / 'reports' / 'report'
    xelatex = shutil.which('xelatex')
    tectonic = shutil.which('tectonic')
    if xelatex:
        commands = [[xelatex, '-no-shell-escape', '-halt-on-error',
                     '-interaction=nonstopmode', 'main.tex']] * 2
    elif tectonic:
        commands = [[tectonic, '--untrusted', 'main.tex']]
    else:
        raise SystemExit(f'Install XeLaTeX or Tectonic and Times New Roman. See {report / "README.md"}.')

    subprocess.run([sys.executable, 'make_tables.py'], cwd=report, check=True)
    for command in commands:
        subprocess.run(command, cwd=report, check=True)
    print(report / 'main.pdf')


if __name__ == '__main__':
    main()
