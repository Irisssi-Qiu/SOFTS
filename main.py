"""Preview or run the five-seed SOFTS benchmark."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--dataset')
parser.add_argument('--horizon', type=int)
parser.add_argument('--seed', type=int, choices=range(2021, 2026))
parser.add_argument('--execute', action='store_true')
args = parser.parse_args()
configs = json.loads((ROOT / 'configs.json').read_text())
count = 0
for row in configs:
    if args.dataset and row['dataset'] != args.dataset:
        continue
    if args.horizon is not None and row['H'] != args.horizon:
        continue
    for seed in ([args.seed] if args.seed else range(2021, 2026)):
        name = f"{row['dataset']}_H{row['H']}_seed{seed}"
        count += 1
        print(name, flush=True)
        if not args.execute:
            continue
        flags = row['flags']
        data = ROOT / flags['--root_path'] / flags['--data_path']
        if not data.is_file():
            parser.error(f'Missing data file: {data}')
        folder = ROOT / 'runs' / name
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / 'complete').exists():
            continue
        cmd = [sys.executable, '-u', str(ROOT / 'run.py')]
        for key, value in flags.items():
            cmd.append(key)
            if value is not None:
                cmd.append(str(ROOT / value if key == '--root_path' else value))
        with (folder / 'train.log').open('a') as log:
            subprocess.run(cmd, cwd=folder, env=dict(os.environ, SOFTS_SEED=str(seed)),
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        (folder / 'complete').touch()
if not count:
    parser.error('No matching configuration')
