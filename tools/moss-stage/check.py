"""Compare K90 cold starts with complete, known-good 69-token Q4 traces."""
import argparse
import csv
import re
import runpy
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
REFERENCE = runpy.run_path(str(TOOLS / 'check-moss-decoder.py'))['REFERENCE']
DEFAULT = TOOLS.parent / 'build/moss-core/q4-512/stage-check'


def parse(path):
    text = path.read_text(encoding='utf-8-sig')
    series, index, case = path.stem.split('-')
    pid, mode = re.search(r'^COLD pid=(\d+) case=(\w+)', text, re.M).groups()
    release, wait = re.search(r'RELEASE after encode result=(\w+) wait_ms=(\d+)', text).groups()
    if (case not in ('keep', 'release') or mode != case or int(wait) <= 0
            or release != str(case == 'release').lower() or 'QTE byte comparison OK' not in text
            or 'refiner on qte session, 69 rows' not in text or 'moss core: active=true' not in text
            or 'mode=1 status=0 cached=0' not in text or not text.rstrip().endswith('\nDONE')):
        raise ValueError('incomplete run or incorrect setup')
    runs = re.findall(r'^RUN 0 (.+)$', text, re.M)
    if len(runs) != 1 or re.findall(r'^  step (\d+):', text, re.M) != list('1234'):
        raise ValueError('incomplete steps')
    run = dict(s.split('=', 1) for s in runs[0].split())
    if run['model'] != case or run['vae_path'] != 'v81' or 'vae on v81 DSP:' not in text:
        raise ValueError('incorrect decoder or case')
    steps = re.findall(r'calls=(\d+), rpc_ms=\d+, mapped=42, batches=(\d+), v81=(\d+->\d+), status=(-?\d+), verified=(\d+), replay=(\d+)', text)
    normal = [('42', '0', '1->5', '0', '42', '0')] + [('7', '7', '5->5', '0', '42', '0')] * 3
    status = 'ok' if steps == normal and 'MOSS_DIFF' not in text else 'check-fusion'
    if 'status=-704' in text:
        status = 'fallback-704'
    row = dict(log=path.name, pid=pid, case=case, wait_ms=wait, before=run['before'],
               after=run['after'], fusion=status, latent=run['latent'], pixels=run['pixels'])
    points = {}
    step = 0
    for line in text.splitlines():
        if line.startswith('TRACE '):
            label, value = line[6:].split(' sha256=')
            name, size = label.split(' size=')
            if name in points or not re.fullmatch('[0-9a-f]{64}', value):
                raise ValueError('invalid trace ' + name)
            points[name] = (size, value)
        elif line.startswith('MOSS_INPUT '):
            step += 1
            points[f'step={step} fp16_input'] = line
        elif line.startswith('MOSS_GROUP '):
            name = f'step={step} {line.split()[1]}'
            if name in points:
                raise ValueError('duplicate ' + name)
            points[name] = line
    points.update(latent=run['latent'], pixels=run['pixels'])
    return row, points


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory', type=Path, nargs='?', default=DEFAULT)
    root = ap.parse_args().directory
    runs = root / 'runs'
    refs = {}
    for kind, count in [('base', 14), ('full', 25), ('groups', 57)]:
        row, ref = parse(runs / f'{kind}-01-release.log')
        if (row['latent'], row['pixels']) != REFERENCE or row['fusion'] != 'ok' or len(ref) != count + 2:
            raise ValueError(f'invalid {kind} reference')
        refs[kind] = ref
    for name, value in refs['full'].items():
        if refs['groups'][name] != value or (name in refs['base'] and refs['base'][name] != value):
            raise ValueError('reference disagreement at ' + name)
    failed = False
    pids = set()
    with (root / 'stages.csv').open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=[*row, 'first_difference'])
        writer.writeheader()
        for path in sorted(runs.glob('*.log')):
            try:
                row, points = parse(path)
                if row['pid'] in pids:
                    raise ValueError('duplicate process')
                pids.add(row['pid'])
                key = path.name.split('-')[0]
                ref = refs['base' if key == 'early' else key]
                if list(points) != list(ref):
                    raise ValueError('missing, extra or reordered checkpoints')
                first = next((k for k in ref if ref[k] != points[k]), '')
                writer.writerow(dict(row, first_difference=first))
                if first or row['fusion'] != 'ok':
                    print(path.name, row['fusion'], first, points.get(first))
                    failed = True
            except (ValueError, KeyError, AttributeError) as exc:
                print(path.name, exc)
                writer.writerow(dict(log=path.name, fusion='invalid', first_difference=str(exc)))
                failed = True
    print(len(pids), 'cold starts checked')
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
