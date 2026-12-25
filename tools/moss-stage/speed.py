"""Validate release SpeedBench logs against the 0.19.6 seed-12345 fixtures.

Run from the repo root. Each process gets a log ending in DONE. Keep builds
in separate device directories so that verified modes never cross builds.
"""
import argparse
import csv
from pathlib import Path
import re
from statistics import median

DEFAULT = Path(__file__).resolve().parents[2] / 'build/moss-core/q4-512/release-speed'
# Text hidden, latent, and RGBA SHA-256 from speed-1907/runs/base1.log.
REFERENCE = {
    'black': ('e51d052359b66ed8778f503999da7a3c7f2ef9ed07cc2f814d2aaa9c31f8ac59',
              '24d0331531134cb8bad4b6da84437e84aa59fbba21ef805deb897016816d4a6f',
              '0f0bd11a4e769525657feb32bc146709aace2dcf06062a462a4aad49fbec2f0f'),
    'orange': ('1b291cb68907554d6c568773bf784a6088246de18109ef620e2c17821315d48f',
              '4312eb3654ce648e60034585c005c3510fb45cb70f843554f792c9d9b1f16fc8',
              '6b5815b15787d632c7d991fec9426a0f298b341eeea4b8bd936fa2fc0b6b6680'),
    'red': ('cfae2f1633b4c3b89124a837be9fd10ae218b076e935c6335ea9d2ccdfa9530f',
              '328de0850c988c8a19ebb277a5da2c3c7af4661451985e7a2d24b51b8cd20deb',
              'bacfef0ade66d09eeca63d5ae631e0dd8f629889917c6aadbde41943c97c8438'),
    'white': ('2a3d646bb8011ab41749390c26a16288de12fb66dcd02015a9056f3ce012cdb4',
              'd18ce2273f1129c736db8ba7818549e6f6d44b3e59e6b60e08862ed828519be2',
              '4fadd915896ea85ad85441c950003020c7663130250ff6471ea1cac6d0f20de3'),
}


def fields(s):
    return dict(item.split('=', 1) for item in s.split())


def parse(path, *, report=False):
    text = path.read_text(encoding='utf-8-sig')
    if not text.rstrip().endswith('\nDONE') or any(t in text for t in (
            'MOSS_DIFF', 'MOSS_GROUP', 'status=-', 'FATAL', 'Exception', 'skipped step', 'moss coarse step:')):
        raise ValueError('incomplete or unexpected path')
    version = re.search(r'^version=(\S+)', text, re.M)[1]
    pid = re.search(r'^PID (\d+)', text, re.M)[1]
    flow = re.search(r'^FLOW (exact|tea|coarse|turbo4)$', text, re.M)[1]
    cached = int(re.search(r'^CACHE read \S+ (\d+)$', text, re.M)[1])
    if 'moss qte: opened fmt=2 ' not in text or 'v81=1 avail=' not in text:
        raise ValueError('missing Q4 encoder')
    seen = {}
    previous = 0
    for i, match in enumerate(re.finditer(r'^RUN (\d+) (.+)\nTEXT (\d+) tokens=69 sha=([0-9a-f]{64})$', text, re.M)):
        section = text[previous:match.start()]
        previous = match.end()
        number, result, token_index, hidden = match.groups()
        r = fields(result)
        key = r['model']
        art = fields(re.search(r'^ART (.+)$', section, re.M)[1])
        hit = art['hit'] == 'true'
        if (int(number) != i or token_index != number or hit != (key in seen) or
                hit != ('reused moss (decoupled)' in section) or hit != ('reused moss-refine (decoupled)' in section)
                or (not hit and 'refiner on qte session, 69 rows' not in section)
                or (i > 0) != ('reused moss engine (1152 rows)' in section)):
            raise ValueError(f'cache or index at {i}')
        if (r['core'] != 'true' or r['eligible'] != 'true' or r['vae_path'] != 'v81'
                or 'vae on v81 DSP:' not in section or 'moss core: active=true' not in section):
            raise ValueError(f'engine at {i}')
        actual = hidden, r['latent'], r['pixels']
        compare = ('hidden',) if flow == 'turbo4' else ('hidden', 'latent', 'pixels')
        mismatches = [name for name, value, expected in zip(compare, actual, REFERENCE[key])
                      if value != expected]
        if seen.setdefault(key, actual) != actual:
            mismatches.append('repeat')
        if mismatches and not report:
            raise ValueError(f'hash at {i} ({key}): {",".join(mismatches)}')
        steps = re.findall(r'moss: blocks (\d+) ms, .*? reads=(\d+), calls=(\d+), rpc_ms=(\d+), mapped=42, '
                           r'batches=(\d+), v81=(\d+)->(\d+), status=0, verified=42, replay=0', section)
        if (len(steps) != 4 or section.count('moss: blocks ') != 4
                or re.findall(r'^  step (\d+):', section, re.M) != list('1234')):
            raise ValueError(f'incomplete or failed steps at {i}')
        mode = '5' if flow != 'turbo4' else steps[0][6]
        for j, (_, reads, calls, _, batches, begin, end) in enumerate(steps):
            check = not (cached or i or j)
            if (mode not in '234567' or end != mode or (cached and cached != int(mode))
                    or (calls, batches, begin) != (('42', '0', '1') if check else ('7', '7', mode))
                    or ((i or j) and reads != '0')):
                raise ValueError(f'fusion at {i}/{j}')
        if int(r['total']) != sum(int(r[k]) for k in ('encode', 'sample', 'vae')):
            raise ValueError(f'elapsed time at {i}')
        ref = round(1000 * float(re.search(r'text refiner · ([0-9.]+)s', section)[1]))
        acquire = int(re.search(r'acquire K2 including adapters (\d+) ms', section)[1])
        stage = ('repeat' if hit else 'warm') if i else ('restart' if cached else 'calibrate')
        yield dict(log=path.stem, pid=pid, version=version, flow=flow, index=i, stage=stage,
                   mismatch=','.join(mismatches), cached_mode=cached,
                   acquire_first=acquire + int(steps[0][0]),
                   refiner=ref, acquire=acquire, first=int(steps[0][0]), missing=int(steps[0][1]),
                   first_rpc=int(steps[0][3]), blocks=sum(int(s[0]) for s in steps),
                   hidden=hidden, **art, **r)
    if not seen or text[previous:].strip() != 'DONE':
        raise ValueError('missing result or trailing records')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=DEFAULT)
    args = parser.parse_args()
    rows = []
    for path in sorted((args.directory / 'runs').glob('*.log')):
        try:
            # Keep all completed runs visible even if one output drifted. Fail
            # the command below and label mixed timings as diagnostic only.
            rows.extend(parse(path, report=True))
        except (KeyError, TypeError, ValueError) as err:
            raise SystemExit(f'{path}: {err}') from err
    if not rows:
        raise SystemExit('no logs')
    with (args.directory / 'pictures.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    failed = [r for r in rows if r['mismatch']]
    for r in failed:
        print(f'FAIL {r["log"]} picture {r["index"]} ({r["model"]}): {r["mismatch"]}')
    print(f'{len(rows)} pictures, {len(set(r["pid"] for r in rows))} PIDs, {len(failed)} hash failures '
          '(turbo4 checks text and repeat only)')
    keys = ('encode', 'refiner', 'acquire', 'first', 'acquire_first', 'first_rpc', 'missing', 'sample', 'vae', 'total')
    if failed:
        print('Diagnostic timings include mismatched pictures. Do not use for release decisions.')
    print('series stage count failed', *keys)
    groups = {}
    for row in rows:
        tag = re.match(r'[a-zA-Z]+', row['log'])[0]
        groups.setdefault((tag, row['stage']), []).append(row)
    for group, pictures in sorted(groups.items()):
        print(*group, len(pictures), sum(bool(r['mismatch']) for r in pictures),
              *(median(int(r[key]) for r in pictures) for key in keys))
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
