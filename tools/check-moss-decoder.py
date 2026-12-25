"""Verify the K90 DecoderBench switch and fallback runs and export per-picture data."""
import argparse
import csv
import re
from pathlib import Path


DEFAULT = Path(__file__).resolve().parents[1] / 'build/moss-core/q4-512/decoder-check'
SEQUENCES = {'switch': 'q4 i8 encode q4 q4', 'fallback': 'q4 cold fallback i8 fallback stock encode q4'}
# Approved 69-token Q4 fixture, seed 12345, uni_pc/normal with v81 VAE.
REFERENCE = ('4312eb3654ce648e60034585c005c3510fb45cb70f843554f792c9d9b1f16fc8',
             '6b5815b15787d632c7d991fec9426a0f298b341eeea4b8bd936fa2fc0b6b6680')


def read_run(path, sequence):
    log = path.read_text(encoding='utf-8-sig')
    checks = re.findall(r'CHECK avail_input=4200 model=(\w+) decoderEligible=(\w+)', log)
    q4 = ('engine', 'true')
    if checks != [q4, ('engine_i8', 'false'), q4, ('engine_w4a8', 'false')]:
        raise ValueError(f'{path.name}: unexpected admission decisions')
    if ('RELEASE after encode result=true' not in log or 'RELEASE before encode result=true' not in log
            or log.count('QTE byte comparison OK') != 2):
        raise ValueError(f'{path.name}: missing QTE release or comparison')
    parts = re.split(r'^START ', log, flags=re.M)[1:]
    if len(parts) != len(sequence) or not log.rstrip().endswith('DONE'):
        raise ValueError(f'{path.name}: incomplete run')
    for i, (name, part) in enumerate(zip(sequence, parts)):
        where = f'{path.name} picture {i} ({name})'
        lines = re.findall(fr'^RUN {i} (.*)$', part, re.M)
        if not part.startswith(f'{i} {name} ') or len(lines) != 1 or re.findall(r'^  step (\d+):', part, re.M) != list('1234'):
            raise ValueError(f'{where}: incomplete picture or wrong order')
        d = dict(pair.split('=', 1) for pair in lines[0].split())
        eligible = name not in ('stock', 'i8')
        decoder = 'v81' if eligible else 'stock'
        marker = 'vae on v81 DSP:' if eligible else 'vae on the DSP:'
        if (d['model'] != name or d['eligible'] != str(eligible).lower() or d['vae_path'] != decoder
                or marker not in part or (name in ('fallback', 'i8', 'stock') and d['core'] != 'false')):
            raise ValueError(f'{where}: incorrect engine or decoder')
        if name == 'fallback' and ('FIXED admission=4200' not in part or 'reused moss engine (1152 rows)' not in part):
            raise ValueError(f'{where}: missing controlled stock Q4 checkout')
        if name == 'i8' and 'moss core: stock (memory:' not in part:
            raise ValueError(f'{where}: INT8 memory fallback not exercised')
        if name == 'stock' and 'moss core: stock' in part:
            raise ValueError(f'{where}: expected MossCore bypass')
        if (i == 0 or name == 'encode') and 'refiner on qte session' not in part:
            raise ValueError(f'{where}: QTE refiner not exercised')
        if eligible and (d['latent'], d['pixels']) != REFERENCE:
            raise ValueError(f'{where}: Q4 checksum mismatch')
        b, t, m = map(int, d['before'].split(','))
        e, u, n = map(int, d['after'].split(','))
        if min(b, e, m, n) <= 0 or min(t, u) < 0 or sum(int(d[k]) for k in ('encode', 'sample', 'vae')) != int(d['total']):
            raise ValueError(f'{where}: missing readings or inconsistent timing')
        states = sorted(set(re.findall(r'v81=\d+->\d+, status=(-?\d+)', part)))
        if any(state != '0' for state in states):
            print(f'WARNING {where}: fusion status {states}')
        yield dict(run=path.stem, index=i, model='INT8' if name == 'i8' else 'Q4', case=name,
                   admission_override_mb=4200 if name == 'fallback' else '', core=d['core'],
                   fusion_status='/'.join(states), decoder_eligible=d['eligible'], decoder=decoder,
                   encode_ms=d['encode'], sample_ms=d['sample'], vae_ms=d['vae'], total_ms=d['total'],
                   battery_start_c=b/10, battery_end_c=e/10, thermal_start=t, thermal_end=u,
                   available_start_mb=m, available_end_mb=n, latent_sha256=d['latent'], pixels_sha256=d['pixels'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default=DEFAULT, help='Folder with switch.log and fallback.log')
    folder = parser.parse_args().directory
    try:
        rows = [row for name, seq in SEQUENCES.items() for row in read_run(folder / f'{name}.log', seq.split())]
        for key in ('latent_sha256', 'pixels_sha256'):
            hashes = {r[key] for r in rows if r['model'] == 'INT8'}
            if len(hashes) != 1 or not re.fullmatch('[a-f0-9]{64}', next(iter(hashes))):
                raise ValueError(f'INT8 {key} mismatch')
        with (folder / 'pictures.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print('PASS decoder selection:', len(rows), 'pictures,', sum(r['decoder'] == 'v81' for r in rows), 'v81 decodes')


if __name__ == '__main__':
    main()
