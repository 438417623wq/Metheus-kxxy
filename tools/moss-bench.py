"""Inspect numeric MOSS timings offline. --device only reads the named K90 and its benchmark CSV."""
import argparse
import hashlib
import os
import re
import statistics
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERIAL, MODEL, APP = '192.168.1.9:5555', '25102RKBEC', 'dev.kroma.open.kxxy'
APK = ROOT / 'Metheus-kxxy-0.19.3-moss-v81-test.apk'
APK2 = ROOT / 'Metheus-kxxy-0.19.3-moss-v81-test2.apk'
APK3 = ROOT / 'Metheus-kxxy-0.19.3-moss-v81-test3-plus.apk'
TRIAL_TIME = {2: 16, 3: 17, 4: 30, 5: 34, 6: 35}
WIDTH = dict(START=8, CONFIG=6, TEXT=2, REFINE=2, CORE=8, ENCODE=16, STEP=33, BACKBONE=1, DIT=1, DONE=4, ERROR=1)
CODE = {0: 'OK', -701: 'mapping', -702: 'reply', -703: 'nonfinite', -704: 'different',
        -705: 'allocation', -706: 'shape', -707: 'no gain', -708: 'layout/RAM', -709: 'core open'}


def read_device(apk, version=1):
    if version not in (1, 2, 3):
        raise ValueError('Unsupported timing format')
    adb = Path(os.environ['LOCALAPPDATA']) / 'Android/Sdk/platform-tools/adb.exe'

    def read(*args):
        try:
            result = subprocess.run([str(adb), '-s', SERIAL, 'shell', *args], stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, timeout=15, check=False)
        except (OSError, subprocess.TimeoutExpired):
            raise SystemExit('ADB unavailable. Check only the named K90.') from None
        if result.returncode:
            raise SystemExit('Read failed. Check the K90 connection and whether the benchmark has run.')
        return result.stdout.decode('ascii', 'replace').strip()

    def verified(*args):
        if read('getprop', 'ro.product.model') != MODEL:
            raise SystemExit('Device model mismatch. No application data read.')
        return read(*args)

    package = verified('pm', 'path', APP)
    base = next((p[8:] for p in package.splitlines() if re.fullmatch(
        r'package:/data/app/[A-Za-z0-9_~/=.+-]+/base\.apk', p)), None)
    if not base:
        raise SystemExit('No installed base APK for this application.')
    fields = verified('sha256sum', base).split()
    if not fields or not re.fullmatch('[0-9a-fA-F]{64}', fields[0]):
        raise SystemExit('Missing or invalid installed APK digest. No benchmark read.')
    actual = fields[0].lower()
    expected = hashlib.sha256(apk.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit('Installed APK is not this test build. No benchmark read.')
    print(f'K90 model {MODEL}, APK {expected[:12]} verified')
    return verified('cat', f'/sdcard/Android/data/{APP}/cache/moss-perf-v{version}.csv')


def numbers(text):
    for line in text.splitlines():
        if len(line) > 800 or not re.fullmatch(r'[A-Z]+(?:,-?[0-9]{1,20})+', line):
            continue
        name, *values = line.split(',')
        if name not in WIDTH or (len(values) != WIDTH[name] + 1 and not (name == 'STEP' and len(values) in (39, 41))):
            continue
        ts, *data = map(int, values)
        if ts >= 0 and all(-(1 << 63) <= n < (1 << 63) for n in [ts, *data]):
            yield name, ts, data


@dataclass
class Picture:
    start: list
    steps: list = field(default_factory=list)
    events: dict = field(default_factory=dict)
    encodes: list = field(default_factory=list)
    phases: list = field(default_factory=list)
    broken: bool = False

    @property
    def complete(self):
        return (not self.broken and 'ERROR' not in self.events and
                all(k in self.events for k in ('TEXT', 'REFINE', 'DIT', 'DONE')) and
                len(self.steps) == self.start[4] and self.start[4] > 0)

    @property
    def dit(self):
        return self.events['DIT'][0]

    @property
    def checksum(self):
        return self.events['DONE'][2] & 0xffffffff

    @property
    def rows(self):
        if not self.steps:
            return None
        width = len(self.steps[0])
        if any(len(s) != width for s in self.steps):
            return None
        if width == 30:  # v1 only supported the short sequence on the private host
            return 1152 if self.steps[0][3] else None
        if width not in (35, 37) or any(s[-1] != self.steps[0][-1] for s in self.steps):
            return None
        rows = self.steps[0][-1]
        return rows if rows == 1152 or (rows == 1280 and width == 37) else None

    def paired(self):
        # One initial reference/clone/candidate comparison, then three direct
        # comparisons. All four must have succeeded in this same picture.
        if (not self.complete or len(self.steps) != 4 or self.start[:2] != [1, 1] or
                self.rows is None or any(len(s) not in (35, 37) or
                    s[3] != 42 or s[6] or s[9] or
                    s[10] != 42 or s[11] or s[12] or not 4096 <= s[13] <= 32768 or
                    min(s[:2]) <= 0 or not 0 <= s[4] <= 42 for s in self.steps)):
            return None
        first, *rest = self.steps
        choice = first[8]
        if (first[7] != 1 or choice not in TRIAL_TIME or TRIAL_TIME[choice] >= len(first) - 1 or any(first[31:34]) or
                min(*first[14:18], first[30]) <= 0):
            return None
        if len(first) == 37 and (choice >= 5 or any(first[34:36])) and min(first[34:36]) <= 0:
            return None
        if any(s[7] != choice or s[8] != choice or s[31] != 42 or min(s[32:34]) <= 0 or
               s[14:18] != first[14:18] or s[30] != first[30] or s[34:-1] != first[34:-1] for s in rest):
            return None
        reference = first[14]
        candidate = first[TRIAL_TIME[choice]]
        if min(reference, candidate) <= 0:
            return None
        return [(reference, candidate)] + [tuple(s[32:34]) for s in rest]

    def hot_mode(self, *, fixed=True):
        # Exclude initial loading, self-comparison, replays, retries and non-core runs.
        if (not self.complete or 'CORE' in self.events or self.start[0] != 1 or
                (fixed and self.start[3] != 1) or self.start[4] != 4 or self.start[6] != 1 or self.dit <= 0):
            return None
        # Older logs only identified a single unit-strength adapter. Their zero
        # could also mean multiple adapters, or another strength or backbone.
        if self.start[7] != 1 and not (self.start[7] == 0 and self.events.get('BACKBONE') == [4]):
            return None
        if any(e[1] for e in self.encodes) or self.start[2] not in (4, 5, 8):
            return None
        width = len(self.steps[0])
        if (self.rows is None or
                (width == 30 and self.start[3] != 1) or self.start[3] not in (0, 1) or
                (width >= 35 and self.events.get('CONFIG') != [self.start[3]]+[1]*5)):
            return None
        modes = set()
        for s in self.steps:
            if len(s) >= 35 and any(s[31:34]):
                return None
            dsp, rpc, reads, calls, mapped, _, batches, before, after, err, verified, stage, replay, vtcm = s[:14]
            if (dsp <= 0 or rpc <= 0 or reads or err or stage or replay or before != after or
                    calls + 5 * batches != 42 or not 0 <= mapped <= 42):
                return None
            if self.start[1] == 0 and before == 0 and not batches:
                modes.add(0)
            elif (self.start[1] == 1 and before in TRIAL_TIME and TRIAL_TIME[before] < width-1 and
                  (before < 5 or (min(s[34:36]) > 0 and verified == 42)) and 4096 <= vtcm <= 32768 and
                  0 < batches * 6 <= verified <= 42 and verified % 6 == 0 and
                  (batches * 6 <= mapped or (batches == 7 and mapped in (38, 39, 40)))):
                modes.add(before)
            else:
                return None
        return modes.pop() if len(modes) == 1 else None


def pictures(rows):
    current = None
    last = -1
    for name, ts, data in rows:
        if name == 'START':
            if current:
                yield current
            current, last = Picture(data), ts
            continue
        if current is None:
            continue  # detached prewarm, or an older row before wraparound
        if ts < last or ('DIT' in current.events and name not in ('DONE', 'ERROR')):
            current.broken = True
        last = ts
        if name == 'STEP':
            current.phases.append(data[:3])
            current.steps.append(data[3:])
        elif name == 'ENCODE':
            current.encodes.append(data)
        else:
            if name in current.events:
                current.broken = True
            current.events[name] = data
        if name in ('ERROR', 'DONE'):
            yield current
            current = None
    if current:
        yield current


def describe(runs):
    print('All durations in ms. RPC and DSP are nested in DiT. The first verification is excluded from hot runs.')
    for i, run in enumerate(runs, 1):
        st, events = run.start, run.events
        mode = run.hot_mode()
        fmt = {4: 'Q4', 5: 'W5A8', 8: 'Q8'}.get(st[2], f'Q{st[2]}')
        backbone = {4: 'Q4', 5: 'W5A8', 8: 'INT8'}.get(events.get('BACKBONE', [0])[0], 'unknown')
        print(f'#{i} core={st[0]} v81={st[1]} qte={fmt} backbone={backbone} fixed={st[3]} resident={st[6]} adapter={st[7]} hot={mode}')
        if 'CORE' in events:
            print('  resident,rank,mapped,map_error,mode,status,avail_mb,keep', *events['CORE'])
        if 'CONFIG' in events:
            print('  matches seed/sampler/schedule/shift/cfg/size', *events['CONFIG'])
        for e in run.encodes:
            qfmt = {4: 'Q4', 5: 'W5A8', 8: 'Q8'}.get(e[0], f'Q{e[0]}')
            print(f'  {qfmt} status={e[1]} open={e[2]} total={e[9]/1000:.2f} wait={e[4]/1000:.2f} '
                  f'rpc={e[5]/1000:.2f} gdn={e[6]/1000:.2f} attn={e[7]/1000:.2f} hits={e[12]} '
                  f'prefix_hit={e[13]} prefix_tokens={e[14]} prefix_saved={e[15]}')
        if not run.complete:
            print('  INCOMPLETE', len(run.steps), 'steps, error', events.get('ERROR'))
            continue
        if len({len(s) for s in run.steps}) > 1:
            print('  INCOMPLETE mixed timing formats')
            continue
        done = events['DONE']
        sums = [sum(col)/1000 for col in zip(*run.steps)]
        print(f'  text/cache={events["TEXT"]} refine/cache={events["REFINE"]} dit={run.dit} '
              f'rpc={sums[1]:.2f} dsp={sums[0]:.2f} vae={done[1]} gen={done[0]} total={done[3]} latent={run.checksum:08x}')
        if run.phases:
            inp, blocks, head = map(sum, zip(*run.phases))
            print(f'  input={inp} blocks={blocks} head={head} other_dit={run.dit-inp-blocks-head}')
        print('  qkv,attn,out,gate,down', *(round(sums[j], 2) for j in (18,20,21,22,23)))
        print('  nested lin,tr,sm,weight_wait,fill,post', *(round(sums[j], 2) for j in (24,25,26,27,28,29)))
        for ix, item in enumerate(('calls', 'mapped', 'batches', 'before', 'after', 'status', 'verified', 'stage', 'replay', 'vtcm_kb')):
            idx = (3,4,6,7,8,9,10,11,12,13)[ix]
            vals = [s[idx] for s in run.steps]
            value = str(vals[0]) if len(set(vals)) == 1 else '/'.join(map(str, vals))
            print(f'  {item}={value}', end='')
        print()
        if len(run.steps[0]) >= 35:
            print('  rows', *[s[-1] for s in run.steps])
        pairs = run.paired()
        if pairs:
            stock, selected = (sum(col) / 1000 for col in zip(*pairs))
            print(f'  BITWISE PASS 4 x 42 layers at group boundaries. Paired kernel time '
                  f'{stock:.2f} -> {selected:.2f} ms ({(stock-selected)/stock:.2%} less). Excludes host and VAE.')
        for step in run.steps:
            if step[7] == 1:
                values = step[14:18] + step[30:31] + step[34:-1]
                print('  calibration stock/clone/plain/tuned' + ('/pipe' if len(step) > 30 else '') +
                      ('/crew/dma' if len(step) == 37 else ''),
                      *(round(v/1000, 2) for v in values))
            if step[9]:
                print('  status', CODE.get(step[9], f'RPC 0x{step[9] & 0xffffffff:x}'))
                break
    # Separate descriptive throughput from strict paired-seed comparisons.
    groups = {}
    for r in runs:
        mode = r.hot_mode(fixed=False)
        if mode is None:
            continue
        key = (len(r.steps[0]), r.rows, r.start[2], r.start[5], r.start[7], r.events.get('BACKBONE', [0])[0],
               mode, r.steps[0][6], r.steps[0][4])
        groups.setdefault(key, []).append(r)
    for (_, rows, q, turbo, adapter, backbone, mode, batches, mapped), group in groups.items():
        dits = [r.dit for r in group]
        print(f'Warm observations qte={q} backbone={backbone} adapter={adapter} rows={rows} turbo={turbo} mode={mode} batches={batches} mapped={mapped} '
              f'n={len(group)} fixed={sum(r.start[3] for r in group)} '
              f'DiT range={min(dits)}..{max(dits)} median={statistics.median(dits):g} '
              f'total median={statistics.median(r.events["DONE"][3] for r in group):g} ms')
    hot = [r for r in runs if r.hot_mode() is not None]
    def comparison_key(r):
        return r.start[2], r.start[5], r.start[7], r.events.get('BACKBONE', [0])[0], r.rows, len(r.steps[0])

    for config in sorted({comparison_key(r) for r in hot}):
        group = [r for r in hot if comparison_key(r) == config]
        controls = [r for r in group if r.hot_mode() == 0]
        for mode in TRIAL_TIME:
            candidates = [r for r in group if r.hot_mode() == mode]
            if not controls or not candidates:
                continue
            if len({r.checksum for r in controls + candidates}) != 1:
                print('STOP: different latent checksums. Inspect settings and inputs before comparing speeds.')
                continue
            if min(len(controls), len(candidates)) < 2:
                print('Insufficient data: need at least two hot samples on each path.')
                continue
            a, b = (statistics.median(r.dit for r in group_) for group_ in (controls, candidates))
            print(f'qte={config[0]} turbo={config[1]} adapter={config[2]} backbone={config[3]} mode={mode} n={len(controls)}/{len(candidates)} '
                  f'hot DiT median {a:g} -> {b:g} ms (time change {(b-a)/a:+.2%}). Latent checksums agree.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--device', action='store_true')
    source.add_argument('--input', type=Path)
    parser.add_argument('--apk', type=Path)
    version = parser.add_mutually_exclusive_group()
    version.add_argument('--v2', action='store_true', help='Read the second APK and its separate timing file')
    version.add_argument('--v3', action='store_true', help='Read the third APK and its separate timing file')
    args = parser.parse_args()
    v = 3 if args.v3 else 2 if args.v2 else 1
    apk = args.apk or (APK, APK2, APK3)[v-1]
    text = read_device(apk, v) if args.device else args.input.read_text('utf-8-sig')
    rows = list(numbers(text))
    if not rows:
        raise SystemExit('No valid MOSS measurements found.')
    if args.device:
        safe = ''.join(','.join(map(str, (n,t,*v))) + '\n' for n,t,v in rows).encode('ascii')
        folder = ROOT / 'build/performance'
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / ('moss-v81-' + hashlib.sha256(safe).hexdigest()[:12] + '.csv')
        if not path.exists():
            with path.open('xb') as f:
                f.write(safe)
        print(path)
    describe(list(pictures(rows)))


if __name__ == '__main__':
    main()
