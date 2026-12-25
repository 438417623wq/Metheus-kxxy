"""Local synthetic checks only. No phone or actual model is required."""
import contextlib
import importlib
import io
import unittest
from unittest import mock

bench = importlib.import_module('moss-bench')


def sample(mode=0, checksum=-1, dit=5800):
    p = bench.Picture([1, int(bool(mode)), 4, 1, 4, 1, 1, 1])
    p.events = dict(TEXT=[2, 1], REFINE=[1, 1], DIT=[dit], DONE=[dit+500, 440, checksum, dit+550])
    for _ in range(4):
        b = 7 if mode else 0
        p.steps.append([1220000, 1350000, 0, 42-5*b, 42, 0, b, mode, mode, 0, b*6, 0, 0, 8192] + [0]*16)
    return p


def output(pics):
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        bench.describe(pics)
    return buf.getvalue()


def r2(mode=4, paired=False):
    p = sample(mode)
    p.events['CONFIG'] = [1] * 6
    for i, s in enumerate(p.steps):
        s[4] = 38 if mode else 39
        s.extend([0, 0, 0, 0, 1152])
        if mode:
            s[14:18] = [1500000, 1550000, 1450000, 1400000]
            s[30] = 1350000
        if paired:
            s[3], s[6] = 42, 0
            if not i:
                s[2], s[7] = 42, 1
            else:
                s[31:34] = [42, 1600000, 1450000]
    return p


def roundtrip(p):
    rows = [('START', 0, p.start), ('CONFIG', 1, p.events['CONFIG']),
            ('TEXT', 2, p.events['TEXT']), ('REFINE', 3, p.events['REFINE'])]
    rows.extend(('STEP', 4+i, [10, 1400, 8] + s) for i, s in enumerate(p.steps))
    if 'BACKBONE' in p.events:
        rows.append(('BACKBONE', 8, p.events['BACKBONE']))
    rows += [('DIT', 9, p.events['DIT']), ('DONE', 10, p.events['DONE'])]
    raw = '\n'.join(','.join(map(str, (e,t,*v))) for e,t,v in rows)
    return next(bench.pictures(bench.numbers(raw)))


def r3(mode=5, paired=False):
    p = r2(mode, paired)
    for s in p.steps:
        s[34:34] = [1250000, 1200000]
    return p


class TestBench(unittest.TestCase):
    def test_standalone_q4_is_measured_separately_from_adapter_runs(self):
        standalone = r3(5)
        standalone.start[7] = 0
        self.assertIsNone(roundtrip(standalone).hot_mode())
        standalone.events['BACKBONE'] = [4]
        standalone.start[2] = 8
        self.assertEqual(5, roundtrip(standalone).hot_mode())
        adapter = r3(0)
        adapter.start[2] = 8
        adapter.events['BACKBONE'] = [4]
        report = output([roundtrip(p) for p in (standalone, standalone, adapter, adapter)])
        self.assertIn('qte=Q8 backbone=Q4', report)
        self.assertNotIn('hot DiT median', report)
        standalone.events['BACKBONE'] = [5]
        self.assertIsNone(roundtrip(standalone).hot_mode())

    def test_long_sequences_have_independent_audits_and_timings(self):
        audit, hot, short = r3(5, paired=True), r3(5), r3(5)
        for p in (audit, hot):
            for s in p.steps:
                s[-1] = 1280
        self.assertIsNotNone(roundtrip(audit).paired())
        self.assertEqual(5, roundtrip(hot).hot_mode())
        report = output([audit, hot, short])
        self.assertEqual(2, report.count('Warm observations'))
        self.assertIn('rows=1280', report)
        audit.steps[2][-1] = 1152
        self.assertIsNone(audit.paired())
        for s in hot.steps:
            s[-1] = 1408
        self.assertIsNone(hot.hot_mode())

    def test_v3_calibration_and_new_modes_do_not_cross_versions(self):
        for mode, timing in [(4, 1350000), (5, 1250000), (6, 1200000)]:
            audit = roundtrip(r3(mode, paired=True))
            self.assertEqual((1500000, timing), audit.paired()[0])
            self.assertIsNone(audit.hot_mode(fixed=False))
            self.assertIn('/crew/dma', output([audit]))
            hot = roundtrip(r3(mode))
            self.assertEqual(mode, hot.hot_mode())
            self.assertIsNone(hot.paired())
            audit.steps[-1][34] += 1
            self.assertIsNone(audit.paired())
        for mode in (5, 6, 7):
            self.assertIsNone(roundtrip(r2(mode, paired=True)).paired())
            self.assertIsNone(roundtrip(r2(mode)).hot_mode())
        p = r3(6, paired=True)
        p.steps[0][34] = 0
        self.assertIsNone(roundtrip(p).paired())

    def test_mixed_seeds_are_reported_separately_without_speedup(self):
        pics = [r3(5), r3(5), r3(5, paired=True)]
        for p in pics:
            p.start[3] = p.events['CONFIG'][0] = 0
            self.assertIsNone(p.hot_mode())
        report = output([roundtrip(p) for p in pics])
        self.assertIn('n=2 fixed=0', report)
        self.assertNotIn('hot DiT median', report)
        for i in range(1, 6):
            p = r3(5)
            p.events['CONFIG'][i] = 0
            self.assertIsNone(p.hot_mode(fixed=False))

    def test_v2_pairs_all_choices_and_keeps_audit_out_of_hot_set(self):
        for mode, trial in ((2, 1450000), (3, 1400000), (4, 1350000)):
            p = roundtrip(r2(mode, paired=True))
            self.assertEqual([(1500000, trial)] + [(1600000, 1450000)]*3, p.paired())
            self.assertIsNone(p.hot_mode())
            report = output([p])
            self.assertIn('BITWISE PASS 4 x 42', report)
            self.assertIn('input=40 blocks=5600 head=32 other_dit=128', report)
            self.assertIn(f'6300.00 -> {4350+trial/1000:.2f}', report)

    def test_v2_incomplete_or_mismatched_control_is_never_a_pass(self):
        for step, index, val in ((0, 7, 4), (0, 31, 42), (0, 15, 0), (1, 8, 3), (1, 14, 99),
                                 (2, 9, -704), (2, 10, 36), (2, 13, 4095), (2, 31, 36),
                                 (3, 12, 1), (3, 32, 0), (3, 33, 0), (3, 34, 1280)):
            p = r2(paired=True)
            p.steps[step][index] = val
            self.assertNotIn('BITWISE PASS', output([roundtrip(p)]), (step, index, val))
        p = r2(paired=True)
        p.steps.pop()
        self.assertIsNone(roundtrip(p).paired())

    def test_v2_hot_measurement_requires_config_and_no_audit_or_mix(self):
        for mode in (0, 2, 3, 4):
            p = roundtrip(r2(mode))
            self.assertEqual(mode, p.hot_mode())
            self.assertIsNone(p.paired())
        for index, value in ((31, 42), (32, 1), (33, 1), (34, 1280)):
            p = r2()
            p.steps[0][index] = value
            self.assertIsNone(roundtrip(p).hot_mode())
        for i in range(6):
            p = r2()
            p.events['CONFIG'][i] = 0
            self.assertIsNone(roundtrip(p).hot_mode())
        p = r2()
        p.steps[2] = p.steps[2][:30]
        self.assertIn('mixed timing formats', output([roundtrip(p)]))
        self.assertIsNone(roundtrip(p).hot_mode())

    def test_rejects_non_numeric_and_unexpected_fields(self):
        raw = 'OTHER,1,2\nERROR,1,2,3\nTEXT,0,abc,1\nERROR,1,-99\nDIT,2,9999999999999999999999\n'
        self.assertEqual([('ERROR', 1, [-99])], list(bench.numbers(raw)))

    def test_qte_encode_layout_includes_prefix_cache_metrics_and_w5a8(self):
        values = [5, 0, 12, 8000, 23000, 42000, 31000, 19000, 21000, 160000, 28, 12000000, 30, 1, 18, 24]
        rows = list(bench.numbers('ENCODE,100,' + ','.join(map(str, values))))
        self.assertEqual([('ENCODE', 100, values)], rows)
        p = sample()
        p.start[2] = 5
        self.assertEqual(0, p.hot_mode())

    def test_only_verified_batches_admitted(self):
        for mode in (0, 2, 3):
            self.assertEqual(mode, sample(mode).hot_mode())
        for index, value in [(0, 0), (2, 42), (3, 8), (4, 41), (6, 6), (7, 1), (8, 0),
                             (9, -707), (10, 36), (11, 3), (12, 1), (13, 0)]:
            p = sample(3)
            p.steps[-1][index] = value
            self.assertIsNone(p.hot_mode(), (index, value))
        p = sample(3)
        for s in p.steps:
            s[4] = 38
        self.assertEqual(3, p.hot_mode())
        for s in p.steps:
            s[3], s[4], s[6], s[10] = 12, 40, 6, 36
        self.assertEqual(3, p.hot_mode())
        p.events['CORE'] = [0]*8
        self.assertIsNone(p.hot_mode())

    def test_real_csv_layout_and_incomplete_pictures(self):
        p = sample(2)
        rows = [('START', 0, p.start), ('ERROR', 2, [-99]), ('START', 10, p.start),
                ('TEXT', 11, [3, 1]), ('REFINE', 12, [1, 1])]
        rows.extend(('STEP', 13+i, [10, 1400, 8] + s) for i, s in enumerate(p.steps))
        rows += [('DIT', 19, [5800]), ('DONE', 20, p.events['DONE']), ('START', 30, p.start)]
        raw = '\n'.join(','.join(map(str, (e,t,*v))) for e,t,v in rows)
        runs = list(bench.pictures(bench.numbers(raw)))
        self.assertEqual([None, 2, None], [r.hot_mode() for r in runs])
        self.assertIn('latent=ffffffff', output(runs))

    def test_does_not_claim_speedup_for_mismatch_or_fallback(self):
        pics = [sample(), sample(), sample(2, dit=5500), sample(2, dit=5300)]
        self.assertIn('5800 -> 5400', output(pics))
        pics[-1].events['DONE'][2] = 42
        self.assertIn('STOP:', output(pics))
        self.assertNotIn('hot DiT median', output(pics))
        pics[-1].steps[1][9] = -704
        self.assertNotIn('hot DiT median', output(pics))
        pics[-2].start[2] = 8
        self.assertNotIn('hot DiT median', output(pics))

    @mock.patch.dict('os.environ', {'LOCALAPPDATA': 'mock'})
    @mock.patch.object(bench.subprocess, 'run')
    def test_device_mismatch_stops_before_app_access(self, run):
        run.return_value = mock.Mock(returncode=0, stdout=b'not-target\n')
        with self.assertRaises(SystemExit):
            bench.read_device(bench.APK)
        self.assertEqual(1, run.call_count)
        self.assertEqual(['-s', bench.SERIAL, 'shell', 'getprop', 'ro.product.model'], run.call_args.args[0][1:])

    @mock.patch.dict('os.environ', {'LOCALAPPDATA': 'mock'})
    @mock.patch.object(bench.subprocess, 'run')
    def test_wrong_apk_and_replaced_device_stop_before_logs(self, run):
        model = bench.MODEL.encode('ascii')
        base = b'package:/data/app/abc/base.apk'
        apk = mock.Mock()
        apk.read_bytes.return_value = b'r2'
        sha = bench.hashlib.sha256(b'r2').hexdigest().encode('ascii')
        for rows in ([model, base, b'wrong'], [model, base, model, b'0'*64],
                     [model, base, model, sha, b'wrong']):
            run.reset_mock()
            run.side_effect = [mock.Mock(returncode=0, stdout=r) for r in rows]
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                bench.read_device(apk, 2)
            self.assertEqual(len(rows), run.call_count)
            self.assertFalse(any('cat' in c.args[0] for c in run.call_args_list))
        run.side_effect = [mock.Mock(returncode=0, stdout=r) for r in [model,base,model,sha,model,b'DIT,1,2']]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual('DIT,1,2', bench.read_device(apk, 2))
        self.assertTrue(run.call_args.args[0][-1].endswith('/cache/moss-perf-v2.csv'))

    @mock.patch.dict('os.environ', {'LOCALAPPDATA': 'mock'})
    @mock.patch.object(bench.subprocess, 'run')
    def test_every_read_is_guarded_and_only_performance_file_is_read(self, run):
        apk = mock.Mock()
        apk.read_bytes.return_value = b'test'
        model = bench.MODEL.encode('ascii')
        sha = bench.hashlib.sha256(b'test').hexdigest().encode('ascii')
        rows = [model, b'package:/data/app/abc/base.apk', model, sha, model, b'ERROR,1,2']
        run.side_effect = [mock.Mock(returncode=0, stdout=r) for r in rows]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual('ERROR,1,2', bench.read_device(apk))
        commands = [c.args[0][4:] for c in run.call_args_list]
        self.assertEqual([['getprop', 'ro.product.model']]*3, commands[::2])
        self.assertEqual([['pm', 'path', bench.APP], ['sha256sum', '/data/app/abc/base.apk'],
                          ['cat', f'/sdcard/Android/data/{bench.APP}/cache/moss-perf-v1.csv']], commands[1::2])


if __name__ == '__main__':
    unittest.main()
