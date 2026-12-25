"""Regression tests for the release log checker. Run with python tools/moss-stage/test_speed.py."""
import contextlib
import csv
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import speed


def example(cached):
    hidden, latent, pixels = speed.REFERENCE['orange']
    lines = ['version=0.19.6', 'FLOW exact', 'PID 123', 'moss qte: opened fmt=2 v81=1 avail=6400MB',
             'refiner on qte session, 69 rows', 'text refiner · 0.15s', f'CACHE read key {cached}',
             'moss core: active=true', 'acquire K2 including adapters 500 ms']
    for i in range(4):
        check = not cached and not i
        lines.extend([f'moss: blocks 1024 ms, pack=true, reads={42 if not i else 0}, calls={42 if check else 7}, '
                      f'rpc_ms=950, mapped=42, batches={0 if check else 7}, v81={1 if check else 5}->5, '
                      f'status=0, verified=42, replay=0, vtcm_kb=8192',
                      f'  step {i + 1}: 1.05s'])
    lines.extend(['ART hit=false', 'vae on v81 DSP:',
                  'RUN 0 model=orange core=true eligible=true vae_path=v81 encode=1000 sample=5000 '
                  f'vae=400 total=6400 latent={latent} pixels={pixels}',
                  f'TEXT 0 tokens=69 sha={hidden}', 'DONE'])
    return '\n'.join(lines) + '\n'


class SpeedTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / 'runs').mkdir()
        self.path = self.root / 'runs' / 'control01.log'

    def test_actual_checks(self):
        for cached in (0, 5):
            self.path.write_text(example(cached), encoding='utf-8')
            row, = speed.parse(self.path)
            self.assertEqual(row['acquire_first'], 1524)
            self.assertEqual(row['cached_mode'], cached)
            self.assertFalse(row['mismatch'])

    def test_reports_both_failures_and_exits_nonzero(self):
        _, latent, pixels = speed.REFERENCE['orange']
        self.path.write_text(example(5).replace(latent, '0' * 64), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'latent'):
            list(speed.parse(self.path))
        self.path.with_name('final01.log').write_text(example(5).replace(pixels, '1' * 64), encoding='utf-8')
        with patch.object(sys, 'argv', ['speed.py', str(self.root)]), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as result:
                speed.main()
        self.assertEqual(result.exception.code, 1)
        with (self.root / 'pictures.csv').open(encoding='utf-8-sig', newline='') as f:
            self.assertEqual([row['mismatch'] for row in csv.DictReader(f)], ['latent', 'pixels'])


if __name__ == '__main__':
    unittest.main()
