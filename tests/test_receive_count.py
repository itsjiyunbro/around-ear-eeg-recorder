import sys,unittest,tempfile,csv,ast
from pathlib import Path
from unittest.mock import patch

RECORDER = Path(sys.argv[1])
sys.path.insert(0, str(RECORDER))
sys.dont_write_bytecode = True
from rec.eeg import EegRecorder
from rec.thinkgear import raw_packet
from rec import clock

class ScriptedSource:
    name = 'test source'
    def __init__(self, chunks, timer):
        self.chunks = iter(chunks); self.timer = timer; self.recorder = None
    def read(self):
        try:
            timestamp, count = next(self.chunks)
        except StopIteration:
            self.recorder._halt.set()
            return b''
        self.timer[0] = timestamp
        return b''.join(raw_packet(i % 100) for i in range(count))
    def close(self): pass

class ReceiveCountTests(unittest.TestCase):
    def recorded(self, chunks):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        timer = [0.0]
        source = ScriptedSource(chunks, timer)
        rec = EegRecorder(source, Path(tmp.name))
        source.recorder = rec
        self.timer = timer
        self.clock_patch = patch.object(clock, 'now', side_effect=lambda: timer[0])
        self.clock_patch.start(); self.addCleanup(self.clock_patch.stop)
        rec.run()
        return rec, Path(tmp.name)

    def test_counts_samples_not_short_window_extrapolation(self):
        rec, _ = self.recorded([(10.0, 10), (10.331, 194)])
        self.assertEqual(rec.samples_last_second(), 204)

    def test_one_second_boundary_and_silence(self):
        rec, _ = self.recorded([(10.0, 10), (10.8, 194)])
        self.timer[0] = 11.0
        self.assertEqual(rec.samples_last_second(), 194)
        self.timer[0] = 11.8
        self.assertEqual(rec.samples_last_second(), 0)

    def test_more_than_fifty_reads_are_counted(self):
        rec, _ = self.recorded([(10.0 + i / 100, 1) for i in range(75)])
        self.assertEqual(rec.samples_last_second(), 75)

    def test_raw_samples_and_csv_are_preserved(self):
        rec, d = self.recorded([(10.0, 10), (10.8, 194)])
        self.assertEqual(rec.n_samples, 204)
        with (d / 'eeg_raw.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 204)
        self.assertEqual([int(r['sample']) for r in rows], list(range(204)))

    def test_display_uses_one_second_count_and_refresh(self):
        tree = ast.parse((RECORDER / 'record.py').read_text(encoding='utf-8-sig'))
        tick = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_tick')
        self.assertTrue(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                            and n.func.attr == 'after' and isinstance(n.args[0], ast.Constant)
                            and n.args[0].value == 1000 for n in ast.walk(tick)))
        source = (RECORDER / 'record.py').read_text(encoding='utf-8-sig')
        self.assertIn('samples_last_second()', source)
        self.assertIn('최근 1초 EEG 수신:', source)
        self.assertNotIn('EEG {rate:.0f} Hz', source)

if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]], verbosity=2)
