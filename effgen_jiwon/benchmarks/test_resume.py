"""Checkpoint integration tests; all model calls are mocked in child processes."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parent

def records(path):
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


class ResumeTest(unittest.TestCase):
    def test_interrupt_recovery_and_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cases = root / 'cases.jsonl'
            cases.write_text(''.join(json.dumps(dict(id=i, task=task, expected='ok')) + '\n'
                                     for i, task in enumerate(['fast', 'recover', 'ordinary', 'fail', 'timeout'])))
            driver = root / 'driver.py'
            driver.write_text('import sys\nsys.path.insert(0,' + repr(str(ROOT)) + ')\nimport run_benchmark\nrun_benchmark.BOOTSTRAP = ' + repr('''
import json, os, sys, time
from pathlib import Path
task = sys.argv[2]
with Path(os.environ['MOCK_CALLS']).open('a') as f:
    f.write(json.dumps(dict(task=task,pid=os.getpid()))+'\\n')
print('trace: '+task,flush=True)
time.sleep(10 if task in ['recover','timeout'] else .03)
Path(sys.argv[sys.argv.index('-o')+1]).write_text(json.dumps(dict(success=task!='fail',output='ok' if task!='fail' else 'bad')))
''') + '\nrun_benchmark.main()\n')
            calls = root / 'calls.jsonl'
            env = dict(os.environ, MOCK_CALLS=str(calls))
            command = [sys.executable, str(driver), str(cases), '--out', str(root/'runs'),
                       '--workers', '2', '--timeout', '.7', '--progress-interval', '.05']
            first = subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                deadline = time.monotonic() + 8
                folder = None
                while time.monotonic() < deadline:
                    folders = list((root/'runs').glob('*/summary.jsonl'))
                    if folders and folders[0].stat().st_size:
                        folder = folders[0].parent
                        break
                    time.sleep(.01)
                self.assertIsNotNone(folder, 'No completed checkpoint')
                locked = subprocess.run(command + ['--resume', str(folder)], env=env, capture_output=True, text=True)
                self.assertEqual(locked.returncode, 2)
                self.assertIn('already using', locked.stderr)
                first.send_signal(signal.SIGTERM)
                first.wait(timeout=5)
            finally:
                if first.poll() is None:
                    first.kill()
                    first.wait()
            before = records(folder/'summary.jsonl')
            self.assertTrue(any(row['task']=='fast' for row in before))
            # Simulate interruption after raw result write but before grading.
            (folder/'0002.result.json').write_text(json.dumps(dict(success=True,output='ok')))
            with (folder/'summary.jsonl').open('ab') as handle:
                handle.write(b'{"torn":"\xe3')  # interrupted UTF-8 write
            completed_before = {row['case_index'] for row in before}
            counts_before = [row['task'] for row in records(calls)]
            resumed = subprocess.run(command + ['--resume'], env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(resumed.returncode, 0, resumed.stderr)
            self.assertIn('RECOVER saved result', resumed.stdout)
            after = records(folder/'summary.jsonl')
            self.assertEqual(len(after), 5)
            self.assertEqual(len({row['case_index'] for row in after}), 5)
            counts_after = [row['task'] for row in records(calls)]
            for index in completed_before | {2}:
                task = ['fast', 'recover', 'ordinary', 'fail', 'timeout'][index-1]
                self.assertEqual(counts_before.count(task), counts_after.count(task), task)
            self.assertEqual(next(row for row in after if row['task']=='timeout')['score'], 0)
            self.assertEqual(next(row for row in after if row['task']=='fail')['score'], 0)
            report = json.loads((folder/'report.json').read_text())
            self.assertEqual(report['cases'], 5)
            self.assertEqual(report['accuracy'], .6)
            # A fully completed run does no further model calls, even failed cases.
            again = subprocess.run(command + ['--resume'], env=env, capture_output=True, text=True, timeout=5)
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertEqual(counts_after, [row['task'] for row in records(calls)])
            self.assertIn('restored=5 pending=0', again.stdout)
            # Older binary runs had neither no_tools/offset/limit defaults nor
            # the score column. They should resume without discarding grades.
            config_path = folder/'config.json'
            legacy = json.loads(config_path.read_text())
            for key in ['no_tools', 'limit', 'offset']:
                legacy.pop(key, None)
            config_path.write_text(json.dumps(legacy))
            saved = records(folder/'summary.jsonl')
            for row in saved:
                row.pop('score')
            (folder/'summary.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in saved))
            migrated = subprocess.run(command + ['--resume'], env=env, capture_output=True, text=True, timeout=5)
            self.assertEqual(migrated.returncode, 0, migrated.stderr)
            self.assertEqual(counts_after, [row['task'] for row in records(calls)])
            self.assertEqual(json.loads((folder/'report.json').read_text())['accuracy'], .6)
            self.assertTrue(all('score' in row for row in records(folder/'summary.jsonl')))
            mismatch = subprocess.run(command + ['--resume', '--max-tokens', '4096'], env=env, capture_output=True, text=True)
            self.assertEqual(mismatch.returncode, 2)
            self.assertIn('setting mismatch', mismatch.stderr)
            changed = records(cases)
            changed[-1]['expected'] = 'different'
            cases.write_text(''.join(json.dumps(case)+'\n' for case in changed))
            mismatch = subprocess.run(command + ['--resume'], env=env, capture_output=True, text=True)
            self.assertEqual(mismatch.returncode, 2)
            self.assertIn('cases differ', mismatch.stderr)


if __name__ == '__main__':
    unittest.main()
