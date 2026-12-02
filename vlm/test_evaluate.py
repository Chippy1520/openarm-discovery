import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from vlm.evaluate import baseline, load_cases, prepare, review
from vlm.run_adapter import run


class EvaluationTest(unittest.TestCase):
    def test_frozen_cases_and_baseline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'cases'
            prepare(root)
            manifest = root / 'manifest.json'
            suite, cases = load_cases(manifest)
            self.assertEqual((suite, len(cases)), ('procedural', 8))
            self.assertEqual(len({case['sha256'] for case, _, _ in cases.values()}), 6)
            response = root / 'control.jsonl'
            baseline(manifest, response)
            out = root / 'report'
            review(manifest, [response], out)
            scored = [json.loads(line) for line in (out / 'scored.jsonl').read_text().splitlines()]
            self.assertEqual([r['status'] for r in scored].count('hit'), 6)
            self.assertEqual([r['status'] for r in scored].count('absent_abstention'), 2)
            self.assertEqual((out / 'index.html').read_text().count('data:image/png;base64,'), 8)
            (root / 'shape-1-clean.png').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'digest'):
                load_cases(manifest)

    def test_mock_adapter_outcomes_are_not_model_results(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'cases'
            prepare(root)
            manifest = root / 'manifest.json'
            response = root / 'mock.jsonl'
            mock = ('import sys; assert sys.argv[1].endswith(".png"); '
                    'assert "Requested object:" in sys.argv[2]; '
                    'print("<script>not JSON</script>") if "clean" in sys.argv[3] else sys.exit(4)')
            run(manifest, response, 'mock-only', 'test',
                [sys.executable, '-c', mock, '{image}', '{prompt}', '{case_id}'], 5)
            lines = response.read_text().splitlines()
            response.write_text('\n'.join(lines[:-1]) + '\n')
            out = root / 'review'
            review(manifest, [response], out)
            statuses = [json.loads(row)['status'] for row in (out / 'scored.jsonl').read_text().splitlines()]
            self.assertEqual(statuses.count('parser_failure'), 2)
            self.assertEqual(statuses.count('runtime_error'), 5)
            self.assertEqual(statuses.count('missing'), 1)
            self.assertIn('&lt;script&gt;', (out / 'index.html').read_text())
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                review(manifest, [response, response], root / 'duplicate')


if __name__ == '__main__':
    unittest.main()
