import json
from pathlib import Path
import unittest

from scoring import score


HERE = Path(__file__).resolve().parent
CONTRACT = json.loads((HERE / 'contract.json').read_text(encoding='utf-8'))
FIXTURES = json.loads((HERE / 'scoring_fixtures.json').read_text(encoding='utf-8'))


class ContractTests(unittest.TestCase):
    def test_frozen_evaluation_bank(self):
        seeds = CONTRACT['evaluation']['held_out_seeds']
        self.assertEqual(len(seeds), 20)
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertTrue(all(type(seed) is int and seed >= 0 for seed in seeds))

    def test_setup_does_not_claim_calibration(self):
        self.assertEqual(CONTRACT['status'], 'setup_only_pending_calibration')
        calibration = CONTRACT['preregistration']['required_calibration']
        self.assertTrue(calibration)
        self.assertTrue(all(value is None for value in calibration.values()))
        self.assertEqual(CONTRACT['scoring']['settle_dwell_ms'], 1000)

    def test_fixtures_cover_every_outcome(self):
        columns = FIXTURES['columns']
        self.assertEqual(len(columns), len(set(columns)))
        self.assertEqual(set(columns), set(CONTRACT['scoring']['sample_fields']))
        cases = FIXTURES['cases']
        self.assertEqual(len(cases), len({case['id'] for case in cases}))
        self.assertEqual({case['failure'] for case in cases},
                         {None, *CONTRACT['scoring']['failure_precedence']})


def _fixture_test(case):
    def test(self):
        samples = [dict(zip(FIXTURES['columns'], row, strict=True))
                   for row in FIXTURES['baseline']]
        by_time = {str(sample['t_ms']): sample for sample in samples}
        for time, overrides in case.get('samples', {}).items():
            self.assertLessEqual(overrides.keys(), by_time[time].keys())
            by_time[time].update(overrides)
        dropped = set(case.get('drop_samples', []))
        self.assertLessEqual(dropped, {sample['t_ms'] for sample in samples})
        trial = FIXTURES['trial'] | case.get('trial', {})
        actual = score(CONTRACT, trial, [s for s in samples if s['t_ms'] not in dropped])
        self.assertEqual(actual, case['failure'])
    return test


class ScoringFixtures(unittest.TestCase):
    pass


for _case in FIXTURES['cases']:
    setattr(ScoringFixtures, f"test_{_case['id']}", _fixture_test(_case))


if __name__ == '__main__':
    unittest.main()
