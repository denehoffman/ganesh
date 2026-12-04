"""Regression checks for first-hit and unsuccessful-run accounting."""

import unittest

from report import summarize


class ReportTests(unittest.TestCase):
    def test_ert_uses_first_hits_and_work_spent_on_misses(self):
        trial = {
            'problem': 'rosenbrock',
            'dimension': '2',
            'solver': 'lbfgsb',
            'value_budget': '100',
            'target': '1e-6',
            'elapsed_ns': '1000',
        }
        rows = [
            dict(trial, first_hit='10', value_calls='60', stop='converged'),
            dict(trial, first_hit='30', value_calls='100', stop='value_budget'),
            dict(trial, first_hit='', value_calls='100', stop='value_budget'),
            dict(trial, first_hit='', value_calls='20', stop='failed'),
        ]
        [result] = summarize('baseline', rows)
        self.assertEqual(result['hits'], 2)
        self.assertEqual(result['hit_rate'], 0.5)
        self.assertEqual(result['ert_value_calls'], 80)
        self.assertEqual(
            result['successful_value_calls'], {'min': 10, 'median': 20, 'p90': 30, 'max': 30}
        )
        self.assertEqual(result['stop_counts'], {'converged': 1, 'failed': 1, 'value_budget': 2})

    def test_bbob_aggregates_instances_and_keeps_budgets_and_targets_distinct(self):
        trial = {
            'function': '10',
            'dimension': '5',
            'solver': 'cmaes',
            'instance': '1',
            'budget': '100',
            'value_calls': '100',
            'hit_10': '5',
            'hit_0_1': '40',
            'hit_1e_3': '',
            'hit_1e_8': '',
            'elapsed_ns': '1000',
            'stop': 'value_budget',
        }
        rows = [
            trial,
            dict(trial, instance='2', hit_10='10', hit_0_1=''),
            dict(trial, budget='200', value_calls='200', hit_0_1=''),
        ]
        results = {
            (group['value_budget'], group['target']): group for group in summarize('bbob', rows)
        }
        self.assertEqual(len(results), 8)
        self.assertEqual(results[100, 10]['problem'], 'f010')
        self.assertEqual(results[100, 10]['trials'], 2)
        self.assertEqual(results[100, 0.1]['ert_value_calls'], 140)
        self.assertIsNone(results[100, 1e-3]['successful_value_calls'])
        self.assertIsNone(results[100, 1e-3]['ert_value_calls'])
        self.assertEqual(results[200, 1e-3]['hit_rate'], 0)

    def test_rejects_a_first_hit_past_the_last_call(self):
        with self.assertRaisesRegex(ValueError, 'invalid evaluation counts'):
            summarize(
                'baseline',
                [
                    {
                        'problem': 'quadratic',
                        'value_budget': '100',
                        'target': '1e-6',
                        'value_calls': '60',
                        'first_hit': '61',
                    }
                ],
            )
