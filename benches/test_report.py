"""Regression checks for first-hit and unsuccessful-run accounting."""

import unittest

from report import summarize


class ReportTests(unittest.TestCase):
    def test_certified_report_counts_enclosures_and_retains_split_work(self):
        row = {
            'problem': 'double-well',
            'dimension': '2',
            'solver': 'certified-minimizer',
            'enclosure_budget': '13',
            'enclosure_calls': '13',
            'box_calls': '7',
            'singleton_calls': '6',
            'minimum_width': '0.001',
            'peak_pending_boxes': '4',
            'objective_elapsed_ns': '18',
            'hit_1e_2': '10',
            'hit_1e_4': '',
            'hit_1e_8': '',
            'elapsed_ns': '100',
            'stop': 'evaluation_limit',
        }
        groups = {item['target']: item for item in summarize('certified', [row])}
        self.assertEqual(groups[1e-2]['ert_enclosure_calls'], 10)
        self.assertEqual(groups[1e-2]['diagnostics']['box_calls']['max'], 7)
        self.assertEqual(groups[1e-2]['diagnostics']['singleton_calls']['max'], 6)
        self.assertEqual(groups[1e-2]['diagnostics']['peak_pending_boxes']['max'], 4)
        self.assertIsNone(groups[1e-4]['ert_enclosure_calls'])
        self.assertEqual(groups[1e-4]['stop_counts'], {'evaluation_limit': 1})
        with self.assertRaisesRegex(ValueError, 'inconsistent enclosure counts'):
            summarize('certified', [dict(row, box_calls='6')])

    def test_nist_budget_stop_during_initialization_has_no_returned_fit_diagnostics(self):
        row = {
            'problem': 'BoxBOD',
            'dimension': '2',
            'solver': 'levenberg-marquardt-numeric',
            'residual_budget': '1',
            'residual_calls': '1',
            'jacobian_calls': '',
            'returned_relative_rss_error': '',
            'returned_relative_parameter_error': '',
            'jacobian_rank': '',
            'objective_elapsed_ns': '18',
            'hit_1e_2': '',
            'hit_1e_4': '',
            'hit_1e_8': '',
            'elapsed_ns': '100',
            'stop': 'evaluation_limit',
        }
        groups = summarize('nist', [row])
        self.assertEqual(len(groups), 3)
        for group in groups:
            self.assertEqual(group['total_residual_calls']['median'], 1)
            self.assertIsNone(group['ert_residual_calls'])
            self.assertIsNone(group['diagnostics']['jacobian_rank'])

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
