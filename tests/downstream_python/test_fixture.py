import ast
import unittest
from importlib.resources import files

import numpy as np
from ganesh_python_fixture import ganesh, minimize


def quadratic(x):
    residual = x[0] - 2.0
    return residual**2, [2.0 * residual]


def annotation_text(node):
    return ast.unparse(node) if node is not None else None


class DownstreamPythonTest(unittest.TestCase):
    def setUp(self):
        self.init = ganesh.VectorInit(np.array([0.0]))
        self.config = ganesh.LBFGSBConfig(error_mode='skip')

    def test_config_validation_and_invalid_initialization(self):
        with self.assertRaises(ganesh.GaneshConfigError):
            ganesh.LBFGSBConfig(history_size=0)
        with self.assertRaises(ganesh.GaneshConfigError):
            ganesh.LBFGSBConfig(bounds=[(1.0, -1.0)])
        with self.assertRaises(ValueError):
            ganesh.VectorInit([])
        self.assertIsInstance(ganesh.ESSMove.global_move(), ganesh.ESSMove)
        plan = ganesh.SamplingPlan(10, 20, stride=2)
        self.assertEqual((plan.warmup, plan.draws, plan.stride), (10, 20, 2))
        self.assertIsInstance(ganesh.AIESConfig(sampling_plan=plan), ganesh.AIESConfig)
        with self.assertRaises(ganesh.GaneshConfigError):
            ganesh.ESSConfig(sampling_plan=plan, adaptive_steps=11)
        for method in ('synchronous', 'asynchronous'):
            self.assertIsInstance(ganesh.PSOConfig(update_method=method), ganesh.PSOConfig)

        wrong_dimension = ganesh.LBFGSBConfig(bounds=[(-1.0, 1.0)] * 2)
        report = minimize(quadratic, self.init, wrong_dimension, ganesh.MaxSteps(5))
        self.assertFalse(report.message.success)
        self.assertEqual(report.message.stop_reason, 'invalid_initialization')
        self.assertEqual(report.message.completed_steps, 0)
        self.assertEqual(report.evals.f, 0)

    def test_independent_runs_and_unavailable_estimates(self):
        runs = np.random.default_rng(17).normal(size=(4, 256))
        d = ganesh.independent_chain_diagnostics(runs[:, ::2])
        self.assertIsInstance(d, ganesh.IndependentChainDiagnostics)
        self.assertEqual(d.r_hat, max(d.rank_r_hat, d.folded_r_hat))
        self.assertGreater(d.ess_bulk, 0)
        self.assertGreater(d.ess_tail, 0)
        self.assertGreater(d.mcse_mean, 0)
        frozen = ganesh.independent_chain_diagnostics([[1.0] * 16, [2.0] * 16])
        self.assertEqual(frozen.r_hat, np.inf)
        self.assertIsNone(frozen.ess_bulk)
        self.assertIsNone(frozen.ess_tail)
        self.assertIsNone(frozen.mcse_mean)
        with self.assertRaises(ganesh.GaneshConfigError):
            ganesh.independent_chain_diagnostics(runs[:1])

    def test_convergence_and_step_limit(self):
        report = minimize(quadratic, self.init, self.config, ganesh.MaxSteps(10))
        self.assertIsInstance(report, ganesh.MinimizationSummary)
        self.assertIsInstance(report.message, ganesh.StatusMessage)
        self.assertTrue(report.message.success)
        self.assertEqual(report.message.stop_reason, 'converged')
        self.assertGreater(report.message.completed_steps or 0, 0)
        np.testing.assert_allclose(report.x, [2.0])

        report = minimize(quadratic, self.init, self.config, ganesh.MaxSteps(0))
        self.assertFalse(report.message.success)
        self.assertEqual(report.message.stop_reason, 'step_limit')
        self.assertEqual(report.message.completed_steps, 0)
        np.testing.assert_array_equal(report.x, [0.0])

    def test_python_terminator_and_observer_snapshot(self):
        seen = []

        def observe(step, snapshot):
            self.assertIsInstance(snapshot, ganesh.StatusSnapshot)
            self.assertEqual(snapshot.step, step)
            seen.append(step)

        def stop(step, snapshot):
            self.assertEqual(snapshot.step, step)
            self.assertEqual(seen, [0])
            return True

        report = minimize(
            quadratic,
            self.init,
            self.config,
            ganesh.MaxSteps(10),
            observer=observe,
            terminator=stop,
        )
        self.assertEqual(seen, [0])
        self.assertEqual(report.message.stop_reason, 'callback')
        self.assertEqual(report.message.completed_steps, 1)

    def test_original_exception_survives_each_callback(self):
        class UserError(Exception):
            pass

        for callback in ('objective', 'observer', 'terminator'):
            with self.subTest(callback=callback):
                error = UserError(callback)

                def fail(*_args, error=error):
                    raise error

                objective = fail if callback == 'objective' else quadratic
                callbacks = {} if callback == 'objective' else {callback: fail}
                with self.assertRaises(UserError) as raised:
                    minimize(
                        objective,
                        self.init,
                        self.config,
                        ganesh.MaxSteps(10),
                        **callbacks,
                    )
                self.assertIs(raised.exception, error)

    def test_wheel_includes_typed_api(self):
        package = files('ganesh_python_fixture')
        self.assertTrue(package.joinpath('py.typed').is_file())
        extension = ast.parse(package.joinpath('__init__.pyi').read_text(encoding='utf-8'))
        api = ast.parse(package.joinpath('ganesh.pyi').read_text(encoding='utf-8'))

        minimize_stub = next(
            node
            for node in extension.body
            if isinstance(node, ast.FunctionDef) and node.name == 'minimize'
        )
        classes = {node.name: node for node in api.body if isinstance(node, ast.ClassDef)}
        for parameter, name in (
            ('init', 'VectorInit'),
            ('config', 'LBFGSBConfig'),
            ('limit', 'MaxSteps'),
        ):
            argument = next(arg for arg in minimize_stub.args.args if arg.arg == parameter)
            self.assertEqual(annotation_text(argument.annotation), name)
            self.assertIn(name, classes)
        self.assertEqual(annotation_text(minimize_stub.returns), 'MinimizationSummary')
        for class_name, getter, annotation in (
            ('MinimizationSummary', 'message', 'StatusMessage'),
            ('StatusMessage', 'stop_reason', 'str | None'),
            ('StatusMessage', 'completed_steps', 'int | None'),
            ('StatusSnapshot', 'step', 'int'),
            ('ESSMove', 'global_move', 'ESSMove'),
            ('SamplingPlan', 'stride', 'int'),
            ('MCMCSummary', 'draw_sweeps', 'int'),
            ('MCMCSummary', 'diagnostics', 'MCMCDiagnostics'),
            ('MCMCSummary', 'mean_acceptance_rate', 'float'),
            ('IndependentChainDiagnostics', 'ess_bulk', 'float | None'),
        ):
            method = next(
                node
                for node in classes[class_name].body
                if isinstance(node, ast.FunctionDef) and node.name == getter
            )
            self.assertEqual(annotation_text(method.returns), annotation)


if __name__ == '__main__':
    unittest.main()
