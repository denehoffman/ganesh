"""Run an evaluation-to-target benchmark and save its trials, statistics, and build metadata."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
BBOB_MANIFEST = Path('benches/bbob/Cargo.toml')
BBOB_TARGETS = {'hit_10': 10.0, 'hit_0_1': 0.1, 'hit_1e_3': 1e-3, 'hit_1e_8': 1e-8}
BUILD_ENV = (
    'BINDGEN_EXTRA_CLANG_ARGS',
    'CARGO_BUILD_TARGET',
    'CARGO_ENCODED_RUSTFLAGS',
    'CARGO_PROFILE_RELEASE_CODEGEN_UNITS',
    'CARGO_PROFILE_RELEASE_LTO',
    'CC',
    'CFLAGS',
    'LIBCLANG_PATH',
    'RUSTC',
    'RUSTC_WRAPPER',
    'RUSTFLAGS',
    'RUSTUP_TOOLCHAIN',
)


class Group(NamedTuple):
    problem: str
    dimension: int
    solver: str
    value_budget: int
    target: float


class Trial(NamedTuple):
    value_calls: int
    first_hit: int | None
    elapsed_ns: int
    stop: str


def distribution(values):
    if not values:
        return None
    values = sorted(values)
    return {
        'min': values[0],
        'median': statistics.median(values),
        'p90': values[math.ceil(0.9 * len(values)) - 1],
        'max': values[-1],
    }


def summarize(suite, rows):
    groups = defaultdict(list)
    for row in rows:
        if suite == 'bbob':
            problem = f'f{int(row["function"]):03d}'
            budget = int(row['budget'])
            targets = [(target, row[column]) for column, target in BBOB_TARGETS.items()]
        else:
            problem = row['problem']
            budget = int(row['value_budget'])
            targets = [(float(row['target']), row['first_hit'])]
        calls = int(row['value_calls'])
        for target, hit_field in targets:
            hit = int(hit_field) if hit_field else None
            if calls < 0 or calls > budget or (hit is not None and not 1 <= hit <= calls):
                raise ValueError(f'invalid evaluation counts in trial {row}')
            key = Group(problem, int(row['dimension']), row['solver'], budget, target)
            groups[key].append(Trial(calls, hit, int(row['elapsed_ns']), row['stop']))

    summary = []
    for group, trials in sorted(groups.items()):
        successes = [trial.first_hit for trial in trials if trial.first_hit is not None]
        spent = sum(
            trial.first_hit if trial.first_hit is not None else trial.value_calls
            for trial in trials
        )
        summary.append(
            {
                **group._asdict(),
                'trials': len(trials),
                'hits': len(successes),
                'hit_rate': len(successes) / len(trials),
                'ert_value_calls': spent / len(successes) if successes else None,
                'successful_value_calls': distribution(successes),
                'total_value_calls': distribution([trial.value_calls for trial in trials]),
                'solver_elapsed_ns': distribution([trial.elapsed_ns for trial in trials]),
                'stop_counts': dict(sorted(Counter(trial.stop for trial in trials).items())),
            }
        )
    return summary


def command_output(*command):
    return subprocess.check_output(command, cwd=ROOT, text=True).strip()


def cpu_model():
    cpuinfo = Path('/proc/cpuinfo')
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            key, _, value = line.partition(':')
            if key.strip() in ('model name', 'Hardware'):
                return value.strip()
    return platform.processor() or None


def sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def build(suite, command):
    result = subprocess.run(
        [*command, '--message-format=json-render-diagnostics'],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        text=True,
        check=False,
    )
    expected_name = 'ganesh-bbob' if suite == 'bbob' else 'evaluations_to_target'
    artifact = None
    for line in result.stdout.splitlines():
        message = json.loads(line)
        if message['reason'] == 'compiler-message':
            sys.stderr.write(message['message'].get('rendered') or '')
        if (
            message['reason'] == 'compiler-artifact'
            and message['target']['name'] == expected_name
            and message['executable']
        ):
            artifact = message
    result.check_returncode()
    if artifact is None:
        raise ValueError(f'Cargo did not report the executable for {expected_name}')
    return artifact


def report(suite, output, runner_args):
    manifest = BBOB_MANIFEST if suite == 'bbob' else Path('Cargo.toml')
    lockfile = manifest.with_name('Cargo.lock')
    command = [
        'cargo',
        'build',
        '--locked',
        '--release',
        '--manifest-path',
        str(manifest),
    ]
    if suite == 'baseline':
        command.extend(['--example', 'evaluations_to_target'])
    metadata = {
        'schema_version': 1,
        'suite': suite,
        'started_at_utc': datetime.now(UTC).isoformat(),
        'git_revision': command_output('git', 'rev-parse', 'HEAD'),
        'worktree_dirty': bool(command_output('git', 'status', '--porcelain')),
        'cargo_lockfile': str(lockfile),
        'cargo_lockfile_sha256': sha256(ROOT / lockfile),
        'build_command': command,
        'runner_args': runner_args,
        'cargo_version': command_output('cargo', '--version'),
        'rustc_version': command_output(os.environ.get('RUSTC', 'rustc'), '--version', '--verbose'),
        'python_version': platform.python_version(),
        'build_environment': {name: os.environ[name] for name in BUILD_ENV if name in os.environ},
        'machine': {
            'os': platform.system(),
            'os_release': platform.release(),
            'arch': platform.machine(),
            'cpu_model': cpu_model(),
            'logical_cpus': os.cpu_count(),
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    try:
        start = perf_counter_ns()
        artifact = build(suite, command)
        metadata['build_elapsed_ns'] = perf_counter_ns() - start
        executable = Path(artifact['executable'])
        metadata['cargo_profile'] = artifact['profile']
        metadata['executable_sha256'] = sha256(executable)
        raw_csv = output / 'trials.csv'
        with raw_csv.open('w', encoding='utf-8', newline='') as file:
            start = perf_counter_ns()
            process = subprocess.run(
                [str(executable), *runner_args], cwd=ROOT, stdout=file, check=False
            )
            metadata['runner_elapsed_ns'] = perf_counter_ns() - start
            metadata['runner_exit_code'] = process.returncode
        process.check_returncode()
        with raw_csv.open(encoding='utf-8', newline='') as file:
            rows = list(csv.DictReader(file))
        if not rows:
            raise ValueError('the benchmark produced no trials')
        summary = summarize(suite, rows)
        metadata['trials'] = len(rows)
        metadata['dimensions'] = sorted({int(row['dimension']) for row in rows})
        metadata['seeds'] = sorted({int(row['seed']) for row in rows})
        metadata['solvers'] = sorted({group['solver'] for group in summary})
        metadata['value_budgets'] = sorted({group['value_budget'] for group in summary})
        metadata['targets'] = sorted({group['target'] for group in summary})
        if suite == 'bbob':
            metadata['coco_versions'] = sorted({row['coco_version'] for row in rows})
            metadata['instances'] = sorted({int(row['instance']) for row in rows})
        write_json(output / 'summary.json', summary)
    finally:
        write_json(output / 'metadata.json', metadata)
    return len(rows), len(summary)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog='Arguments after -- are forwarded to the selected benchmark runner.',
    )
    parser.add_argument('--suite', choices=('baseline', 'bbob'), default='baseline')
    parser.add_argument('--output', type=Path, required=True, help='new directory for the report')
    args = sys.argv[1:]
    separator = args.index('--') if '--' in args else len(args)
    options = parser.parse_args(args[:separator])
    try:
        trials, groups = report(options.suite, options.output, args[separator + 1 :])
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'benchmark report: {error}\n')
    print(f'Saved {trials} trials and {groups} target groups in {options.output}')


if __name__ == '__main__':
    main()
