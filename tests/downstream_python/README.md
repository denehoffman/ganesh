# Downstream Python compatibility fixture

This PyO3 extension wraps ganesh's L-BFGS-B solver and takes a Python function that returns
the objective value and gradient together. It re-exports the `ganesh` submodule so callers can
pass settings directly to the extension and read structured stop reports. The extension uses
the same Python callback helpers that a downstream crate would use to propagate exceptions.

You can build and test the wheel from this directory with Rust and Python 3.9 or later.
Maturin generates the `.pyi` files from the compiled extension, and the Python tests inspect
the stubs that were installed with the wheel.

```sh
fixture_dir="$(mktemp -d)"
python -m venv "$fixture_dir/venv"
. "$fixture_dir/venv/bin/activate"
python -m pip install maturin==1.16.0
maturin build --locked --generate-stubs --interpreter python \
    --target-dir "$fixture_dir/target" --out "$fixture_dir/wheels"
python -m pip install "$fixture_dir"/wheels/*.whl
python -I test_fixture.py -v
```

Once the wheel is installed, you can try the same one-parameter fit the tests use.

```python
from ganesh_python_fixture import ganesh, minimize

def objective(x):
    residual = x[0] - 2.0
    return residual**2, [2.0 * residual]

report = minimize(
    objective,
    ganesh.VectorInit([0.0]),
    ganesh.LBFGSBConfig(error_mode="skip"),
    ganesh.MaxSteps(10),
)
print(report.x, report.message.stop_reason, report.message.completed_steps)
```
