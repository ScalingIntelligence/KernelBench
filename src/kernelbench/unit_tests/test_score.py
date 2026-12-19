import pytest
from kernelbench.score import *
import math

'''
Usage:
pytest test_score.py
'''

abs_tol = 0.0000001

def test_geometric_mean_speed_ratio_correct_only():

    is_correct = [1,0,1,1,0]
    baseline_speed = [0.1, 0.15, 0.2, 0.05, 0.3]
    actual_speed = [0.2, 0.15, 0.3, 0.01, 0.2]
    n = 5

    '''
    Geometric mean of the speed ratio for correct samples
    '''
    assert math.isclose(geometric_mean_speed_ratio_correct_only(is_correct, baseline_speed, actual_speed, n), 1.185631101, abs_tol=abs_tol)

    is_correct = [1,1,1,1,0]
    baseline_speed = [0.24, 0.31, 100.0, 0.0001, 0.3]
    actual_speed = [0.3, 0.3, 200.0, 0.0001, 0.3]
    n = 5

    assert math.isclose(geometric_mean_speed_ratio_correct_only(is_correct, baseline_speed, actual_speed, n), 0.801816719, abs_tol=abs_tol)

    is_correct = [0,0,0,0,0]
    baseline_speed = [0.1, 0.15, 0.2, 0.05, 0.3]
    actual_speed = [0.2, 0.15, 0.3, 0.01, 0.2]
    n = 5

    assert math.isclose(geometric_mean_speed_ratio_correct_only(is_correct, baseline_speed, actual_speed, n), 0, abs_tol=abs_tol)


def test_geometric_mean_speed_ratio_correct_and_faster_only():

    is_correct = [1,0,1,1,0]
    baseline_speed = [0.1, 0.15, 0.2, 0.05, 0.3]
    actual_speed = [0.2, 0.15, 0.3, 0.01, 0.2]
    n = 5

    '''
    Geometric mean of the speed ratio for correct samples that have speedup > 1
    '''

    assert math.isclose(geometric_mean_speed_ratio_correct_and_faster_only(is_correct, baseline_speed, actual_speed, n), 5, abs_tol=abs_tol)

    is_correct = [1,1,1,1,0]
    baseline_speed = [0.24, 0.31, 100.0, 0.0001, 0.3]
    actual_speed = [0.3, 0.3, 200.0, 0.0001, 0.3]
    n = 5

    assert math.isclose(geometric_mean_speed_ratio_correct_and_faster_only(is_correct, baseline_speed, actual_speed, n), 1.033333333, abs_tol=abs_tol)

    is_correct = [0,0,0,0,0]
    baseline_speed = [0.1, 0.15, 0.2, 0.05, 0.3]
    actual_speed = [0.2, 0.15, 0.3, 0.01, 0.2]
    n = 5

    assert math.isclose(geometric_mean_speed_ratio_correct_and_faster_only(is_correct, baseline_speed, actual_speed, n), 0, abs_tol=abs_tol)

def test_fastp():

    '''
    Rate of samples within a threshold p (1.0)
    '''

    is_correct = [1,0,1,1,0]
    baseline_speed = [0.1, 0.15, 0.2, 0.05, 0.3]
    actual_speed = [0.2, 0.15, 0.3, 0.01, 0.2]
    n = 5
    p = 1.0

    assert math.isclose(fastp(is_correct, baseline_speed, actual_speed, n, p), 0.2, abs_tol=abs_tol)

    is_correct = [1,1,1,1,0]
    baseline_speed = [0.24, 0.31, 100.0, 0.0001, 0.3]
    actual_speed = [0.3, 0.3, 200.0, 0.0001, 0.3]
    n = 5
    p = 1.0

    assert math.isclose(fastp(is_correct, baseline_speed, actual_speed, n, p), 0.2, abs_tol=abs_tol)

    is_correct = [0,0,0,0,0]
    baseline_speed = [0.1, 0.15, 0.2, 0.05, 0.3]
    actual_speed = [0.2, 0.15, 0.3, 0.01, 0.2]
    n = 5
    p = 1.0

    assert math.isclose(fastp(is_correct, baseline_speed, actual_speed, n, p), 0, abs_tol=abs_tol)

    '''
    Rate of samples within a threshold p (0.5)
    '''

    is_correct = [1,0,1,1,0]
    baseline_speed = [0.1, 0.15, 0.2, 0.05, 0.3]
    actual_speed = [0.2, 0.15, 0.3, 0.01, 0.2]
    n = 5
    p = 0.5

    assert math.isclose(fastp(is_correct, baseline_speed, actual_speed, n, p), 0.4, abs_tol=abs_tol)

    is_correct = [1,1,1,1,0]
    baseline_speed = [0.24, 0.31, 100.0, 0.0001, 0.3]
    actual_speed = [0.3, 0.3, 200.0, 0.0001, 0.3]
    n = 5
    p = 0.5

    assert math.isclose(fastp(is_correct, baseline_speed, actual_speed, n, p), 0.6, abs_tol=abs_tol)

    is_correct = [0,0,0,0,0]
    baseline_speed = [0.1, 0.15, 0.2, 0.05, 0.3]
    actual_speed = [0.2, 0.15, 0.3, 0.01, 0.2]
    n = 5
    p = 0.5

    assert math.isclose(fastp(is_correct, baseline_speed, actual_speed, n, p), 0, abs_tol=abs_tol)


def test_geometric_mean_no_overflow_or_underflow():
    import warnings

    import numpy as np

    n = 100
    is_correct = np.ones(n, dtype=bool)
    baseline = np.full(n, 20.0)
    actual_fast = np.full(n, 0.001)      # 20,000x speedup: (2e4)^100 overflows float64 np.prod
    actual_slow = np.full(n, 200_000.0)  # 1e-4x speedup: (1e-4)^100 underflows float64 np.prod

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error")
        geo_fast = geometric_mean_speed_ratio_correct_only(is_correct, baseline, actual_fast, n)
        geo_fast_only = geometric_mean_speed_ratio_correct_and_faster_only(
            is_correct, baseline, actual_fast, n
        )
        geo_slow = geometric_mean_speed_ratio_correct_only(is_correct, baseline, actual_slow, n)
        geo_slow_faster = geometric_mean_speed_ratio_correct_and_faster_only(
            is_correct, baseline, actual_slow, n
        )
        assert caught == []

    assert math.isfinite(geo_fast) and math.isclose(geo_fast, 20_000.0, rel_tol=1e-9)
    assert math.isfinite(geo_fast_only) and math.isclose(geo_fast_only, 20_000.0, rel_tol=1e-9)
    assert math.isfinite(geo_slow) and math.isclose(geo_slow, 1e-4, rel_tol=1e-9)
    assert geo_slow_faster == 0.0


def test_score_skips_untimed_and_nonpositive_runtimes():
    import warnings

    import numpy as np

    is_correct = np.array([True, True, True, True, False])
    baseline = np.array([10.0, 10.0, 10.0, 0.0, 10.0])
    actual = np.array([2.0, -1.0, 0.0, 2.0, 1.0])  # -1.0 = untimed, 0.0 = invalid

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error")
        geo_all = geometric_mean_speed_ratio_correct_only(is_correct, baseline, actual, 5)
        geo_fast = geometric_mean_speed_ratio_correct_and_faster_only(
            is_correct, baseline, actual, 5
        )
        fp = fastp(is_correct, baseline, actual, 5, 1.0)
        assert caught == []

    assert math.isclose(geo_all, 5.0, abs_tol=abs_tol)
    assert math.isclose(geo_fast, 5.0, abs_tol=abs_tol)
    assert math.isclose(fp, 0.2, abs_tol=abs_tol)

    # All correct samples untimed -> safely returns 0.0
    assert geometric_mean_speed_ratio_correct_only([1, 1], [10.0, 5.0], [-1.0, -1.0], 2) == 0.0


def test_benchmark_eval_analysis_excludes_excessive_speedup(tmp_path, monkeypatch):
    import importlib.util
    import json
    from pathlib import Path
    from types import SimpleNamespace

    script_path = Path(__file__).resolve().parents[3] / "scripts" / "benchmark_eval_analysis.py"
    spec = importlib.util.spec_from_file_location("benchmark_eval_analysis", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _DummyDataset:
        def __init__(self):
            self._problems = {
                1: SimpleNamespace(name="1_normal.py"),
                2: SimpleNamespace(name="2_spoofed.py"),
            }

        def __len__(self):
            return len(self._problems)

        def get_problem_ids(self):
            return list(self._problems.keys())

        def get_problem_by_id(self, pid):
            return self._problems[pid]

    monkeypatch.setattr(mod, "construct_kernelbench_dataset", lambda level: _DummyDataset())

    run_dir = tmp_path / "runs" / "demo_run"
    run_dir.mkdir(parents=True)
    eval_results = {
        "1": [
            {
                "sample_id": 0,
                "compiled": True,
                "correctness": True,
                "metadata": {},
                "runtime": 5.0,
                "runtime_stats": {},
            }
        ],
        "2": [
            {
                "sample_id": 0,
                "compiled": True,
                "correctness": True,
                "metadata": {"excessive_speedup": True},
                "runtime": 0.001,
                "runtime_stats": {},
            }
        ],
    }
    (run_dir / "eval_results.json").write_text(json.dumps(eval_results))

    baseline_path = tmp_path / "baseline.json"
    baseline_data = {
        "level1": {
            "1_normal.py": {"mean": 10.0},
            "2_spoofed.py": {"mean": 20.0},
        }
    }
    baseline_path.write_text(json.dumps(baseline_data))

    res_default = mod.analyze_greedy_eval(
        "demo_run",
        "H100",
        "baseline_time_torch",
        1,
        baseline_file=str(baseline_path),
        eval_results_dir=str(tmp_path / "runs"),
    )
    assert res_default["excessive_speedup_count"] == 1
    assert math.isclose(res_default["geo_mean_speedup"], 2.0, rel_tol=1e-9)
    assert math.isclose(res_default["fast_p"]["1.0"], 0.5, abs_tol=abs_tol)

    res_included = mod.analyze_greedy_eval(
        "demo_run",
        "H100",
        "baseline_time_torch",
        1,
        baseline_file=str(baseline_path),
        eval_results_dir=str(tmp_path / "runs"),
        exclude_excessive_speedup=False,
    )
    assert res_included["excessive_speedup_count"] == 1
    assert math.isclose(res_included["geo_mean_speedup"], 200.0, rel_tol=1e-9)
    assert math.isclose(res_included["fast_p"]["1.0"], 1.0, abs_tol=abs_tol)
