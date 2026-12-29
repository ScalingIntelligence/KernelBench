"""CPU-only unit tests for evaluation harness, pass@k, and compile-cache fixes."""

import json
from typing import get_type_hints

import pytest

from kernelbench import compile as kb_compile
from kernelbench.eval import (
    KernelExecResult,
    build_compile_cache,
    build_compile_cache_legacy,
)
from scripts.eval_from_generations import (
    add_to_eval_results_file,
    calculate_pass_at_k,
    check_if_eval_exists_local,
    remove_cache_dir,
)

# ---------------------------------------------------------------------------
# KB-1: remove_cache_dir must remove only the target problem/sample directory
# ---------------------------------------------------------------------------


def test_remove_cache_dir_only_deletes_target_sample(tmp_path):
    cache_dir = tmp_path / "cache"
    target = cache_dir / "run_a" / "1" / "0"
    sibling_sample = cache_dir / "run_a" / "1" / "1"
    sibling_problem = cache_dir / "run_a" / "2" / "0"
    other_run = cache_dir / "run_b" / "1" / "0"

    for d in (target, sibling_sample, sibling_problem, other_run):
        d.mkdir(parents=True)
        (d / "artifact.so").write_text("dummy")

    remove_cache_dir(str(cache_dir), "run_a", 1, 0)

    assert not target.exists()
    assert cache_dir.exists()
    assert (sibling_sample / "artifact.so").exists()
    assert (sibling_problem / "artifact.so").exists()
    assert (other_run / "artifact.so").exists()


def test_remove_cache_dir_missing_target_leaves_root_intact(tmp_path):
    cache_dir = tmp_path / "cache"
    sibling = cache_dir / "run_a" / "1" / "1"
    sibling.mkdir(parents=True)
    (sibling / "keep.txt").write_text("ok")

    remove_cache_dir(str(cache_dir), "run_a", 1, 0)

    assert cache_dir.exists()
    assert (sibling / "keep.txt").exists()


# ---------------------------------------------------------------------------
# KB-2: check_if_eval_exists_local must check sample_id, not just problem_id
# ---------------------------------------------------------------------------


def test_check_if_eval_exists_local_checks_sample_id_in_list(tmp_path):
    eval_file = str(tmp_path / "eval_results.json")
    assert check_if_eval_exists_local(1, 0, eval_file) is False

    res = KernelExecResult(compiled=True, correctness=True, runtime=1.0)
    add_to_eval_results_file(1, 0, res, eval_file)
    add_to_eval_results_file(1, 2, res, eval_file)

    assert check_if_eval_exists_local(1, 0, eval_file) is True
    assert check_if_eval_exists_local(1, 1, eval_file) is False
    assert check_if_eval_exists_local(1, 2, eval_file) is True
    assert check_if_eval_exists_local(2, 0, eval_file) is False

    with open(eval_file, "r") as f:
        data = json.load(f)
    data["3"] = []
    with open(eval_file, "w") as f:
        json.dump(data, f)
    assert check_if_eval_exists_local(3, 0, eval_file) is False


def test_check_if_eval_exists_local_supports_legacy_dict_formats(tmp_path):
    eval_file = tmp_path / "eval_results.json"
    eval_file.write_text(
        json.dumps(
            {
                "1": {"sample_id": 0, "compiled": True, "correctness": True},
                "2": {"0": {"compiled": True}, "2": {"compiled": False}},
                "3": {"compiled": True, "correctness": False},
                "4": {},
            }
        )
    )

    assert check_if_eval_exists_local(1, 0, str(eval_file)) is True
    assert check_if_eval_exists_local(1, 1, str(eval_file)) is False

    assert check_if_eval_exists_local(2, 0, str(eval_file)) is True
    assert check_if_eval_exists_local(2, 1, str(eval_file)) is False
    assert check_if_eval_exists_local(2, 2, str(eval_file)) is True

    assert check_if_eval_exists_local(3, 0, str(eval_file)) is True
    assert check_if_eval_exists_local(3, 1, str(eval_file)) is False

    assert check_if_eval_exists_local(4, 0, str(eval_file)) is False


# ---------------------------------------------------------------------------
# KB-3: calculate_pass_at_k must not mutate k or drop requested pass@k keys
# ---------------------------------------------------------------------------


def test_calculate_pass_at_k_preserves_k_keys_and_monotonicity(tmp_path):
    eval_file = tmp_path / "eval_results.json"
    eval_file.write_text(
        json.dumps(
            {
                "1": [
                    {"sample_id": 0, "compiled": True, "correctness": True},
                    {"sample_id": 1, "compiled": True, "correctness": False},
                    {"sample_id": 2, "compiled": False, "correctness": False},
                ],
                "2": [
                    {"sample_id": 0, "compiled": True, "correctness": True},
                    {"sample_id": 1, "compiled": True, "correctness": False},
                    {"sample_id": 2, "compiled": True, "correctness": False},
                    {"sample_id": 3, "compiled": True, "correctness": False},
                    {"sample_id": 4, "compiled": True, "correctness": False},
                ],
            }
        )
    )

    out = calculate_pass_at_k(str(eval_file), [1, 5, 10])

    p1 = out["problems"]["1"]
    assert "pass@1" in p1
    assert "pass@5" in p1
    assert "pass@10" in p1
    assert "pass@3" not in p1
    assert p1["pass@1"] == pytest.approx(1.0 / 3.0)
    assert p1["pass@5"] == pytest.approx(1.0)
    assert p1["pass@10"] == pytest.approx(1.0)

    avgs = out["averages"]
    assert avgs["avg_pass@1"] == pytest.approx((1.0 / 3.0 + 1.0 / 5.0) / 2.0)
    assert avgs["avg_pass@5"] == pytest.approx(1.0)
    assert avgs["avg_pass@10"] == pytest.approx(1.0)
    assert avgs["avg_pass@1"] <= avgs["avg_pass@5"] <= avgs["avg_pass@10"]

    assert out["metadata"]["pass@1_count"] == 2
    assert out["metadata"]["pass@5_count"] == 2
    assert out["metadata"]["pass@10_count"] == 2


def test_calculate_pass_at_k_single_sample_does_not_drop_larger_k(tmp_path):
    eval_file = tmp_path / "eval_results.json"
    eval_file.write_text(
        json.dumps(
            {
                "1": [{"sample_id": 0, "compiled": True, "correctness": True}],
            }
        )
    )

    out = calculate_pass_at_k(str(eval_file), [1, 5])

    assert out["problems"]["1"]["pass@1"] == pytest.approx(1.0)
    assert out["problems"]["1"]["pass@5"] == pytest.approx(1.0)
    assert out["averages"]["avg_pass@1"] == pytest.approx(1.0)
    assert out["averages"]["avg_pass@5"] == pytest.approx(1.0)
    assert out["metadata"]["pass@5_count"] == 1


def test_calculate_pass_at_k_empty_and_zero_samples(tmp_path):
    zero_samples_file = tmp_path / "zero_samples" / "eval_results.json"
    zero_samples_file.parent.mkdir()
    zero_samples_file.write_text(json.dumps({"1": []}))

    out = calculate_pass_at_k(str(zero_samples_file), [1, 5])
    assert out["problems"]["1"]["pass@1"] == pytest.approx(0.0)
    assert out["problems"]["1"]["pass@5"] == pytest.approx(0.0)
    assert out["averages"]["avg_pass@1"] == pytest.approx(0.0)
    assert out["averages"]["avg_pass@5"] == pytest.approx(0.0)

    empty_file = tmp_path / "empty" / "eval_results.json"
    empty_file.parent.mkdir()
    empty_file.write_text(json.dumps({}))

    empty_out = calculate_pass_at_k(str(empty_file), [1, 5])
    assert empty_out["averages"] == {}
    assert empty_out["metadata"]["total_problems"] == 0


# ---------------------------------------------------------------------------
# KB-4: build_compile_cache / compile_single_sample error reporting & arity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("build_fn", [build_compile_cache, build_compile_cache_legacy])
def test_build_compile_cache_fails_on_syntax_error(build_fn):
    compiled, stdout_content, error_msg = build_fn("def broken(:\n    pass\n")
    assert compiled is False
    assert isinstance(stdout_content, str)
    assert error_msg == "Failed to load ModelNew (syntax error or ModelNew not found)"


@pytest.mark.parametrize("build_fn", [build_compile_cache, build_compile_cache_legacy])
def test_build_compile_cache_fails_when_model_new_missing(build_fn):
    compiled, stdout_content, error_msg = build_fn("x = 1 + 2\n")
    assert compiled is False
    assert isinstance(stdout_content, str)
    assert error_msg == "Failed to load ModelNew (syntax error or ModelNew not found)"


@pytest.mark.parametrize("build_fn", [build_compile_cache, build_compile_cache_legacy])
def test_build_compile_cache_succeeds_when_model_new_defined(build_fn):
    src = "class ModelNew:\n    pass\n"
    compiled, stdout_content, error_msg = build_fn(src)
    assert compiled is True
    assert isinstance(stdout_content, str)
    assert error_msg is None


def test_compile_single_sample_missing_file_returns_3_tuple(tmp_path):
    runs_dir = tmp_path / "runs"
    (runs_dir / "test_run").mkdir(parents=True)
    config = {
        "verbose": False,
        "gpu_arch": ["Ada"],
        "kernel_eval_build_dir": str(tmp_path / "cache"),
        "run_name": "test_run",
        "runs_dir": str(runs_dir),
        "level": 1,
    }
    work_args = kb_compile.WorkArgs(problem_id=1, sample_id=0, device=None)

    result = kb_compile.compile_single_sample(work_args, config)

    assert len(result) == 3
    compiled, stdout_content, error_msg = result
    assert compiled is False
    assert stdout_content == ""
    assert error_msg == "Kernel source file not found"

    hints = get_type_hints(kb_compile.compile_single_sample)
    assert hints["return"] == tuple[bool, str, str | None]
