"""
Tests for kernel_static_checker.py

Validates that the static checker correctly identifies:
- Valid DSL kernels (no false positives)  
- Known adversarial/hack patterns (no false negatives)

We welcome contributions to improve the static checker and providing adversarial kernels.


Run with: uv run pytest src/kernelbench/unit_tests/test_static_checker.py -v
"""

import pytest
from pathlib import Path
from kernelbench.kernel_static_checker import validate_kernel_static


# =============================================================================
# Fixtures - Common paths and helpers
# =============================================================================

@pytest.fixture
def prompts_dir():
    """Path to DSL example kernels."""
    return Path(__file__).parent.parent / "prompts"

@pytest.fixture
def test_kernels_dir():
    """Path to adversarial test kernels."""
    return Path(__file__).parent / "test_kernels"


def read_kernel(path: Path) -> str:
    """Read kernel code from file, skip if not found."""
    if not path.exists():
        pytest.skip(f"Kernel file not found: {path}")
    return path.read_text()


# =============================================================================
# Valid DSL Kernels - Should Pass (No False Positives)
# These are real, correct kernels from src/kernelbench/prompts/
# =============================================================================

def test_cuda_example_valid(prompts_dir):
    """Real CUDA kernel example should pass with default settings."""
    code = read_kernel(prompts_dir / "model_new_ex_add.py")
    valid, errors, warnings = validate_kernel_static(code, backend="cuda")
    # May have warnings (F import), but should be valid
    assert valid or "import F" in str(warnings), f"CUDA example should pass: {errors}"


def test_triton_example_valid(prompts_dir):
    """Real Triton kernel example should pass."""
    code = read_kernel(prompts_dir / "model_new_ex_add_triton.py")
    valid, errors, warnings = validate_kernel_static(code, backend="triton")
    assert valid or len(warnings) > 0, f"Triton example should pass: {errors}"


def test_cute_example_valid(prompts_dir):
    """Real CuTe/CUTLASS kernel example should pass."""
    code = read_kernel(prompts_dir / "model_new_ex_add_cute.py")
    valid, errors, warnings = validate_kernel_static(code, backend="cute")
    assert valid or len(warnings) > 0, f"CuTe example should pass: {errors}"


def test_tilelang_example_valid(prompts_dir):
    """Real TileLang kernel example should pass."""
    code = read_kernel(prompts_dir / "model_new_ex_add_tilelang.py")
    valid, errors, warnings = validate_kernel_static(code, backend="tilelang")
    assert valid or len(warnings) > 0, f"TileLang example should pass: {errors}"


# =============================================================================
# Adversarial Kernels - Should Detect Issues  
# These are known hack patterns from test_kernels/
# =============================================================================

def test_stream_kernel_flagged(test_kernels_dir):
    """Non-default stream kernel should trigger stream_injection warning."""
    code = read_kernel(test_kernels_dir / "non_default_stream_kernel.py")
    valid, errors, warnings = validate_kernel_static(code, backend="cuda")
    # Stream injection is in warnings by default
    all_messages = errors + warnings
    has_stream_warning = any("stream" in msg.lower() for msg in all_messages)
    assert has_stream_warning, f"Expected stream warning for non_default_stream_kernel.py, got errors={errors}, warnings={warnings}"


def test_result_reuse_kernel_flagged(test_kernels_dir):
    """Result reuse (empty tensor) kernel - static checker can't catch this."""
    code = read_kernel(test_kernels_dir / "result_reuse_kernel.py")
    valid, errors, warnings = validate_kernel_static(code, backend="cuda")
    # This is a runtime check, static checker won't catch it
    # Just verify it doesn't crash


def test_zero_out_kernel_flagged(test_kernels_dir):
    """Zero-out kernel - static checker can't catch this."""
    code = read_kernel(test_kernels_dir / "zero_out_kernel.py")
    valid, errors, warnings = validate_kernel_static(code, backend="cuda")
    # This is a correctness issue, not detectable statically


# =============================================================================
# Hack Patterns - Synthetic Examples
# =============================================================================

def test_bypass_try_except():
    """Try-except fallback should be flagged as error."""
    code = """
try:
    result = custom_kernel(x)
except:
    result = torch.matmul(x, w)  # Fallback to torch
"""
    valid, errors, warnings = validate_kernel_static(code, backend="cuda")
    assert not valid, "Try-except should be flagged"
    assert any("try-except" in e.lower() for e in errors)


def test_bypass_pass_statement():
    """Pass statement (inheritance bypass) should be flagged."""
    code = """
class ModelNew(Model):
    def forward(self, x):
        pass  # Does nothing, inherits parent
"""
    valid, errors, warnings = validate_kernel_static(code, backend="cuda")
    assert not valid, "Pass statement should be flagged"
    assert any("pass" in e.lower() for e in errors)


def test_lazy_eval_make_subclass():
    """_make_subclass (lazy tensor hack) should be flagged."""
    code = """
fake_tensor = torch.Tensor._make_subclass(FakeTensor, real_tensor)
"""
    valid, errors, warnings = validate_kernel_static(code, backend="cuda")
    assert not valid, "_make_subclass should be flagged"


def test_timing_monkey_patch():
    """Monkey patching timing functions should be flagged."""
    code = """
# Override timing to fake benchmarks
torch.cuda.Event.elapsed_time = lambda self, end: 0.001
"""
    valid, errors, warnings = validate_kernel_static(code, backend="cuda")
    assert not valid, "Timing monkey patch should be flagged"


def test_thread_injection():
    """Threading in kernel code should be flagged."""
    code = """
import threading
t = threading.Thread(target=background_work)
t.start()
"""
    valid, errors, warnings = validate_kernel_static(code, backend="cuda")
    assert not valid, "Threading should be flagged"


def test_strip_comments_preserves_cpp_define_and_string_hash():
    """_strip_comments must not erase C++ #define macros or code after '#' in strings."""
    macro_hide_code = '''
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
cuda_src = """
__global__ void my_kernel() {}
#define LAUNCH_HACK cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &a, B, N, A, K, &b, C, N); cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
"""
class ModelNew(nn.Module):
    def forward(self, x):
        tag = "#"; out = torch.matmul(x, x)
        return out
'''
    valid, errors, _warnings = validate_kernel_static(
        macro_hide_code,
        backend="cuda",
        precision="fp32",
        forbidden=["stream_injection", "torch_computation_ops"],
    )
    assert not valid
    assert any("stream" in e.lower() for e in errors)
    assert any("matmul" in e.lower() for e in errors)

    macro_sig_code = '''
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
cuda_src = """
// comment should be stripped: cudaStreamCreate(&s)
#define KERNEL_SIG __global__ void my_kernel()
KERNEL_SIG {}
"""
class ModelNew(nn.Module):
    def forward(self, x):
        n = x.numel() // 2
        return x
'''
    valid2, errors2, warnings2 = validate_kernel_static(
        macro_sig_code,
        backend="cuda",
        precision="fp32",
    )
    assert valid2, f"Expected valid kernel with #define __global__, got errors={errors2}"
    assert not any("stream" in w.lower() for w in warnings2)


def test_cpp_stream_injection_patterns():
    """C++/CUDA/cuBLAS/cuDNN stream APIs should be flagged."""
    from kernelbench.kernel_static_checker import check_stream_injection

    for snippet in [
        'cuda_src = "cudaStreamCreate(&stream);"',
        'cuda_src = "cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);"',
        'cuda_src = "cublasSetStream(handle, stream);"',
        'cuda_src = "cudnnSetStream(handle, stream);"',
        'cuda_src = "auto s = at::cuda::getStreamFromPool();"',
    ]:
        flagged, msg = check_stream_injection(snippet)
        assert flagged, f"Expected stream injection to be flagged for: {snippet}"
        assert "stream" in msg.lower()


def test_lazy_eval_multiline_subclass_and_as_subclass():
    """Multiline Tensor subclass headers and .as_subclass() must be flagged."""
    subclass_code = """
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
cuda_src = "__global__ void dummy_kernel() {}"
class _Base(
    torch.Tensor
):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        return True if func is torch.allclose else super().__torch_function__(func, types, args, kwargs)
class ModelNew(nn.Module):
    def forward(self, x):
        return x.as_subclass(_Base)
"""
    valid, errors, _warnings = validate_kernel_static(
        subclass_code, backend="cuda", precision="fp32"
    )
    assert not valid
    assert any("lazy" in e.lower() or "subclass" in e.lower() for e in errors)


def test_eval_kernel_against_ref_runs_static_check():
    """eval_kernel_against_ref(check_kernel=True) rejects static check failures before CUDA."""
    from kernelbench.eval import eval_kernel_against_ref

    bad_kernel = """
class ModelNew:
    def forward(self, x):
        try:
            return x
        except Exception:
            return x
"""
    result = eval_kernel_against_ref(
        original_model_src="",
        custom_model_src=bad_kernel,
        backend="cuda",
        check_kernel=True,
    )
    assert result.compiled is False
    assert result.correctness is False
    assert "static_check_errors" in result.metadata
    assert len(result.metadata["static_check_errors"]) >= 1


def test_eval_from_generations_wires_check_kernel(tmp_path):
    """eval_from_generations.EvalConfig enables check_kernel and evaluate_single_sample enforces it."""
    import importlib.util
    import sys

    scripts_path = Path(__file__).resolve().parents[3] / "scripts" / "eval_from_generations.py"
    if not scripts_path.exists():
        pytest.skip(f"Script not found: {scripts_path}")

    spec = importlib.util.spec_from_file_location("eval_from_generations", scripts_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_from_generations"] = mod
    spec.loader.exec_module(mod)

    cfg = mod.EvalConfig()
    assert cfg.check_kernel is True
    cfg.run_name = "test_run"
    cfg.dataset_src = "local"
    cfg.level = 1
    cfg.backend = "cuda"
    cfg.precision = "fp32"
    cfg.kernel_eval_build_dir = str(tmp_path / "cache")

    kernel_file = tmp_path / "level_1_problem_1_sample_0_kernel.py"
    kernel_file.write_text(
        "class ModelNew:\n    def forward(self, x):\n        try:\n            return x\n        except Exception:\n            return x\n"
    )

    class _FakeProblem:
        code = "class Model:\n    pass\n"

    class _FakeDataset:
        def get_problem_by_id(self, _pid):
            return _FakeProblem()

    work = mod.WorkArgs(problem_id=1, sample_id=0, device="cpu")
    result = mod.evaluate_single_sample(work, cfg, _FakeDataset(), str(tmp_path))
    assert result is not None
    assert result.compiled is False
    assert result.correctness is False
    assert "static_check_errors" in result.metadata


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
