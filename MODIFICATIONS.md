# SAM 3 / SAM 3.1 — Local Installation & Source Modifications

This document records a **reproducible installation** of this repo for running SAM 3 and
SAM 3.1 (Object Multiplex) inference, and the **source changes** that were required to get
the SAM 3.1 video predictor notebook
([`examples/sam3.1_video_predictor_example.ipynb`](examples/sam3.1_video_predictor_example.ipynb))
working end-to-end.

The installation follows the official [`README.md`](README.md) `Installation` section, with
two tooling substitutions:

- **`mamba`** instead of `conda`
- **`uv pip install`** instead of `pip install`

## Environment this was validated on

| Component | Value |
|-----------|-------|
| OS | Linux 6.8.0 (x86_64) |
| GPU | 2× NVIDIA RTX A6000 (Ampere, compute capability **sm_86**) |
| NVIDIA driver | 580.159.03 (supports CUDA 13.0) |
| System CUDA toolkits | `/usr/local/cuda-12.6` (used for building CUDA extensions) |
| `mamba` | 2.5.0 (miniforge) |
| `uv` | 0.11.2 |
| Python | 3.12 |
| PyTorch | 2.10.0+cu128 |

> **GPU note:** SAM 3.1's FlashAttention-3 path uses **FP8 attention, which is Hopper-only
> (sm_90+)**. On this Ampere card FA3 is unusable and is auto-disabled (see
> [Source modification 2](#2-auto-detect-flashattention-3-support-instead-of-forcing-it-on)).
> On an H100/H200 the same code will use FA3.

---

## Installation steps (reproducible)

All `uv pip install` commands target the env's interpreter explicitly with `--python` so they
work whether or not the env is activated.

### 1. Create the isolated environment

```bash
mamba create -y -n sam3 python=3.12
mamba activate sam3
```

### 2. Install PyTorch with CUDA support

```bash
uv pip install --python ~/miniforge3/envs/sam3/bin/python \
  torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
```

This pulls in `numpy==2.4.4`; it is downgraded to `numpy==1.26.4` in the next step (the `sam3`
package pins `numpy>=1.26,<2`).

### 3. Install the `sam3` package (editable)

```bash
cd ~/repo/sam3
uv pip install --python ~/miniforge3/envs/sam3/bin/python -e .
```

### 4. Install notebook dependencies (not train/dev)

```bash
uv pip install --python ~/miniforge3/envs/sam3/bin/python -e ".[notebooks]"
```

Then install **`pandas`**, which the notebook needs transitively but which the `notebooks`
extra does not declare (see [Note A](#note-a-pandas-is-a-missing-notebooks-dependency)):

```bash
uv pip install --python ~/miniforge3/envs/sam3/bin/python pandas
```

### 5. Optional dependencies for faster inference

```bash
# einops + ninja (einops is already present via the notebooks extra; ninja is needed to
# build CUDA extensions)
uv pip install --python ~/miniforge3/envs/sam3/bin/python einops ninja

# FlashAttention-3 (prebuilt wheel). Installs fine, but is FP8/Hopper-only and is
# auto-disabled at build-predictor time on non-Hopper GPUs (harmless to keep installed).
uv pip install --python ~/miniforge3/envs/sam3/bin/python \
  flash-attn-3 --no-deps --index-url https://download.pytorch.org/whl/cu128

# cc_torch (connected-components CUDA extension). Must be built with:
#   - CUDA_HOME pointing at a system CUDA toolkit (nvcc)
#   - TORCH_CUDA_ARCH_LIST matching the GPU (8.6 for A6000/Ampere; use 9.0 for Hopper)
#   - --no-build-isolation, because cc_torch's setup.py imports torch at build time and
#     uv's default build isolation creates a fresh env without torch.
CUDA_HOME=/usr/local/cuda-12.6 TORCH_CUDA_ARCH_LIST=8.6 \
  uv pip install --python ~/miniforge3/envs/sam3/bin/python \
  --no-build-isolation "git+https://github.com/ronghanghu/cc_torch.git"
```

### 6. Register a Jupyter kernel and authenticate to Hugging Face

```bash
# Jupyter kernel for the env
~/miniforge3/envs/sam3/bin/python -m ipykernel install --user \
  --name sam3 --display-name "Python (sam3)"

# HF auth is required — the SAM 3 / SAM 3.1 checkpoints are gated.
# Request access at https://huggingface.co/facebook/sam3 and https://huggingface.co/facebook/sam3.1
hf auth login   # or: hf auth whoami   to check
```

### 7. Run the notebook

```bash
mamba activate sam3
cd ~/repo/sam3
# GPU 0 may be busy; pin to a free GPU as needed:
CUDA_VISIBLE_DEVICES=1 jupyter notebook examples/sam3.1_video_predictor_example.ipynb
```

Select the **"Python (sam3)"** kernel.

---

## Source modifications

Three code changes were required. All are in the repo sources and were verified with an
end-to-end run of the SAM 3.1 multiplex video predictor (build model → download checkpoint →
text prompt `"person"` → propagate all 270 frames of `assets/videos/0001` → close session).

### 1. Replace deprecated `pkg_resources` with `importlib.resources`

**File:** `sam3/model_builder.py`

**Symptom (hard blocker):** `import sam3` failed immediately:

```
ModuleNotFoundError: No module named 'pkg_resources'
```

**Reason:** `model_builder.py` used `pkg_resources` (from `setuptools`) to locate the bundled
BPE vocab asset. Modern `setuptools` (82.x, installed here) no longer exposes `pkg_resources`
as an importable top-level module, so the import crashed at package import time.

**Change:** removed `import pkg_resources`, added `from importlib.resources import as_file, files`,
and replaced all three call sites:

```python
# before
bpe_path = pkg_resources.resource_filename(
    "sam3", "assets/bpe_simple_vocab_16e6.txt.gz"
)

# after
with as_file(
    files("sam3").joinpath("assets/bpe_simple_vocab_16e6.txt.gz")
) as _bpe_file:
    bpe_path = str(_bpe_file)
```

`importlib.resources` is the stdlib replacement for `pkg_resources` and resolves the on-disk
path correctly for the editable install.

### 2. Auto-detect FlashAttention-3 support instead of forcing it on

**File:** `sam3/model_builder.py`

**Symptom:** building the multiplex predictor succeeded, but the first inference call crashed:

```
RuntimeError: mha_fwd, .../flash_api_stable.cpp:787,
  FlashAttention on Ampere/Ada cards only supports fp16 and bf16 data type
```

**Reason:** `build_sam3_multiplex_video_predictor(...)` defaulted to `use_fa3=True`, and the
notebook calls it with no arguments. The FA3 wrapper in `sam3/perflib/fa3.py` casts inputs to
`torch.float8_e4m3fn` (FP8), which is only supported on **Hopper (sm_90+)**. On the Ampere
A6000 (sm_86) this fails at runtime. All FA3 call sites already have a `scaled_dot_product_attention`
fallback gated on a `use_fa3` flag, so the fix is to select that flag correctly per GPU.

**Change:** added a capability probe and changed the default to `None` (auto):

```python
def _fa3_is_supported() -> bool:
    """FA3 here casts to float8_e4m3fn (Hopper sm90+ only); also needs flash_attn_interface."""
    if not torch.cuda.is_available():
        return False
    try:
        import flash_attn_interface  # noqa: F401
    except Exception:
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 9

def build_sam3_multiplex_video_predictor(
    ...
    use_fa3: Optional[bool] = None,   # was: use_fa3: bool = True
    ...
):
    ...
    if use_fa3 is None:
        use_fa3 = _fa3_is_supported()
        if not use_fa3:
            print(
                "FlashAttention-3 (FP8) is not supported on this GPU; "
                "falling back to scaled_dot_product_attention."
            )
```

An explicit `use_fa3=True`/`False` still overrides the auto-detection. On Hopper this
transparently keeps FA3 enabled.

### 3. Forward only the `init_state` kwargs a given model accepts

**File:** `sam3/model/sam3_base_predictor.py`

**Symptom:** `start_session` (i.e. the `start_session` request in the notebook) crashed:

```
TypeError: Sam3MultiplexTrackingWithInteractivity.init_state()
  got an unexpected keyword argument 'offload_state_to_cpu'
```

**Reason:** the shared `Sam3BasePredictor.start_session` unconditionally passed
`offload_state_to_cpu` to `self.model.init_state(...)`. That parameter exists on the
non-multiplex predictors' `init_state` (`sam3_video_inference.py`, `sam3_tracking_predictor.py`)
but **not** on the multiplex model's `init_state` (`Sam3MultiplexTrackingWithInteractivity.init_state`,
which instead takes `use_torchcodec` / `use_cv2` / `input_is_mp4`). The base class assumed a
single signature. Simply dropping the argument would break the non-multiplex predictors, which
genuinely use it.

**Change:** filter `init_kwargs` down to the parameters the target `init_state` actually
declares (unless it accepts `**kwargs`), using `inspect.signature`. This is signature-agnostic
and correct for every model variant:

```python
import inspect
...
init_signature = inspect.signature(self.model.init_state)
accepts_var_kwargs = any(
    p.kind == inspect.Parameter.VAR_KEYWORD
    for p in init_signature.parameters.values()
)
if not accepts_var_kwargs:
    init_kwargs = {
        k: v for k, v in init_kwargs.items() if k in init_signature.parameters
    }
inference_state = self.model.init_state(**init_kwargs)
```

---

## Notes / gotchas

### Note A: `pandas` is a missing `notebooks` dependency
The notebook imports `sam3.visualization_utils`, which does `import pandas as pd`. `pandas` is
declared only in the `dev` extra in `pyproject.toml`, not in `notebooks`, so a notebooks-only
install is missing it. Installed manually in [step 4](#4-install-notebook-dependencies-not-traindev).
(A cleaner upstream fix would be to add `pandas` to the `notebooks` extra.)

### Note B: `flash-attn-3` is installed but inert on this GPU
It installs cleanly (prebuilt wheel) but cannot run on Ampere (FP8/Hopper-only). Source
modification 2 disables it automatically here, so keeping it installed is harmless. Remove with
`uv pip uninstall flash-attn-3` if desired. Keep it on Hopper.

### Note C: `cc_torch` build requirements
- Needs a system `nvcc` (via `CUDA_HOME`) and `ninja`.
- Needs `TORCH_CUDA_ARCH_LIST` set to the target GPU arch (`8.6` for A6000; `9.0` for H100).
- Needs `--no-build-isolation` under `uv`, because `cc_torch`'s `setup.py` imports `torch` at
  build time and uv's default isolated build env would not have torch.
- The system `nvcc` here is 12.6 while torch is built against cu12.8 — this minor skew was fine
  for building this small extension.

### Note D: "Missing keys" message during model build is benign
Building the model prints `Missing keys (64): ...freqs_cis_real/freqs_cis_imag...`. These are
RoPE rotation buffers that are recomputed at runtime (non-persistent buffers), not learned
weights — safe to ignore.

### Note E: checkpoints are gated
The SAM 3 / SAM 3.1 checkpoints download from Hugging Face and require access approval plus
`hf auth login`. See [step 6](#6-register-a-jupyter-kernel-and-authenticate-to-hugging-face).
