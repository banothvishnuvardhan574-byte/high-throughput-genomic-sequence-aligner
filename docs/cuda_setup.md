# CUDA setup for the aligner

## Requirements

- Python 3.11 or newer and the project dependencies (`numba` and `numpy`).
- A CUDA-capable NVIDIA GPU and a compatible NVIDIA driver.
- A CUDA Toolkit/compiler installation compatible with the installed Numba
  version. Numba must be able to load NVVM (`nvvm.dll` on Windows) to compile
  CUDA kernels. The display driver alone is not sufficient.

## Windows setup

From the repository root, create and populate an environment using the
project's existing setup:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install a compatible NVIDIA CUDA Toolkit and ensure its compiler libraries are
available to the Python process. Confirm that the NVIDIA driver sees the GPU:

```powershell
nvidia-smi
```

Then run the GPU accuracy tests:

```powershell
python -m pytest -q tests\test_gpu_smith_waterman.py
```

The test module skips device-dependent comparisons when
`numba.cuda.is_available()` is false. A successful `nvidia-smi` listing alone
does not confirm that Numba can compile a kernel; a working NVVM installation
is also required.

## Simulator

For functional tests on a machine without a usable CUDA compiler/device, enable
Numba's CUDA simulator before starting Python:

```powershell
$env:NUMBA_ENABLE_CUDASIM = "1"
python -m pytest -q tests\test_gpu_smith_waterman.py
Remove-Item Env:NUMBA_ENABLE_CUDASIM
```

Simulation checks the Python-level kernel logic and CPU/GPU score agreement.
It does not compile PTX, verify the installed CUDA toolchain, exercise actual
GPU memory transfers, or measure GPU performance.
