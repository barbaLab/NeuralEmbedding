# Install NeuralEmbedding

The installer supports MATLAB **R2024a, R2024b, R2025a, R2025b, R2026a and
R2026b**. From the NeuralEmbedding folder:

```matlab
report = installNeuralEmbedding;
assert(report.ready);
```

The default installs DataHash, gramm figures and the Python GPFA dependencies,
and checks Statistics and Machine Learning Toolbox and Parallel Computing
Toolbox. Missing or unlicensed MathWorks products prompt for installation through
MathWorks; account permissions and a valid license are still required. Complete
that installation and return to the prompt to recheck. A missing product is
never reported as ready.

On R2026b the installer tries `mpminstall` for File Exchange dependencies.
If a dependency has no mpm package, or on older MATLAB releases, it downloads
the pinned upstream release into `.neuralembedding/matlab`. DataHash's MEX
accelerator is optional. Neither the supported runtime nor the installer calls
Java directly. The archived `deprecated/install` forwards to this entry point;
do not add the archived folder to your path.

For a smaller install, or an offline check:

```matlab
report = installNeuralEmbedding(Python=false, Figures=false, Parallel=false);
audit = installNeuralEmbedding(Mode="check"); % No downloads or Python reconfiguration.
```

`setupNeuralEmbedding` remains the lightweight per-session path setup, including
locally downloaded dependencies. It performs no installation. `SavePath=true`
on the installer explicitly persists the path; the default does not.

## Optional MathWorks products

Signal Processing Toolbox is optional. The installer does not check it, and the
default PCA, FA and short-trial GPFA paths do not use it. Two paths do:

- `levinson`, in the Trench algorithm of the vendored
  `embedding.GPFA.util.invToeplitz.invToeplitz`. Classical GPFA inverts each
  trial's kernel matrix with this function when learning GP timescales
  (`grad_betgam`), and when building the kernel inverse unless
  `ToeplitzBackend='qualifiedMex'` is selected. Its first choice, the Toeplitz
  MEX file, does not resolve from inside the package, so the function falls back
  to `inv` for trials shorter than 150 bins and to the Trench algorithm, and so
  `levinson`, for trials of 150 bins or more. Without the toolbox, a classical
  GPFA fit with trials of 150 or more bins fails with "levinson requires Signal
  Processing Toolbox".
- `hamming`, for the non-default frequency-GPFA taper `gpfaBackend.taper =
  'hamming'`. Without the toolbox this option raises `embedding:Dependency`; the
  default `taper = 'none'` does not need it.

## Python selection and installation

The installer intersects the [MathWorks Python compatibility table](https://www.mathworks.com/support/requirements/python-compatibility.html)
(checked 17 November 2026) with the versions supported by NE's pinned GPFA stack:

| MATLAB release | Python minor versions accepted by the installer |
|---|---|
| R2024a | 3.11 |
| R2024b, R2025a, R2025b | 3.11, 3.12 |
| R2026a, R2026b | 3.11, 3.12, 3.13 |

Only standard 64-bit CPython with the same architecture as MATLAB is accepted.
Microsoft Store and free-threaded builds are rejected. Python 3.14 is supported
by MATLAB R2026b but is outside this pinned GPFA stack. Unknown MATLAB releases
require an explicit registry update rather than guessed compatibility.

The installer reuses a compatible base interpreter when one is available.
Otherwise, R2026b first offers **MATLAB Support for Python 3.13** through
MATLAB's interactive support-package installer. If unavailable or declined,
the fallback downloads from **python.org**, selecting the newest published
installer for a compatible minor version. On Windows it verifies the Python
Software Foundation signature and installs per user without adding to PATH.
On macOS the official package installer needs user interaction. On Linux the
fallback compiles a shared-library CPython under `.neuralembedding`; a C compiler
and the platform's Python build prerequisites must already be available.
Security-only branches can have newer source releases than binary installers.

Select a base or source explicitly when needed:

```matlab
report = installNeuralEmbedding(PythonExecutable="C:/Python312/python.exe");
report = installNeuralEmbedding(PythonSource="python.org");
```

Packages are installed in the dedicated `.neuralembedding/venv`, never into the
base interpreter or a global Python installation. `Environment="..."` selects
another new NE-owned environment. The installer refuses to modify an existing
unmarked environment; use `Mode="check"` to audit one. Existing loaded Python
sessions are not terminated: a conflicting interpreter produces a restart-required
report with the command to run after restarting MATLAB.

Installation runs `pip check`, checks exact package pins and the pinned GPFA
source fingerprints, imports the scientific libraries, then verifies the MATLAB
bridge. GitHub commit requirements use immutable archives so Git is not needed.
The installer records its report, Python package freeze, resolved requirements,
source fingerprints and install log under `.neuralembedding`. This directory is
ignored by Git. GPU drivers and CUDA-specific PyTorch wheels remain an explicit
optional choice; see below and [GPFA setup](docs/how-to/gpfa-backends.md).

## Select Torch during installation

Torch is already part of the GPFA requirements. To install the CUDA 12.4 build
as part of toolbox setup, start a fresh MATLAB session and run:

```matlab
installReport = installNeuralEmbedding(TorchBackend="cu124", ...
    ExtraRequirements=fullfile(pwd, 'python', 'requirements-validation.txt'));
assert(installReport.ready);
```

`TorchBackend="default"` keeps an existing compatible build and uses normal
requirements installation for a new environment. `"cpu"` explicitly selects
the CPU build; `"cu124"` selects the CUDA 12.4 build of the pinned Torch version.
The workstation needs an NVIDIA GPU and driver compatible with that build.
These wheel indexes are published in the [PyTorch previous-version instructions](https://pytorch.org/get-started/previous-versions/#v260).

The selected Torch wheel is installed before the remaining Python requirements
and before MATLAB loads Python. An existing CPU wheel is replaced when CUDA
is selected; an already matching build is reused. Setup verifies the runtime,
CUDA availability and a small GPU operation before reporting GPU readiness.
GPU driver/kernel incompatibility remains an installation failure rather than
being accepted as working GPU support. Explicit build installation into an
environment already loaded by MATLAB requires a MATLAB restart first.

## Batch use and future dependencies

`Prompt=false` never waits for user input. Missing licensed MATLAB products or
an interactive macOS/support-package installation remain visible as incomplete;
the installer does not bypass those installation steps.

Add File Exchange packages/toolboxes to `installation.manifest`, and add Python
requirements to its requirements list or pass additional files:

```matlab
report = installNeuralEmbedding(ExtraRequirements="custom/requirements-extra.txt");
```

Full GPFA validation also needs `python/requirements-validation.txt`.
The [validation launcher](docs/validation/gpfa-backends.md) selects a compatible
environment for the running MATLAB release and can install those extras with
`Setup=true`. This avoids reusing a Python 3.12/3.13 environment on R2024a.

Conflicting requirements fail installation. Keep compatible versions explicit
when extending the stack. MATLAB compatibility selection is tested for all six
releases; runtime checks are executed on locally available releases, rather than
claimed for installations that were not exercised.

Local Windows verification on 17 November 2026 passed 17 MATLAB tests each on
R2024b and R2026b with Java disabled, plus six Python bootstrap tests. A clean
official CPython 3.12.10 installation passed both MATLAB bridge checks; repeat
installation, gramm drawing, and small fits with both Python GPFA backends also
passed. The interactive MathWorks installation dialogs and macOS/Linux runtime
installation paths were not exercised in this verification.

## Setup and tests

Use `installNeuralEmbedding` for dependency installation on MATLAB R2024a–R2026b;
see [installation and compatible Python versions](#python-selection-and-installation).

MATLAB R2024b is the development environment. Statistics and Machine Learning Toolbox supplies percentile calculations. Parallel Computing Toolbox is optional for analysis and required by the serial/parallel equivalence test. The vendored Yu et al. GPFA implementation supplies exact inference and EM, with repaired integration, likelihood checks and covariance accumulation.

Hashing requires [DataHash](https://github.com/stefanopradella/DataHash) 1.9.0
or later, which runs without Java. On R2026b or later, run
`mpminstall("datahash")`. On R2024b, install `DataHash.mltbx` from the DataHash
release or add its standalone `DataHash.m` to the MATLAB path. Its MEX accelerator
is optional. `setupNeuralEmbedding` does not download dependencies. File hashes
remain SHA-256 of raw bytes; data hashes retain MATLAB serialization and remain
release-specific. The package also records processor counts without Java.

```matlab
root = 'C:\Users\fedba\Documents\MATLAB\NeuralEmbedding';
addpath(root);                 % do not recursively add package directories
addpath(fullfile(root,'tests'));
results = run_all(fullfile(tempdir,'NeuralEmbedding_tests'));
```
