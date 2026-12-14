# JPEG Recompression-Resilient Image Steganography

Research code accompanying the study **“Content-Adaptive Image Steganography with Authenticated Encryption for Secure Payload Recovery under JPEG Recompression.”**

This repository contains an experimental implementation of content-adaptive payload placement, AES-256-GCM authenticated encryption, interleaved Reed–Solomon error correction, JPEG recompression tests, baseline methods, ablation experiments, and report-generation utilities.

> **Research-use notice:** This code is an experimental research implementation, not a production-ready security or steganography product. The benchmark uses deterministic public fixture keys for reproducibility. Do not use those keys, nonce schedules, or this implementation to protect real or sensitive data.

## Repository contents

| File or folder | Purpose |
|---|---|
| `model.py` | JPEG embedding, payload recovery, AES-GCM authentication, Reed–Solomon coding, and placement logic |
| `run.py` | Parameter tuning and experiment execution |
| `acquire.py` | Downloads the source image collections and prepares the experiment inputs |
| `report.py` | Builds the HTML report and figures from recorded observations |
| `verify.py` | Checks report structure, result records, and authentication-tag rejection |
| `requirements.txt` | Pinned Python dependencies |
| `work/` | Recorded observations, metadata, tuning outputs, detector features, and example data |

## Experimental data

The experiment package refers to the following image collections:

- **Kodak Lossless True Color Image Suite:** 24 images.
- **DIV2K validation set:** 100 held-out images.
- **DIV2K development subset:** 12 images used for parameter tuning.

`acquire.py` downloads the source collections. The original dataset archives and full image collections are not redistributed here. Please observe the dataset providers' terms and attribution requirements. Two decoded Kodak examples are included under `work/examples/` for report illustrations.

The `work/` directory contains the recorded experiment outputs used to regenerate the report without rerunning the image experiments.

## Environment

The supplied dependency pins target **Python 3.12**. A C/C++ compiler toolchain is required for installing some dependencies, including `jpegio`.

## Installation

### Linux / macOS

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY

python3.12 -m venv .venv
source .venv/bin/activate

CC=gcc CXX=g++ python -m pip install --upgrade pip
CC=gcc CXX=g++ python -m pip install -r requirements.txt
```

On Windows, create and activate the virtual environment with:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

A compatible compiler and JPEG development libraries may also be needed, depending on the operating system and Python environment.

## Reproduce the experiments

Run these commands from the repository root.

### 1. Download and prepare datasets

```bash
python acquire.py
```

This prepares the Kodak, development, and DIV2K validation image directories under `data/`.

### 2. Tune the protocol parameters

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py tune --workers 6
```

### 3. Run the evaluation

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py run --workers 8
```

### 4. Generate the report

```bash
OPENBLAS_NUM_THREADS=1 python report.py
```

The report is written as `section_4_results.html` in the repository root and can be opened in a web browser.

### 5. Verify the outputs

```bash
python verify.py
```

**Important:** Running the full evaluation overwrites the existing observation logs in `work/`. Back up the supplied results before starting a new run if you want to retain the archived observations.

## Rebuild the report from the supplied results

To regenerate the HTML report using the experiment records already included in `work/`, you do not need to download the datasets or rerun the experiments:

```bash
python -m pip install -r requirements.txt
python report.py
python verify.py
```

## Experimental design and interpretation

The implementation compares the proposed content-adaptive placement strategy with fixed-raster and texture-based placement, and includes ablation variants. Payload recovery uses Reed–Solomon decoding before AES-GCM authentication. The recorded report and observation files should be treated as the authoritative outputs for the supplied run.

The study evaluates robustness under specified JPEG recompression profiles. Results are specific to the evaluated datasets, payload settings, JPEG codec environment, and detector configuration; they should not be interpreted as a general guarantee of robustness or undetectability.

## Dataset sources

- Kodak Lossless True Color Image Suite: https://r0k.us/graphics/kodak/
- ETH Zürich Computer Vision Laboratory — DIV2K: https://data.vision.ee.ethz.ch/cvl/DIV2K/

## Reproducibility and security notes

- The benchmark derives deterministic public fixture keys from the experiment stage. These are for repeatable experiments only.
- Never reuse the benchmark key or nonce schedule in a real application.
- AES-GCM requires nonce uniqueness for each key. A production system needs a carefully designed key-management and nonce-generation strategy.
- The detector results apply only to the evaluated detector, data split, and settings.
- Runtime and results close to decision thresholds may vary with the JPEG codec build and execution environment.

## License

No open-source license is currently specified. Unless a license is added by the copyright holder, the source code remains under the default applicable copyright protections. Choose and add a license before inviting reuse, modification, or redistribution.
