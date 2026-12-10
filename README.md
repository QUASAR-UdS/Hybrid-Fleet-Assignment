# Hybrid column generation with neutral atoms

A hands-on tutorial for the workshop *Quantum algorithms inside operations-research workflows*. It solves a fleet-assignment problem by column generation, using a quantum routine as the pricing subsolver (a maximum-weight independent set problem):

- **Neutral atoms** (analog), with [QoolQit](https://github.com/pasqal-io/qoolqit) and Pulser emulation
- **QAOA** (gate-based), with Qiskit
- **Classical baselines**, with HiGHS

Everything is emulated locally. No quantum hardware or cloud account is needed.

It follows Perron, Bérubé-Lauzière & Drouin-Touchette, *Leveraging analog neutral-atom quantum computers for diversified pricing in hybrid column-generation frameworks*, Phys. Rev. A **113**, 022617 (2026).

Careful: This tutorial has been written entirely by Claude Code, and should be treated as an experiment. As far as I can tell, everything from the paper is correctly implemented, but errors and confusions could still slip in.

## Setup

You need **Python 3.12 or 3.13** (tested with 3.13). Check with `python3 --version`.

### 1. Clone the repository

```bash
git clone <repository-url>
cd <repository-folder>
```

### 2. Create and activate a virtual environment

Linux / macOS / WSL:

```bash
python3.13 -m venv .venv      # or python3.12
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
```

On Ubuntu or Debian, if creating the environment fails, install the `venv` package first (e.g. `sudo apt install python3.13-venv`).

If you use conda, deactivate it first (`conda deactivate`) so that it does not shadow the Python you picked.

### 3. Install the dependencies

```bash
python -m pip install --upgrade pip
```

**Linux / WSL without an NVIDIA GPU (recommended for this tutorial):** QoolQit depends on PyTorch, and the default Linux build downloads several GB of CUDA libraries that the tutorial does not use. Install the CPU build first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Then, on all platforms:

```bash
pip install -r requirements.txt
```

## Run the tutorial

With the environment activated:

```bash
jupyter lab hybrid_cg_neutral_atoms.ipynb
```

In **VS Code**, open the notebook, click *Select Kernel* (top right), and choose the Python interpreter in `.venv`.

Run the cells from top to bottom. The whole notebook takes about seven minutes on a laptop.

## Files

| File | Content |
|---|---|
| `hybrid_cg_neutral_atoms.ipynb` | The tutorial |
| `fleet_cg.py` | Problem instances, QUBO analysis, exact ILP, column-generation loop, classical pricers |
| `qaoa_mwis.py` | QAOA pricer (Qiskit) |
| `na_mwis.py` | Neutral-atom pricer: embeddings, pulses, emulation (QoolQit / Pulser) |
| `requirements.txt` | Python dependencies |
