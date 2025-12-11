# Balmus et al. 2025 - PLoS Computational Biology

This repository contains the computational code for the manuscript "Balmus et al. 2025" submitted to PLoS Computational Biology.

## Overview

This project implements Gaussian Process emulation, History Matching (HM), and Markov Chain Monte Carlo (MCMC) methods for cardiovascular model calibration using a modified version of the Korakianitis & Shi model. 
The analysis is performed under different physiological conditions (rest, active) with and without volume constraints.

## Repository Structure

```
.
├── LICENSE                   # MIT License
├── requirements.txt          # Python dependencies
└── src/                      # Source code
    ├── utils.py              # Core utilities for GP emulation
    ├── utils_hm.py           # History matching utilities
    ├── utils_mcmc.py         # MCMC utilities
    ├── script_F_*.py         # Emulator training scripts
    ├── script_HM_*.py        # History matching scripts
    └── script_MCMC_*.py      # MCMC inference scripts
```

### Script Naming Convention

Scripts follow the pattern: `script_{METHOD}_{CONDITION}_{CONSTRAINT}.py`

- **METHOD**: `F` (emulator fitting), `HM` (history matching), or `MCMC` (inference)
- **CONDITION**: `rest`, `act` (active), or `pt` (patient-specific)
- **CONSTRAINT**: `w_volume` (with volume constraint) or `no_volume` (without volume constraint)

## Installation

### Requirements

- Python 3.x
- Dependencies listed in `requirements.txt`

### Setup

```bash
# Clone the repository
git clone https://github.com/CEMRG-publications/Balmus_2025_PLoSCompBio.git
cd Balmus_2025_PLoSCompBio

# Install dependencies
pip install -r requirements.txt
```

### Key Dependencies

- `gpytorch` - Gaussian Process regression
- `GPErks` - [link](https://github.com/stelong/GPErks) GP emulation and history matching framework
- `emcee` - MCMC sampling
- `modularcirc` - Cardiovascular circulation model
- `scikit-learn` - Machine learning utilities
- `numpy`, `pandas` - Data manipulation
- `matplotlib` - Visualization
- `GiessenDataAnalysis` - [link](https://github.com/MaxBalmus/GiessenDataAnalysis)

## Citation

If you use this code in your research, please cite:

```
Balmus et al. (2025). **Towards precision physiology: Data-driven personalised models for dynamic characterisation of patient physiology at rest and during exercise**. PLoS Computational Biology.
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

For questions or issues, please open an issue on the GitHub repository or contact the authors through the publication.

## Acknowledgments

This work uses the ModularCirc framework for cardiovascular modeling and the GPErks package for Gaussian Process emulation and history matching.
