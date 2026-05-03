# AI Invention Research Repository

This repository contains artifacts from an AI-generated research project.

## Research Paper

[![Download PDF](https://img.shields.io/badge/Download-PDF-red)](https://github.com/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/blob/main/paper.pdf) [![LaTeX Source](https://img.shields.io/badge/LaTeX-Source-orange)](https://github.com/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/tree/main/paper_latex)

## Artifacts

### Research

| Title | Demo | Source Code |
|-------|------|-------------|
| [KL-Constrained EM, Misspecified HMMs, Robust Markov](https://github.com/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/tree/main/kl_constrained) | [![View Research](https://img.shields.io/badge/View-Research-green)](https://github.com/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/blob/main/kl_constrained/demo/research_demo.md) | [![Source Code](https://img.shields.io/badge/Source_Code-2962FF)](https://github.com/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/tree/main/kl_constrained/src) |

### Experiments

| Title | Demo | Source Code |
|-------|------|-------------|
| [HMM Order-Misspecification Experiment (Iteration 3)](https://github.com/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/tree/main/hmm_order_missp) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/blob/main/hmm_order_missp/demo/method_code_demo.ipynb) | [![Source Code](https://img.shields.io/badge/Source_Code-2962FF)](https://github.com/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/tree/main/hmm_order_missp/src) |
| [HMM Order-Misspecification Experiment (Iteration 3)](https://github.com/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/tree/main/hmm_order_missp) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/blob/main/hmm_order_missp/demo/method_code_demo.ipynb) | [![Source Code](https://img.shields.io/badge/Source_Code-2962FF)](https://github.com/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/tree/main/hmm_order_missp/src) |
| [HMM Order-Misspecification Experiment (Iteration 3)](https://github.com/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/tree/main/hmm_order_missp) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/blob/main/hmm_order_missp/demo/method_code_demo.ipynb) | [![Source Code](https://img.shields.io/badge/Source_Code-2962FF)](https://github.com/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/tree/main/hmm_order_missp/src) |

### Evaluations

| Title | Demo | Source Code |
|-------|------|-------------|
| [KL-BW Symmetric Outlier & Statistical Rigor Evaluation](https://github.com/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/tree/main/kl_bw_symmetric) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/blob/main/kl_bw_symmetric/demo/eval_code_demo.ipynb) | [![Source Code](https://img.shields.io/badge/Source_Code-2962FF)](https://github.com/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/tree/main/kl_bw_symmetric/src) |
| [KL-BW Symmetric Outlier & Statistical Rigor Evaluation](https://github.com/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/tree/main/kl_bw_symmetric) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/blob/main/kl_bw_symmetric/demo/eval_code_demo.ipynb) | [![Source Code](https://img.shields.io/badge/Source_Code-2962FF)](https://github.com/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde/tree/main/kl_bw_symmetric/src) |

## Repository Structure

Each artifact has its own folder with source code and demos:

```
.
├── <artifact_id>/
│   ├── src/                     # Full workspace from execution
│   │   ├── method.py            # Main implementation
│   │   ├── method_out.json      # Full output data
│   │   ├── mini_method_out.json # Mini version (3 examples)
│   │   └── ...                  # All execution artifacts
│   └── demo/                    # Self-contained demos
│       └── method_code_demo.ipynb # Colab-ready notebook (code + data inlined)
├── <another_artifact>/
│   ├── src/
│   └── demo/
├── paper.pdf                    # Research paper
├── paper_latex/                 # LaTeX source files
└── README.md
```

## Running Notebooks

### Option 1: Google Colab (Recommended)

Click the "Open in Colab" badges above to run notebooks directly in your browser.
No installation required!

### Option 2: Local Jupyter

```bash
# Clone the repo
git clone https://github.com/AMGrobelnik/ai-invention-b9e397-robust-parameter-learning-under-hmm-orde
cd ai-invention-b9e397-robust-parameter-learning-under-hmm-orde

# Install dependencies
pip install jupyter

# Run any artifact's demo notebook
jupyter notebook <artifact_folder>/demo/
```

## Source Code

The original source files are in each artifact's `src/` folder.
These files may have external dependencies - use the demo notebooks for a self-contained experience.

---
*Generated by AI Inventor Pipeline - Automated Research Generation*
