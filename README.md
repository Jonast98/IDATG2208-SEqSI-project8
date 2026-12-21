# SEqSI under brightness and contrast changes

[![tests](https://github.com/Jonast98/IDATG2208-SEqSI-project8/actions/workflows/tests.yml/badge.svg)](https://github.com/Jonast98/IDATG2208-SEqSI-project8/actions/workflows/tests.yml)

Portfolio project 8 in IDATG2208 Introduction to Machine Learning at NTNU, autumn 2026. The report is in [`report.pdf`](report.pdf).

The project reproduces and extends SEqSI from Messaoudi et al.,
[Designing Affine-Invariant Neural Networks for Photometric Corruption Robustness and Generalization](https://proceedings.iclr.cc/paper_files/paper/2026/file/c9c54ac0dd5e942b99b2b51c297544fd-Paper-Conference.pdf)
(ICLR 2026). SEqSI removes all biases from a CNN and makes the kernels of the first convolution sum to zero.
The network then satisfies f(λx + μ) = λ f(x) for λ > 0, so a global change of brightness or contrast cannot
change the predicted class.

The authors' code is at <https://github.com/MounirMessaoudi/SEqSi>.

I compare this built-in invariance with two simpler ways of getting it, brightness and contrast augmentation and
per-image standardization, and look at what the guarantee does not cover. I trained 15 variants of a small CNN
with five seeds each on CIFAR-10 and Fashion-MNIST (150 models), evaluated them under up to 63 test conditions
and tested 54 comparisons that I fixed before computing any test results.

![Test accuracy under brightness shifts and contrast changes, mean and 95% interval over five seeds](docs/affine_accuracy.png)

## Main results

| Model | CIFAR-10 clean | CIFAR-10 affine | Fashion-MNIST clean | Fashion-MNIST affine |
|---|---|---|---|---|
| Standard CNN | 75.1 ± 0.7 | 58.6 ± 2.2 | 90.5 ± 0.3 | 65.2 ± 3.0 |
| SEqSI | 75.6 ± 1.1 | 75.6 ± 1.1 | 91.1 ± 0.2 | 91.1 ± 0.2 |
| Standard + augmentation | 75.5 ± 0.7 | 72.0 ± 0.8 | 90.8 ± 0.5 | 89.4 ± 0.7 |
| Standard + per-image standardization | 78.5 ± 0.7 | 78.5 ± 0.7 | 91.7 ± 0.5 | 91.7 ± 0.5 |

Accuracy in %, mean ± 95% *t* half-width over five seeds. "Affine" is the average over twelve global brightness
and contrast changes without clipping. The other variants and endpoints are in `results/table_endpoints_*.tex`.

- SEqSI's predictions did not change under any of the paper's ten invariance settings, including λ = 255 and
  μ = 10. I checked this in float64 on all 10,000 test images.
- The paper's main result also holds at this smaller scale. A random brightness shift costs the standard network
  41.6 points (40.6 in the paper), while SEqSI keeps its clean accuracy.
- Per-image standardization gives the same invariance with equal or slightly higher accuracy and better calibration, 
  although most of its differences from SEqSI were not significant.
- The guarantee applies to the predicted class and not to the confidence. Contrast changes SEqSI's confidence in
  the same way as a softmax temperature. It also does not cover clipped pixels or non-affine corruptions, and
  SEqSI was worse than the standard network under Gaussian noise.
- In an exploratory run with 100 epochs on CIFAR-10, clean accuracy went up by 8 to 9 points, but the difference
  between SEqSI and the standard network stayed about the same.

## Running the code

I used Python 3.11.2. Install PyTorch for your platform first (<https://pytorch.org/get-started/locally/>), then

```bash
pip install -r requirements.txt
```

| What | Command | Time |
|---|---|---|
| Unit tests | `python -m unittest discover tests` | a few seconds on CPU |
| Rebuild all tables and figures from the saved results | `python run_all.py --analysis-only` | under a minute on CPU |
| Run the whole study from scratch | `python run_all.py --data-root data` | about 3 hours on one GPU |

CIFAR-10 and Fashion-MNIST are downloaded automatically. CIFAR-10-C has to be downloaded by hand: put
`gaussian_noise.npy`, `defocus_blur.npy`, `jpeg_compression.npy` and `labels.npy` from
<https://zenodo.org/records/2535967> in `data/CIFAR-10-C/`. Models that are already trained are skipped, so an
interrupted run can be restarted with the same command.

## Files

```
models.py          the small CNN and the 15 variants
data.py            data loading, validation split and augmentation
train.py           training with fixed seeds, best epoch chosen on the clean validation set
corruptions.py     the 63 test conditions
evaluate.py        accuracy, confidence, ECE and NLL per condition, and the float64 invariance check
analyze.py         endpoints, the 54 paired tests with Holm correction, tables and figures
run_all.py         runs everything in order
tests/             17 unit tests
runs/              training histories for the 150 main models (model weights are not stored on GitHub)
runs_long/         training histories for the 100-epoch runs
results/           metrics, test results, compute report and the LaTeX tables used in the report
results_long/      metrics for the 100-epoch runs
figures/           figures used in the report
```

Where the report's tables and figures come from:

| Report | Script | Output |
|---|---|---|
| Table 1, model variants | `models.py` | |
| Table 2, invariance check | `evaluate.py` | `results/invariance_*.csv`, `results/table_invariance.tex` |
| Table 3, comparison with the paper | `analyze.py` | `results/table_paper.tex` |
| Tables 4 and 5, endpoints | `analyze.py` | `results/table_endpoints_*.tex` |
| Table 6, 100-epoch runs | `run_all.py`, `analyze.py` | `results/table_long.tex` |
| Table 7, all paired tests | `analyze.py` | `results/paired_tests.csv`, `results/table_tests.tex` |
| Table 8, compute time | `analyze.py` | `results/table_compute.tex` |
| Figures 1 to 5 | `analyze.py` | `figures/*.pdf` |

## Reproducibility

All variants use seeds 5, 7, 42, 137 and 181, and the validation split uses seed 2026. cuDNN runs in
deterministic mode with TF32 turned off, and one of the unit tests checks that two training runs with the same
seed give identical weights. I chose the best epoch on the clean validation set and evaluated each test condition
once. The 54 comparisons are listed in `CONTRASTS` in `analyze.py`.

GitHub Actions runs the unit tests on every push, rebuilds the tables from the saved results and fails if any
of them differ from the committed versions.

Recorded wall-clock time on one NVIDIA GeForce RTX 3080 Ti:

| Runs | Training | Evaluation |
|---|---|---|
| CIFAR-10 | 1.33 h | 0.35 h |
| Fashion-MNIST | 0.62 h | 0.19 h |
| CIFAR-10, 100 epochs | 0.55 h | 0.05 h |
| Total | 2.49 h | 0.60 h |

## Limitations

The network is much smaller than the paper's (0.29 M parameters) and the main runs are 30 epochs, so absolute
accuracy is about 16 points lower. Five seeds give limited statistical power after correcting for 54 tests.
Except for three CIFAR-10-C corruptions, all test corruptions are synthetic. The report discusses this in more
detail.

## Use of AI

I used Claude (Anthropic) throughout the project to discuss ideas and get inspiration for how to implement different parts of the code.
Some parts of the code were also written with help from Claude, based on my description and the decisions I made along the way.
I used it to discuss the design of the experiments, statistical analysis and visualizations, and to help with debugging.
When working on the report, I mainly used Claude to check grammar, improve the wording and structure, and double-check the numbers against
my results. It also suggested drafts for some parts of the text, which I reviewed before editing the ones I used.

From earlier assignments in this course, I already had some experience implementing gradient descent, cross-validation, preprocessing pipelines,
decision trees, SVMs and CNNs with He initialization, dropout and MC dropout. Having worked with these methods before made it easier
for me to understand the code and judge whether suggestions from Claude made sense. Although Claude was useful, I used it critically and
checked its suggestions against the textbook, the lecture videos, the course material and the paper. Where a suggestion did not fit,
I changed it, used only parts of it or left it out. I ran all 150 training runs and every evaluation myself, read and tested each file,
and reviewed the documentation where I accepted Claude's suggestions.

I made the final decisions throughout the project and take responsibility for the work I have submitted. I can explain how the code works and how
I obtained my results. My use of AI is described in more detail in the report and the accompanying appendix.