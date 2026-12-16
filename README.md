# Affine intensity invariance by design: a study of SEqSI

Portfolio project 8 in IDATG2208 Machine Learning (NTNU, 2026). It re-examines SEqSI
(Messaoudi et al., *Designing Affine-Invariant Neural Networks for Photometric Corruption
Robustness and Generalization*, ICLR 2026) with a small CNN on CIFAR-10 and Fashion-MNIST, and
compares it with two textbook alternatives: random brightness and contrast augmentation, and
per-image standardization.

SEqSI removes every bias term and makes the kernels of the first convolution sum to zero. The network
then satisfies f(a·x + b) = a·f(x) for a > 0, so its predicted class cannot change under a global
change of brightness or contrast.

## Reproduce

Install PyTorch for your platform (a CUDA build for training, see pytorch.org), then:

```bash
pip install -r requirements.txt
python run_all.py --data-root data
```

`run_all.py` runs the unit tests, trains all 15 variants with five seeds on both datasets (150 models),
evaluates them on every test condition, and writes tables to `results/` and figures to `figures/`.
CIFAR-10 and Fashion-MNIST are downloaded automatically. The CIFAR-10-C corruptions used here
(`gaussian_noise`, `defocus_blur`, `jpeg_compression` and `labels.npy`) must be placed in
`data/CIFAR-10-C/` from https://zenodo.org/records/2535967. Completed runs are skipped, so an
interrupted command can be restarted. With existing results, `python run_all.py --analysis-only`
rebuilds the tables and figures on a CPU.

## Files

| File | Purpose |
|---|---|
| `models.py` | Small CNN with switches for each SEqSI constraint, depth and batch normalization; all variants |
| `data.py` | Datasets, fixed train/validation split (seed 2026), augmentation on the GPU |
| `train.py` | Training with fixed seeds (5, 7, 42, 137, 181) and selection of the best validation epoch |
| `corruptions.py` | Test conditions: affine sweeps with and without clipping, the paper's random conditions, gamma, noise, blur and JPEG |
| `evaluate.py` | Accuracy, agreement, confidence, ECE and NLL for every model and condition; float64 invariance check |
| `analyze.py` | Summaries with 95% intervals, the prespecified paired tests with Holm correction, figures and tables |
| `tests/` | Unit tests of the invariance properties, augmentation and ECE |

The test conditions, endpoints and paired comparisons were committed before any test-set result was
computed (see the Git history).

## Notes

- Model selection uses only the clean validation set; each test condition is evaluated once.
- The reported compute is recorded wall-clock time on one NVIDIA GeForce RTX 3080 Ti (see `results/table_compute.tex`).
- The architecture and the paper's test conditions follow the paper and its official code
  (https://github.com/MounirMessaoudi/SEqSi); no code from that repository is included here.
- AI use: the code was written in dialogue with Claude (Anthropic). I reviewed, ran and tested every
  part, and the report's AI-use statement describes the division of work.
