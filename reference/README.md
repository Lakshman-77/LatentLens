# Reference inputs and measurements

These files let a fresh checkout repeat the six-model experiment offline after installing dependencies. [Return to the project](../README.md).

| Path | Contents |
| --- | --- |
| `digits.npz` | Pixel-only snapshot of the Group 08 five-digit MNIST coursework split. 11,385 training and 3,795 validation examples |
| `models/*.npz` | Six Phase 2 checkpoints with configuration, training history, trained arrays and digit order |
| [benchmark/report.json](benchmark/report.json) | CPU environment, validation agreement, gradient checks and all 40 timings per configuration |
| [robustness/report.json](robustness/report.json) | Baseline scores and three corruption seeds per nonzero level with confusion matrices |
| [sha256.json](sha256.json) | SHA-256 digests for the snapshot, checkpoints and recorded results |

## Data provenance

Group 08 received the digit images as a pre-split JPEG archive described as an MNIST subset in the A5 report. This snapshot preserves the decoded pixel values and original sorted order. It contains digits 1, 3, 4, 8 and 9, each with 2,277 training and 759 validation examples. It excludes source filenames, archive metadata, reports, notebooks and the 3,795 held-out test images. The supplied scores are validation measurements. The original full archive is not distributed here.

The snapshot stores uint8 arrays named `train`, `val`, `train_labels` and `val_labels`. Label indices 0–4 correspond to the digits above. The loader divides pixels by 255 and converts them to float32. To regenerate the snapshot from the original local archive, use a new destination.

```sh
python -m scripts.prepare data/digits.zip build-copy.npz
python -m scripts.verify
```

The preparation command checks exact decoded pixel round trips. Verification checks tracked file digests and clean model predictions. Container bytes can vary across compression libraries. Compare decoded arrays when regenerating with a different toolchain.

## Experiment controls

- Training seed 42, Adam, learning rate 0.001, five classifier epochs and batch size 128. Autoencoders use up to five epochs, Adam, batch size 256 and validation-based checkpoint selection. The denoising encoder uses 20% Gaussian corruption.
- Robustness levels 0%, 10%, 20%, 30%, 40% and 50%. Seeds 1042, 1043 and 1044 vary corruption patterns. Clean predictions are reused. Models see matching inputs in each trial.
- Speed checks use the saved CNN weights, batch sizes 1, 32 and 128, one CPU thread and a matched SGD update. Absolute timings are host-dependent. Recorded runs used macOS arm64, Python 3.12.4, NumPy 1.26.4 and PyTorch 2.14.0. CI uses a separate CPU PyTorch version to check numerical compatibility.

Keep measurements with their original checkpoints. A retrained model is a new experiment even when it uses the same seed. Confirm redistribution rights for the course-derived assets and group contributions before public release.
