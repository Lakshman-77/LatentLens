# LatentLens user guide

[Project overview](../README.md) · [Architecture](architecture.md) · [Reference inputs](../reference/README.md)

A NumPy engine for studying how much information a digit classifier needs. Train six pipelines, compare their accuracy on identical noisy images and inspect saved results in a browser.

## Offline digit playground

Open `LatentLens.html` in a modern browser. The standalone file embeds all six Phase 2 models, 80 labeled validation examples and the available Phase 3 reports. No server, external assets or Python installation are needed to use the exported file.

1. Select a sample or draw one digit. For uploads, use a high-contrast PNG, JPEG or WebP under 10 MB with a plain background. The browser crops the foreground, preserves its aspect ratio and centers the digit in a 28×28 grid. The five classes are **1, 3, 4, 8 and 9**. Every nonblank image receives a prediction from this set, even if it shows something else.
2. Choose Gaussian, salt-and-pepper or masking noise. The slider changes pixel selection probability. The shuffle button changes the random pattern. All models see the same corrupted pixels. Standard normal values remain unclipped during inference and are clipped for display.
3. Select a reconstruction to enlarge it alongside clean and corrupted inputs. MSE averages squared pixel differences from the original clean input. Only PCA and the three autoencoders have decoders. The classifier uses the encoded features directly.
4. Filter the classifier table with **Models**. Click a row to see all five scores. Colored predictions show agreement with known sample labels. Drawings and uploads have no ground truth. Confidence is the maximum softmax score.
5. **Export results** saves JSON with normalized pixels, corrupted input, noise settings, selected models, probabilities and any reconstructed pixels. Uploaded files stay local. Exported JSON includes the processed image, so review before sharing.
6. **Benchmarks** shows previously recorded validation curves and CPU timings. These are separate from the current image’s live predictions.

### Explain a prediction

Open **Explain CNN** with a sample, drawing or upload. Switch between clean and corrupted input. Pick a class to compare the five Grad-CAM overlays. The browser differentiates the class logit with respect to the final 8 × 8 × 16 post-ReLU maps, averages each channel’s gradient over space and applies ReLU to the weighted sum. Each map is normalized separately and bilinearly enlarged. Compare locations across maps. Color intensity is relative within each map and cannot establish causation.

Select a stage in **Layer explorer**. Channel thumbnails can be ranked by mean activation or channel number. Click a cell in the activation map or use arrow keys. **Peak** selects the strongest response in that channel. The dashed outline shows all input pixels that could affect that unit. The four spatial stages have receptive fields measuring 5, 6, 14 and 16 pixels per side. The green box surrounds the four-connected half-peak region of the absolute guided gradient after a 3 × 3 mean filter. Inactive units may have no response. The dense and softmax stages show hidden activations, logits and probabilities.

The receptive-field walk, neuron boxes, confusion counts and recall calculations adapt Group 08’s DL5B notebook. The browser ports the notebook’s activation ranking, guided ReLU rule, gradient patch estimate and class-specific Grad-CAM from TensorFlow to the smaller A5A digit CNN. These maps explain the loaded digit CNN. The original VGG19 weights and Caltech labels are separate from this project.

In the playground, click a reconstruction to see the absolute error from the clean image. Warmer pixels show larger errors, clipped at one for display. The MSE calculation uses the unclipped values.

### Explore mistakes

**Latent space** uses a fixed balanced subset of 500 clean validation images, 100 per digit, sampled with seed 42. The matrix and error counts describe this subset. The benchmark tab uses the full validation set. Select a matrix cell or point and click an example below to reopen it without noise. For example, choose CNN and the row for 3, column for 8. Compare the heatmaps for both labels.

The projection uses the encoder output or the last dense hidden layer. PCA places the current clean and noisy inputs on the same axes as the reference examples. Its variance indicator reports the fraction retained in two dimensions. Optional t-SNE uses precomputed Euclidean distances, perplexity 30 and seed 42 to display local neighborhoods of the fixed examples. Cluster sizes and global separations can be misleading. Neither visualization changes training or predictions.

### Rebuild the dashboard

```sh
python -m pip install -e '.[visualization]'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m latentlens dashboard --tsne
```

For a NumPy-only projection, omit the visualization extra and run `python -m latentlens dashboard`. The exporter reads the default checkpoints from `reference/models` and validation examples from `reference/digits.npz` in a fresh checkout. To use a new model set, supply `--models runs/baseline --out baseline.html` with exactly one checkpoint per architecture family. Custom exports omit the original benchmark reports. The browser uses JavaScript inference with the saved float32 arrays. It uses a different seeded noise generator from NumPy. Compare identical pixel arrays across runtimes using the exported JSON. With Node.js and the local artifacts available, `python -m unittest tests.test_dashboard` verifies browser-model calculations against NumPy.

## Run locally

From the project directory with Python 3.10+ and NumPy and Pillow installed, run

```sh
python -m latentlens
python -m latentlens --architecture 2 --optimizer nag --batch-size 64 --epochs 10
python -m unittest -v
```

In a fresh virtual environment, install with `python -m pip install -e .`. Commands use the optional local `data/digits.zip` when present and otherwise use `reference/digits.npz`. Reproduction scripts always use the tracked snapshot. Use `--data PATH` to supply another archive containing train, val and test directories with digit subdirectories 1, 3, 4, 8 and 9. Images are read directly from the archive as 28×28 grayscale arrays scaled to [0, 1]. Class indices 0–4 follow that digit order.

The default command trains a 784 → 128 → 64 → 32 → 5 network on 11,385 examples using Adam, learning rate 0.001, batch size 128, seed 42 and five epochs. A local run with Python 3.12 and NumPy 1.26.4 classified 3,680 of 3,795 validation images correctly (96.97%). This is a development baseline. The default command keeps weights in memory. The comparison command saves the full pipeline. Only an explicit evaluation with `--split test` reads the held-out test images.

Use `--help` for settings. The CLI uses mini-batches of 128 by default except for full-batch GD. To reproduce the original update schedules, call `train_classifier` without a batch size. SGD, momentum, NAG and Adam then use one example per update, while batch GD, AdaGrad and RMSProp use all training examples.

## CNN benchmarking and robustness

Phase 3 keeps the original NumPy convolution, pooling and backward path in `Phase2CNN` as a baseline. The default CNN uses packed patch matrices for convolution, reuses them for filter gradients, combines ReLU with pooling and skips the unused gradient of the input image. Inference omits the backward cache. The classifier, loss, optimizer interface, data loader and NPZ format are shared with Phase 2.

PyTorch is optional. In a new environment use `python -m pip install -e '.[benchmark]'`. From the project directory, use the included reference checkpoints or substitute the checkpoints from your own comparison.

```sh
python -m latentlens benchmark reference/models/006-cnn.npz --batches 1 32 128 --repeats 40 --out runs/new-speed
OPENBLAS_NUM_THREADS=1 python -m latentlens robustness reference/models/*.npz --levels .1 .2 .3 .4 .5 --seeds 1042 1043 1044 --out runs/new-noise
OPENBLAS_NUM_THREADS=1 python -m latentlens compare --models cnn --epochs 5 --eval-noise 0 .2 --out runs/new-training
```

Choose a fresh output directory for each run. The first two commands generate `report.html`, `report.json` and `results.csv`. The archived measurements are in `reference/benchmark` and `reference/robustness`. The training command writes a standard comparison, including a new checkpoint.

### CPU measurements

Single-thread Apple silicon CPU, Python 3.12.4, NumPy 1.26.4 and PyTorch 2.14.0. Times below are median milliseconds per batch. Each implementation receives the same float32 weights and preloaded inputs. PyTorch uses CPU functional operations and autograd with the NHWC flattening order preserved. Tensor conversion, checkpoint loading and data I/O are excluded. Timing order rotates after three warm-ups, with 40 measured repeats per engine. Raw samples and p95 timings are saved.

| Operation | Batch | Phase 2 | Optimized | PyTorch | NumPy speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inference | 1 | 0.2030 | 0.0744 | 0.0447 | 2.73× |
| Inference | 32 | 4.1631 | 1.3128 | 0.5772 | 3.17× |
| Inference | 128 | 16.6141 | 5.2362 | 2.4656 | 3.17× |
| SGD step | 1 | 0.9835 | 0.2753 | 0.2154 | 3.57× |
| SGD step | 32 | 11.9521 | 3.0079 | 1.9080 | 3.97× |
| SGD step | 128 | 48.4994 | 12.5779 | 7.6724 | 3.86× |

Inference includes softmax. SGD measures forward pass, cross-entropy, backward pass and parameter update at learning rate 0.001 on a repeated batch. All engines start from the same checkpoint for each batch size. Training step measurements do not establish time to convergence. The benchmark checks loss, probabilities and all eight parameter gradients on 64 training images. All three engines agreed on 3,795 of 3,795 validation decisions with the shared checkpoint (98.39% accuracy). PyTorch was faster at all measured sizes.

A separate optimized run trained for five Adam epochs in 8.36 seconds and reached 98.42% validation accuracy. Small rounding differences can affect the training trajectory. This fresh run is separate from the shared-weight comparison.

### Robustness analysis

Use `--kinds gaussian salt-pepper mask` to choose corruption families. Gaussian adds unclipped standard normal noise, salt and pepper replaces selected pixels with zeros or ones in equal proportions on average, and masking zeros selected pixels. Selection is independent per pixel. Each trial shares its inputs across all models. The clean baseline runs once per model. CSV rows include mean, population standard deviation and worst accuracy as fractions, plus the clean-to-corrupted drop in percentage points. JSON includes per-trial confusion matrices, log loss and reconstruction MSE where available.

The following means use 20% pixel selection probability and three corruption seeds on the original validation split. The six Phase 2 checkpoints are fixed. This measures sensitivity to corruption patterns, without measuring variation across training seeds.

| Model | Clean | Gaussian | Salt and pepper | Masking |
| --- | ---: | ---: | ---: | ---: |
| Dense | 96.97% | 72.09% | 47.25% | 94.76% |
| PCA | 96.39% | 90.19% | 87.64% | 93.91% |
| Shallow AE | 96.15% | 77.72% | 79.03% | 93.53% |
| Deep AE | 96.15% | 74.43% | 71.44% | 93.84% |
| Denoising AE | 96.13% | 89.88% | 88.60% | 94.21% |
| CNN | 98.39% | 74.32% | 71.86% | 97.24% |

## Compare models

Run these from the project directory. After running the commands, open `runs/baseline/comparison.html` or `runs/grid/comparison.html` in a browser to change metrics and sort by clean or noisy accuracy.

```sh
# Train all six models and compare clean and corrupted validation images
python -m latentlens compare --eval-noise 0 .2 --out runs/baseline

# Compare two representations, two widths and two classifier optimizers
python -m latentlens compare --models pca ae --dims 32 64 --optimizers adam nag \
  --epochs 2 --ae-epochs 2 --eval-noise 0 .2 --out runs/grid

# Score saved models at new noise levels without training
python -m latentlens evaluate runs/baseline/*.npz --eval-noise 0 .1 .2 .4
```

Omit `--out` for a timestamped directory. Existing directories are protected. Use `python -m latentlens compare --help` for all controls.

| Flag | What changes |
| --- | --- |
| `--models dense pca ae deep dae cnn` | Raw pixels, PCA, shallow, deep and denoising encoders with dense classifiers, plus the CNN |
| `--dims 32 64` | Feature widths for PCA and autoencoders |
| `--architectures 1 2 3` | Dense hidden widths of 128→64→32, 256→128→64→32 or 256→128→64→32→16 |
| `--optimizers adam nag` | Classifier updates. Other options are sgd, batch, momentum, adagrad and rmsprop |
| `--epochs 5 --lr .001 --batch-size 128 --seed 42` | Classifier schedule and shared seed. Batch GD uses every training example per update |
| `--ae-epochs 5 --ae-lr .001 --ae-batch 256 --hidden 400` | Encoder Adam training and deep hidden width |
| `--filters 6 16 --cnn-hidden 64` | CNN channel counts and dense layer width |
| `--noise .2` | Denoising encoder training corruption probability |
| `--eval-noise 0 .2` | Evaluation corruption probabilities shared across models |

PCA uses training images only. Autoencoders use validation reconstruction loss to choose weights. Dense heads train on clean representations. Repeated settings use the same classifier seed and epoch order. For each evaluation level, the noise generator starts from the training seed plus 1000. When rescoring a nondefault seed, pass the corresponding `--noise-seed` (default 1042). Use validation for tuning and reserve `evaluate --split test` for final evaluation.

### Reading a run

Each numbered NPZ contains the classifier, any encoder and decoder or PCA basis, class order, hyperparameters and loss history. Load one with `Pipeline.load(path)` from `latentlens` for inference on normalized arrays of shape (N, 784). Training restarts from initialization. The checkpoint omits optimizer state.

The matching JSON records configuration, history and metrics. The CSV contains a row per model and evaluation noise level. Confusion matrices use true labels as rows and predictions as columns. Reconstruction MSE compares reconstructed pixels with clean originals. Fit time includes representation learning and training loss checks. Inference time measures one warmed validation pass divided by sample count, including feature extraction and excluding reconstruction. Checkpoint size includes the decoder when present. For timing comparisons, run one experiment at a time on an idle machine.

### Local validation comparison

Five classifier epochs, five encoder epochs where applicable, Adam, 64 features for compressed representations and seed 42. All models used the same 11,385 training images and 3,795 validation images. Noise selects pixels independently and adds standard normal samples without clipping.

| Pipeline | Clean | 20% pixel corruption |
| --- | ---: | ---: |
| Dense | 96.97% | 73.15% |
| PCA | 96.39% | 90.14% |
| Shallow AE | 96.15% | 78.10% |
| Deep AE | 96.15% | 75.76% |
| Denoising AE | 96.13% | 89.67% |
| CNN | 98.39% | 74.20% |

These are single-seed validation results. Use the isolated benchmark for speed comparisons.

## Engine and origins

Adapted from the Group 08 deep learning coursework by the three original group members.

| Module | Reused implementation |
| --- | --- |
| dense, optimizers, training | A3 tanh classifier, backpropagation, optimizer updates and deterministic shuffling |
| autoencoder | A4 shallow and deep encoders, masked Gaussian noise, Adam and validation-based early stopping |
| pca | A4 training-set centering, eigenvectors, projection and reconstruction |
| layers, tests/reference | A5A convolution, ReLU, max pooling and reference kernels |
| data | A5A archive loader adapted for both A4 and A5A datasets |

LatentLens adds a package API, configurable widths, bounded training, a command-line runner and regression tests. The CNN adapts A5A's full forward and backward passes to the A3 optimizer interface. It uses two 5×5 convolutions with ReLU and 2×2 max pooling, followed by a dense hidden layer and softmax. Pooling and input gradients use vectorized NumPy operations.

## Try a denoising autoencoder

```python
import numpy as np
from latentlens import build_autoencoder, gaussian_corrupt
from latentlens.data import load_split

rng = np.random.default_rng(42)
train, _ = load_split("reference/digits.npz", "train")
val, _ = load_split("reference/digits.npz", "val")
model = build_autoencoder("1-hidden", 64, rng)
noise = gaussian_corrupt(rng, 0.2)
model.fit(train, train, "mse", 256, 0.001, rng, corrupt=noise,
          X_val=noise(val), T_val=val, max_epochs=5)
print(model.encode(val).shape)  # (3795, 64)
```

The noise probability controls the fraction of pixels selected for additive standard normal noise. Values are left unclipped as in the lab. The clean images remain the reconstruction targets.
