# LatentLens

[![Open live demo](docs/images/live-demo.svg)](https://lakshman-77.github.io/LatentLens/)

**Which digit models still work when the input breaks down?** Draw a digit, corrupt its pixels and compare six classifiers on the same image. Follow the prediction through a CNN, inspect its gradients, then find similar mistakes in the validation set.

[Run locally](#run-locally) · [Architecture](docs/architecture.md) · [Reproduce results](#reproduce-results) · [Dashboard guide](docs/guide.md) · [GitHub Pages setup](docs/pages.md)

![LatentLens comparing predictions and four reconstructions of a noisy handwritten eight](docs/images/playground.png)

## What the models learned

The CNN led on clean digits and when pixels were missing. Add Gaussian noise to the same fraction of pixels and the ranking changed. PCA with a 64-feature classifier retained **90.19%** accuracy while the CNN fell to **74.32%**.

| Pipeline | Clean | Gaussian | Salt and pepper | Masked |
| --- | ---: | ---: | ---: | ---: |
| Dense network | 96.97% | 72.09% | 47.25% | 94.76% |
| PCA + dense | 96.39% | **90.19%** | 87.64% | 93.91% |
| Shallow autoencoder + dense | 96.15% | 77.72% | 79.03% | 93.53% |
| Deep autoencoder + dense | 96.15% | 74.43% | 71.44% | 93.84% |
| Denoising autoencoder + dense | 96.13% | 89.88% | **88.60%** | 94.21% |
| CNN | **98.39%** | 74.32% | 71.86% | **97.24%** |

Each corruption column averages three noise seeds at a **20% pixel selection probability** on the same 3,795 validation images. All six checkpoints are fixed. These are five-class validation scores on digits **1, 3, 4, 8 and 9**. Other digits still receive one of these labels. [Raw trials and confusion matrices](reference/robustness/report.json)

## Run locally

From the repository root, use Python 3.12 for the reference environment. The dashboard runs entirely in the browser after export. No server or API key is required.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-repro.txt -e .
python -m scripts.verify
python -m latentlens dashboard --tsne
```

Open **LatentLens.html** in a browser. On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. For a smaller installation with PCA only, install `python -m pip install -e .` and run `python -m latentlens dashboard`.

### Try a failure case

1. In **Latent space**, select CNN. Click the confusion matrix cell for a true 3 predicted as 8.
2. Open the misclassified example and select **Explain CNN**. Compare the Grad-CAM overlays for 3 and 8.
3. Click a feature map, then a neuron. Compare its receptive field with the input region highlighted by guided backpropagation.
4. Return to **Playground**. Switch between masking and Gaussian noise at the same level. Watch how the predictions and reconstruction errors change.

![Class-specific Grad-CAM and the interactive CNN layer explorer](docs/images/explain.png)

<details>
<summary>Explore feature clusters and misclassified digits</summary>

![t-SNE projection with a linked confusion matrix and error examples](docs/images/latent.png)

The explorer uses 500 balanced validation examples. PCA can also place the current input on the plot. t-SNE shows local neighborhoods of the fixed examples. The benchmark tab uses all 3,795 validation images.
</details>

## How it works

```mermaid
flowchart LR
    A["28 × 28 digit"] --> B["Shared noise mask"]
    B --> C["Dense network"]
    B --> D["PCA or autoencoder"]
    B --> E["CNN"]
    D --> F["64 features"]
    F --> G["Dense classifier"]
    F --> H["Reconstruction and pixel error"]
    C --> I["Five class scores"]
    G --> I
    E --> I
    E --> J["Grad-CAM and neuron explorer"]
```

Training, backpropagation, seven optimizer modes and evaluation use NumPy. PyTorch provides an independent numerical and timing reference. The exporter embeds trained arrays, display examples and reports in a single HTML file. JavaScript runs inference and gradients locally. Uploaded images stay on the device.

[Training, browser and deployment diagrams](docs/architecture.md) · [Implementation and attribution](docs/guide.md#engine-and-origins)

## CNN performance

Median milliseconds per batch of 128 on an Apple silicon CPU, one thread, three warm-ups and 40 measured repeats. All engines start with the same weights and preloaded inputs.

| Operation | Original NumPy | Optimized NumPy | PyTorch CPU | NumPy speedup |
| --- | ---: | ---: | ---: | ---: |
| Inference | 16.614 | 5.236 | 2.466 | **3.17×** |
| SGD step | 48.499 | 12.578 | 7.672 | **3.86×** |

Packing convolution patches once, reusing them in backpropagation and skipping gradient caches during inference reduced the NumPy runtime. PyTorch was faster in both measurements. The three implementations agreed on **3,795 of 3,795** validation predictions with the same checkpoint. An SGD step includes loss, gradients and the parameter update. Timing depends on hardware and BLAS configuration.

[Raw timing samples](reference/benchmark/report.json) · [Full methodology](docs/guide.md#cpu-measurements)

## Reproduce results

The [reference snapshot](reference/README.md) includes the six trained models, pixels, labels, reports and integrity manifest. No dataset download is needed. Each experiment writes a fresh directory so previous runs are preserved.

```sh
# Fit all six models from scratch with seed 42
python -m scripts.reproduce train --out runs/fresh

# Check 108 model, noise and severity combinations against the saved scores
python -m scripts.reproduce robustness --out runs/noise

# Install the optional CPU comparison engine and measure three batch sizes
python -m pip install -e '.[benchmark]'
python -m scripts.reproduce speed --out runs/speed
```

Use `python -m scripts.reproduce all --out runs/full` for all three. Open the generated HTML reports or analyze the CSV and JSON outputs. A fresh optimized CNN run reached **98.42%** after five epochs. The dashboard uses the earlier **98.39%** checkpoint for consistent comparisons. Floating-point order can change the training trajectory.

To try a different configuration, run a small grid and select a metric in the generated comparison report.

```sh
python -m latentlens compare --models pca ae --dims 32 64 \
  --optimizers adam nag --epochs 2 --ae-epochs 2 --eval-noise 0 .2
```

## Tests and publishing

Run `python -m unittest discover -v` for model, gradient, serialization, corruption and browser parity checks. Node.js and PyTorch enable the optional checks. [CI](.github/workflows/ci.yml) runs on pushes and pull requests, builds the static site and exercises it in Chromium. Publishing requires a separate manual choice on main. [Deployment instructions](docs/pages.md)

## Credits

LatentLens builds on **Group 08’s deep learning coursework**. The original group implemented dense networks, optimizers, PCA, autoencoders, CNN kernels and visualization experiments. The project integrates those components into a tested package with optimized kernels, matched benchmarks and an offline interactive dashboard. See [module origins](docs/guide.md#engine-and-origins) and [dataset provenance](reference/README.md).
