# LatentLens architecture

[README](../README.md) · [Experiments](guide.md) · [Site build](pages.md)

## Training and evaluation

```mermaid
flowchart TD
    S["Digit snapshot or local ZIP"] --> L["data.py · labels and normalization"]
    L --> T["11,385 training images"]
    L --> V["3,795 validation images"]
    T --> P["pipeline.py · Config and Pipeline"]
    P --> D["Raw pixels"]
    P --> PCA["Training mean and PCA basis"]
    P --> AE["Shallow, deep or denoising encoder"]
    D --> M["Dense classifier"]
    PCA --> M
    AE --> M
    P --> C["Two-stage CNN"]
    C --> O["training.py and optimizers.py"]
    M --> O
    V -.->|Reconstruction loss selects encoder epoch| AE
    O --> F["NPZ checkpoint"]
    F --> E["Reload and evaluate"]
    V --> E
    E --> R["Accuracy, log loss, MSE and confusion"]
    E --> B["CPU timing and PyTorch parity"]
```

The loader maps digit labels 1, 3, 4, 8 and 9 to indices 0 through 4. The reference input has shape N × 784 and values in [0, 1]. The CNN reshapes the same array to NHWC. All classifiers see the same seeded ordering. Autoencoders train with Adam before their dense heads are fitted. The saved representation includes the decoder for inspection. Classifiers consume codes directly.

## CNN and gradient paths

```mermaid
flowchart LR
    A["28×28×1"] --> B["Conv + ReLU<br/>24×24×6"]
    B --> C["Max pool<br/>12×12×6"]
    C --> D["Conv + ReLU<br/>8×8×16"]
    D --> E["Max pool<br/>4×4×16"]
    E --> F["Flatten 256<br/>Dense 64 + ReLU"]
    F --> G["5 logits"]
    G --> H["Softmax"]
    G -.->|Target gradient| I["Grad-CAM"]
    D -.->|Activations| I
    D -.->|Selected neuron| J["Guided backpropagation"]
    J -.-> K["Input gradient"]
```

Both convolutions use valid 5×5 filters. The two 2×2 pools have stride two. The [baseline](../latentlens/cnn.py) preserves the original convolution and pooling operations. The [optimized path](../latentlens/fast.py) packs windows into matrices, retains pooling winners during training and omits the unused first-layer input derivative. The [browser gradient code](../latentlens/web/gradients.js) computes that input derivative when a user inspects a neuron.

## Static dashboard

```mermaid
flowchart LR
    A["Reference checkpoints"] --> E["Python exporter"]
    B["Validation examples"] --> P["PCA and optional t-SNE"]
    P --> E
    C["Recorded reports"] --> E
    D["HTML, CSS and JavaScript"] --> E
    E --> F["Single index.html"]
    F --> G["Browser"]
    H["Drawing, sample or upload"] --> G
    G --> I["Seeded corruption and inference"]
    I --> J["Reconstruction and class scores"]
    I --> K["Interactive gradients and feature maps"]
    G --> L["Recorded benchmarks and projection explorer"]
```

The page embeds float32 arrays in base64. The JavaScript engine accumulates values using browser numbers. Numerical tests compare the two runtimes on identical pixel arrays. The browser and Python use distinct random generators. Replaying a numeric seed across the two does not guarantee identical noise. Exported JSON contains the actual pixels.

The validation projection uses a balanced 500-image subset. Fit a PCA plane per model for live projections. t-SNE positions come from the fixed subset at export time. Visual projections never feed predictions.
