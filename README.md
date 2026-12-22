# GAN Image Generation Experiments

This project trains two generative adversarial networks (GANs) on CIFAR-10.
It compares generated images and training losses for two latent-space dimensions.

## Setup

Install a Python version compatible with TensorFlow and the TensorFlow, Keras,
NumPy, and Matplotlib packages. The repository does not pin dependency versions
or specify a supported Python version. For example, on Windows using PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install tensorflow keras numpy matplotlib
.\.venv\Scripts\python.exe main.py
```

Keras downloads CIFAR-10 if it is not already cached. Training both models
may take a significant amount of time.

## Experiment

The configurations are defined in `main.py`:

| Model | Latent dimension | Epochs | Batch size | Training images | Seed |
|---|---:|---:|---:|---:|---:|
| GAN_01 | 32 | 100 | 64 | 6,000 | 42 |
| GAN_02 | 64 | 100 | 64 | 6,000 | 42 |

Both use Adam with a learning rate of `0.0002` and `beta_1=0.5`. For each
batch, the discriminator is updated first, followed by the generator.
`load_cifar10()` divides pixel values by 255; `train_model()` then applies
`2 * x - 1` to the selected training images. The generator's final layer uses
`tanh`. This aligns the value ranges, not the image distributions.

The seed controls the selection and shuffling of training images and the
latent vectors used during training. It is set after model creation, so it
does not make the initial weights reproducible.

## Results

Each completed model is saved under a separate
`results\<model_name>\run_<id>\` directory:

- `generator.weights.h5` and `discriminator.weights.h5`: model weights.
- `results.json`: configuration, optimizer settings, and per-epoch losses.

The `results` directory is ignored by Git. The weights alone do not include
the optimizer state needed to resume training exactly.

After both runs, the program prints a table of configurations and final
losses, and displays generated samples and loss curves side by side. For the
configured 100-epoch runs, it collects eight generated images before training
and after epochs 5, 10, 25, 50, and 100. The same latent vectors are reused
across snapshots within each run. Plots and samples are not saved automatically.

Compare samples across epochs and models to assess image diversity and
possible mode collapse. This assessment is visual; the code does not calculate
a diversity metric or FID. Loss curves can help examine training behavior, but
losses alone do not establish image quality or training stability.
