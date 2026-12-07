---
title: Real vs AI-Generated Face Detector
emoji: 🕵️
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.26.0
app_file: app.py
pinned: false
---

# Real vs. AI-Generated Face Detector

A ResNet-18 binary classifier that predicts whether a face image is **real** or
**AI-generated**, with a particular focus on *generalizing beyond the generator
family seen during training*.

Try it: upload a face image and get a real/fake prediction with confidence scores.

**Headline result:** the baseline reached 94% validation accuracy on StyleGAN faces, dropping to 69.6% on unseen Stable Diffusion faces, a 24-point generalization gap. Adding data augmentation (blur, color jitter, sharpness, random erasing) recovered accuracy to 79.5% on the same unseen diffusion test set, a ~10-point gain with no data leakage.

## Project story

Deepfake/AI-face detectors are notorious for overfitting to the specific generator
they were trained on. A model trained only on GAN-generated faces can look great
on paper and still fail badly on faces from a diffusion model it has never seen —
which is exactly the failure mode this project set out to measure and reduce.

### Setup

- **Training data:** [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces)
  — real faces paired with StyleGAN-generated fakes.
- **Out-of-distribution test set:** a held-out set of diffusion-generated faces
  (Stable Diffusion) from the [SFHQ Part 2](https://github.com/SelfishGene/SFHQ-dataset)
  dataset — a generator family the model never saw during training.
- **Architecture:** ResNet-18, ImageNet-pretrained, fine-tuned with a 2-class head
  (`nn.Linear(512, 2)`).
- **Input:** 224x224 RGB, normalized with standard ImageNet mean/std.
- **Classes:** `['fake_gan', 'real']` (index 0 = fake, index 1 = real).

### Results

| Model variant | Val acc (in-distribution, StyleGAN) | Test acc (out-of-distribution, diffusion/SFHQ) | Notes |
|---|---|---|---|
| Baseline (no augmentation) | 94% | 69.6% | 24-point generalization gap to an unseen generator family |
| **+ Data augmentation** (blur, color jitter, sharpness, random erasing) | — | **79.5%** | **~10-point improvement over baseline, with no data leakage — this is the checkpoint shipped here** |
| + Small diffusion sample mixed into training | — | 96.3% | Flagged, not adopted: likely inflated. The mixed-in training sample and the test set were drawn from the same source dataset (SFHQ), so this number reflects distribution overlap rather than genuine generalization to unseen diffusion faces |

The augmented model (`resnet18_augmented_epoch5.pt`) is the model used in this app.
It's the result the project treats as defensible: it improves out-of-distribution
robustness through augmentation alone, not by peeking at the test distribution.

### Why the 96.3% run doesn't count

Mixing a handful of diffusion images into training and then testing on more images
from the *same source dataset* is a data leakage risk, not a fair generalization
test — the jump in score is consistent with the model partially memorizing
source-dataset artifacts rather than learning to detect diffusion-generated faces
in general. It's included in the table for transparency, but the augmentation-only
model is the one deployed and reported as the headline result.

## Project structure

```
.
├── app.py                          # Gradio app entry point
├── model.py                        # Model loading + inference logic
├── requirements.txt
├── render.yaml                     # Render deployment config
├── resnet18_augmented_epoch5.pt    # Fine-tuned ResNet-18 weights (state_dict)
└── README.md
```

## Running locally

```bash
pip install -r requirements.txt
python app.py
```

This starts a local Gradio server (default `http://127.0.0.1:7860`).

## Deploying to Render (free)

The checkpoint is ~43MB, under GitHub's 100MB per-file limit, so it's committed
directly — no Git LFS needed.

1. Push this repo to GitHub.
2. On [Render](https://render.com), click **New → Web Service**, connect the repo,
   and choose the **Free** compute plan. Render picks up `render.yaml` automatically
   (build command `pip install -r requirements.txt`, start command `python app.py`).
3. Render assigns a `PORT` env var at runtime; `app.py` already binds to it
   (`server_name="0.0.0.0", server_port=$PORT`), so no extra config is needed.

Free-tier notes: the service spins down after 15 minutes of no traffic and takes
about a minute to wake back up on the next visit; 750 free instance-hours/month
are included (plenty for a single always-idle-or-occasionally-used demo).

## Deploying to Hugging Face Spaces (requires a paid plan)

Hugging Face now requires a paid plan (e.g. PRO) to run Gradio Spaces with compute;
free Spaces are limited to static (no-backend) sites. If you have a paid plan:

1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space)
   with SDK = **Gradio**.
2. Clone it locally and copy in this project's files (`app.py`, `model.py`,
   `requirements.txt`, `README.md`, and the `.pt` checkpoint).
3. Push with git:

   ```bash
   git add app.py model.py requirements.txt README.md resnet18_augmented_epoch5.pt
   git commit -m "Add real vs AI-generated face detector"
   git push
   ```

4. The Space will build automatically from `requirements.txt` and launch `app.py`
   (per the `app_file` field in this README's frontmatter).

Alternatively, upload via the `huggingface_hub` Python API instead of raw git:

```python
from huggingface_hub import HfApi

HfApi().upload_folder(
    folder_path=".",
    repo_id="<your-username>/<space-name>",
    repo_type="space",
)
```

## Limitations

- Scope is photorealistic face photos only: real photos vs. GAN/diffusion-generated
  photos. Illustrations, paintings, and stylized digital art are out of distribution
  and give unreliable predictions (this isn't a defect so much as a reminder that the
  model was never shown non-photorealistic images during training).
- The classifier has no "not a face" class, so it can return a confident verdict on
  any input. Flat or blank images (near-zero pixel variation) are rejected before
  inference with an error message, but other non-face inputs (animals, landscapes,
  etc.) are still classified and the confidence should be ignored.
- Trained and evaluated on frontal, relatively high-quality face crops; performance
  on low-quality, occluded, or non-frontal faces is untested.
- Evaluated against StyleGAN and Stable Diffusion outputs only — accuracy on other
  generators (e.g. newer diffusion models, GAN variants, face-swap tools) is
  unknown and likely lower.
- This is a research/portfolio project, not a forensic or legal tool. Do not use
  it as the sole basis for high-stakes decisions about whether an image is real.
