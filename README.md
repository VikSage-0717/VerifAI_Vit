# AI-Generated Image Detector

A lightweight deep-learning project for classifying images as real or AI-generated, evaluating cross-generator generalization, and explaining predictions with Grad-CAM.

## Project layout

```text
data/                 # Downloaded datasets (not committed)
models/               # Saved checkpoints (not committed)
outputs/              # Metrics, plots, and Grad-CAM images (not committed)
src/ai_image_detector/# Reusable training and inference code
scripts/              # Command-line entry points
app/                  # Streamlit web application
configs/              # Experiment configuration files
```

## Quick start

1. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Put data into the structure documented in `data/README.md`.

4. Train the baseline model:

   ```powershell
   python scripts/train.py --config configs/cifake_baseline.yaml
   ```

5. Evaluate a saved model:

   ```powershell
   python scripts/evaluate.py --checkpoint models/baseline/best_model.pt --data-dir data/test_seen
   ```

6. Launch the app:

   ```powershell
   streamlit run app/streamlit_app.py
   ```

## Research protocol

Train on real images plus fakes from one generator. Evaluate both on the same generator (`test_seen`) and on separate, never-seen generators (`test_unseen/<generator>`). Report the accuracy and F1-score drop between these settings.

This is a research prototype: a prediction score is evidence, not proof that an image is AI-generated.

## B-Free-inspired GenImage experiment

`configs/genimage_bfree_vit.yaml` implements a practical, explicitly
labelled adaptation of the B-Free paper: both GenImage labels are uniformly
JPEG-encoded before training, native resolution is preserved until a 504px crop,
and training uses DINOv2 ViT-Small with blur, JPEG, scaling, cutout, noise, and
colour-jitter augmentation. It is not a reproduction of B-Free because GenImage does not
provide the paper's semantically paired, self-conditioned Stable Diffusion
reconstructions. See `scripts/README.md` for setup and commands.

The existing `configs/cifake_baseline.yaml` MobileNetV3-Small experiment is
unchanged and remains the lightweight baseline.

## Team collaboration and model releases

Keep the source code in this repository and publish trained checkpoints to a shared Hugging Face **model** repository. This keeps datasets and large experiment outputs out of source control while giving every release a versioned model card, metrics, and download history.

1. Create a Hugging Face organization for the team, then create a private model repository such as `your-org/ai-image-detector-cifake`.
2. Invite teammates with the `write` role (or `contributor` if they should only change repositories they create). See the [Hugging Face organization access guide](https://huggingface.co/docs/hub/organizations-security).
3. Each contributor authenticates once on their own machine:

   ```powershell
   hf auth login
   ```

4. Publish a completed training run. The command uploads the checkpoint, history, training config, and a generated model card:

   ```powershell
   python scripts/publish_model.py --repo-id your-org/ai-image-detector-cifake --model-dir models/cifake_baseline --config configs/cifake_baseline.yaml --private
   ```

For day-to-day code changes, continue using GitHub pull requests. For model releases, use a descriptive commit message and tag the corresponding source commit (for example, `git tag model-v0.1.0`). Never commit datasets, access tokens, or local checkpoints to this source repository.

## Included dataset

The CIFAKE dataset is included locally at `data/raw/cifake/`, retaining its original `train/FAKE`, `train/REAL`, `test/FAKE`, and `test/REAL` structure. Use `configs/cifake_baseline.yaml` to train with it. CIFAKE is useful for establishing a working baseline, but it cannot evaluate cross-generator generalization by itself; add a generator-labelled dataset such as GenImage for that research question.
