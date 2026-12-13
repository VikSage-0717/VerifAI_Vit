# Commands

Run all commands from the project root.

```powershell
# Baseline experiment
python scripts/train.py --config configs/baseline.yaml

# Evaluate on the generator included during training
python scripts/evaluate.py --checkpoint models/baseline/best_model.pt --data-dir data/test_seen --output outputs/seen_metrics.json

# Evaluate on a generator never included during training
python scripts/evaluate.py --checkpoint models/baseline/best_model.pt --data-dir data/test_unseen/stylegan --output outputs/stylegan_metrics.json

# Generate a visual explanation for a prediction
python scripts/gradcam.py --checkpoint models/baseline/best_model.pt --image path/to/image.jpg --output outputs/gradcam_example.png
```

## B-Free-inspired GenImage experiment

This is a practical adaptation of B-Free's bias-reduction ideas, not a
reproduction of its self-conditioned Stable Diffusion 2.1 data-generation
process. Download one GenImage generator directory first; for the initial
experiment use `Stable Diffusion V1.4`.

```powershell
# Produce a new, compression-matched data set. This preserves native image
# dimensions while encoding both classes as JPEG quality 95.
python scripts/prepare_genimage.py `
  --source "data/raw/genimage/Stable Diffusion V1.4" `
  --output data/processed/genimage_sd14_matched `
  --limit-per-class 10000

# Start a conservative 504px DINOv2 ViT-Small run. Batch size 1, mixed
# precision, and eight accumulation steps are configured for a 6 GB RTX 4050.
python scripts/train.py --config configs/genimage_bfree_vit.yaml

# The official GenImage validation split was written to test_seen.
python scripts/evaluate.py `
  --checkpoint models/genimage_bfree_vit/best_model.pt `
  --data-dir data/processed/genimage_sd14_matched/test_seen `
  --output outputs/genimage_sd14_seen_metrics.json
```

`--limit-per-class 10000` samples 10,000 images from each label in each raw
source split. The training source is deterministically split 90/10 into train
and validation; the official GenImage `val` images become `test_seen`.

For an unseen-generator evaluation, do not mix its files into the SD v1.4
training output. Create a separate matching folder, then evaluate its
`test_seen` folder (which represents that generator's official validation
split):

```powershell
python scripts/prepare_genimage.py `
  --source "data/raw/genimage/Midjourney" `
  --output data/processed/genimage_midjourney_matched `
  --limit-per-class 10000

python scripts/evaluate.py `
  --checkpoint models/genimage_bfree_vit/best_model.pt `
  --data-dir data/processed/genimage_midjourney_matched/test_seen `
  --output outputs/genimage_midjourney_unseen_metrics.json
```

Repeat this separate preparation/evaluation flow for `GLIDE`, `BigGAN`, and
`ADM`. Folder spelling must match the downloaded GenImage generator directory.
The scripts never download GenImage automatically: if the expected `train/ai`,
`train/nature`, `val/ai`, or `val/nature` folders are absent, preparation stops
with a clear setup error.
