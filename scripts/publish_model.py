"""Publish a trained checkpoint and its experiment metadata to Hugging Face Hub."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
import yaml
from huggingface_hub import HfApi


def build_model_card(repo_id: str, checkpoint: dict, history: list, config: dict) -> str:
    """Create a concise, reproducible model card for a project checkpoint."""
    best = max(history, key=lambda item: item.get("val_f1_fake", float("-inf")), default={})
    metrics = "\n".join(
        f"- **{key.replace('_', ' ')}:** {value}"
        for key, value in best.items()
        if key != "epoch"
    ) or "- Metrics were not available."
    classes = ", ".join(checkpoint.get("classes", [])) or "not recorded"
    model = config.get("model", {})
    return f"""---
library_name: pytorch
pipeline_tag: image-classification
tags:
- ai-generated-image-detection
- image-classification
---

# {repo_id}

Binary image classifier for distinguishing real images from AI-generated images.

## Model details

- **Architecture:** {checkpoint.get('architecture', model.get('architecture', 'not recorded'))}
- **Input size:** {checkpoint.get('image_size', config.get('data', {}).get('image_size', 'not recorded'))}
- **Classes:** {classes}
- **Dropout:** {checkpoint.get('dropout', model.get('dropout', 'not recorded'))}

## Validation results

{metrics}

## Usage

This is a custom PyTorch checkpoint. Clone the source project, create the model with
`ai_image_detector.model.create_model`, then load `best_model.pt` using PyTorch.
The exact training configuration is included as `training_config.yaml`.

## Limitations

This research model estimates whether an image resembles its training data. Its score
is not proof of image provenance and may not generalize to unseen generators.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True, help="Hugging Face repo, e.g. team/ai-image-detector-cifake")
    parser.add_argument("--model-dir", required=True, type=Path, help="Directory containing best_model.pt")
    parser.add_argument("--config", required=True, type=Path, help="Training YAML configuration")
    parser.add_argument("--private", action="store_true", help="Create the repository as private when needed")
    parser.add_argument("--commit-message", default="Publish trained model", help="Hub revision description")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root / "src"))

    checkpoint_path = args.model_dir / "best_model.pt"
    history_path = args.model_dir / "history.json"
    for path in (checkpoint_path, history_path, args.config):
        if not path.is_file():
            parser.error(f"Required file was not found: {path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    history = json.loads(history_path.read_text(encoding="utf-8"))
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp_dir:
        staging = Path(temp_dir)
        (staging / "README.md").write_text(build_model_card(args.repo_id, checkpoint, history, config), encoding="utf-8")
        (staging / "training_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        (staging / "metrics_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        (staging / "best_model.pt").write_bytes(checkpoint_path.read_bytes())
        api.upload_folder(
            repo_id=args.repo_id,
            repo_type="model",
            folder_path=staging,
            commit_message=args.commit_message,
        )
    print(f"Published https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
