"""Render real example feature-map textures for the editable TikZ architecture."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from PIL import Image
import torch
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from nutrition5k.dataset import make_transform


def main():
    source = ROOT / "docs/paper/figures/data_eggs.png"
    checkpoint = ROOT / ".local/torch/hub/checkpoints/resnet18-f37072fd.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError("Run feature extraction first; this script never downloads weights.")
    out = ROOT / "docs/paper/figures/resnet_maps"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    network = resnet18(weights=None)
    network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    network.fc = torch.nn.Identity()
    network.requires_grad_(False)
    network.eval()
    activations = {}
    for name in ("maxpool", "layer1", "layer2", "layer3", "layer4"):
        def record(module, inputs, output, name=name):
            activations[name] = output[0].detach().cpu().numpy().copy()
        getattr(network, name).register_forward_hook(record)
    with Image.open(source) as image:
        if image.size != (224, 224):
            raise ValueError("Use the existing 224 x 224 paper image.")
        tensor = make_transform()(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        features = network(tensor)
    assert tuple(features.shape) == (1, 512)
    rows = []
    for name, values in activations.items():
        channel = int(values.var(axis=(1, 2)).argmax())
        plane = values[channel]
        lo, hi = np.percentile(plane, [1, 99])
        scaled = np.clip((plane - lo) / max(float(hi - lo), 1e-12), 0, 1)
        Image.fromarray(np.rint(255 * scaled).astype(np.uint8)).save(out / f"{name}.png")
        rows.append({"stage": name, "shape_chw": list(values.shape),
                     "channel_zero_based": channel, "display_percentiles": [float(lo), float(hi)]})
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    report = {"purpose": "Illustration only; no training, tuning, test evaluation or cached-feature replacement.",
              "input_image": source.relative_to(ROOT).as_posix(), "input_sha256": sha(source),
              "checkpoint": checkpoint.relative_to(ROOT).as_posix(), "checkpoint_sha256": sha(checkpoint),
              "frozen_eval_mode": True, "feature_shape": list(features.shape),
              "normalization": "Existing make_transform: RGB / 255 then ImageNet mean/std.",
              "channel_selection": "Largest spatial variance at each stage, solely for display.",
              "display": "One real channel per front plane; 1st/99th percentile contrast. Stack depth schematic.",
              "stages": rows,
              "texture_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(out.glob("*.png"))}}
    report_path = ROOT / "result/architecture_figure/activation_provenance.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Rendered five real feature-map textures; all ResNet parameters remained frozen.")


if __name__ == "__main__":
    main()
