import numpy as np
import pandas as pd
from PIL import Image
import torch

from nutrition5k.dataset import NutritionImageDataset, make_transform
from nutrition5k.metadata import TARGET_NAMES


CONFIG = {
    "image_size": [224, 224],
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}


def test_channel_order_scale_and_normalization():
    image = Image.new("RGB", (224, 224), (0, 128, 255))
    result = make_transform(CONFIG)(image)
    expected = torch.tensor([
        (0 / 255 - .485) / .229,
        (128 / 255 - .456) / .224,
        (255 / 255 - .406) / .225,
    ])
    assert result.shape == (3, 224, 224)
    assert result.dtype == torch.float32
    torch.testing.assert_close(result[:, 100, 100], expected)


def test_dataset_selects_split_and_preserves_target_order(tmp_path):
    Image.new("RGB", (224, 224), "red").save(tmp_path / "one.png")
    rows = []
    for split, identifier in (("train", "dish_1"), ("test", "dish_2")):
        rows.append({
            "dish_id": identifier, "split": split, "image_path": "one.png",
            **dict(zip(TARGET_NAMES, [100, 200, 3, 4, 5], strict=True)),
        })
    path = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    dataset = NutritionImageDataset(path, "test", tmp_path, CONFIG)
    assert len(dataset) == 1
    assert dataset[0]["dish_id"] == "dish_2"
    np.testing.assert_array_equal(dataset[0]["targets"], [100, 200, 3, 4, 5])
