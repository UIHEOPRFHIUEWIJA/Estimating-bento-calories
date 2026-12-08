import csv
import numpy as np
from PIL import Image
import pytest

from nutrition5k.prepare import prepare_data
from nutrition5k.project_paths import ProjectPaths


CONFIG = {"image_size": [224, 224]}


def miniature_project(tmp_path):
    paths = ProjectPaths(tmp_path)
    paths.metadata.mkdir(parents=True)
    paths.splits.mkdir(parents=True)
    paths.metadata.joinpath("ingredients_metadata.csv").write_text(
        "ingr,id,cal/g,fat(g),carb(g),protein(g)\n"
        "rice,1,2,0.1,0.2,0.3\n"
        "unused,2,1,0,0,0\n", encoding="utf-8",
    )
    with (paths.metadata / "dish_metadata_cafe1.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        for i in (1, 2):
            writer.writerow([
                f"dish_{i}", 20, 10, 1, 2, 3,
                "ingr_0000000001", "rice", 10, 20, 1, 2, 3,
            ])
    for i, split in enumerate(("train", "test"), 1):
        (paths.images / split).mkdir(parents=True)
        Image.new("RGB", (224, 224), (i * 50, 0, 0)).save(
            paths.images / split / f"dish_{i}.png"
        )
        (paths.splits / f"depth_{split}_ids.txt").write_text(
            f"dish_{i}\n", encoding="utf-8"
        )
    return paths


def test_supervision_alignment_density_and_absent_ingredient(tmp_path):
    paths = miniature_project(tmp_path)
    report = prepare_data(paths, CONFIG)
    data = np.load(paths.processed / "supervision.npz", allow_pickle=False)
    assert report["split_counts"] == {"train": 1, "test": 1}
    assert data["dish_ids"].tolist() == ["dish_1", "dish_2"]
    np.testing.assert_array_equal(data["ingredient_presence"], [[1, 0], [1, 0]])
    np.testing.assert_allclose(data["ingredient_mass_g"], [[10, 0], [10, 0]])
    np.testing.assert_allclose(data["nutrition_per_g"], [[2, .1, .2, .3]] * 2)
    assert report["full_decode_errors"] == 0


def test_identical_contents_across_splits_are_rejected(tmp_path):
    paths = miniature_project(tmp_path)
    source = paths.images / "train" / "dish_1.png"
    (paths.images / "test" / "dish_2.png").write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="Identical image contents"):
        prepare_data(paths, CONFIG)


def test_image_without_label_does_not_silently_disappear(tmp_path):
    paths = miniature_project(tmp_path)
    (paths.images / "train" / "dish_1.png").rename(
        paths.images / "train" / "dish_9.png"
    )
    (paths.splits / "depth_train_ids.txt").write_text("dish_9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="without cafe1 labels"):
        prepare_data(paths, CONFIG)


def test_declared_training_exclusion_updates_every_supervision_array(tmp_path):
    paths = miniature_project(tmp_path)
    with (paths.metadata / "dish_metadata_cafe1.csv").open(
        "a", newline="", encoding="utf-8"
    ) as stream:
        csv.writer(stream).writerow([
            "dish_3", 20, 10, 1, 2, 3,
            "ingr_0000000001", "rice", 10, 20, 1, 2, 3,
        ])
    Image.new("RGB", (224, 224), (150, 0, 0)).save(
        paths.images / "train" / "dish_3.png"
    )
    (paths.splits / "depth_train_ids.txt").write_text(
        "dish_1\ndish_3\n", encoding="utf-8"
    )
    config = {**CONFIG, "excluded_dishes": [{
        "dish_id": "dish_1", "split": "train", "reason": "Visual label review",
    }]}
    report = prepare_data(paths, config)
    data = np.load(paths.processed / "supervision.npz", allow_pickle=False)
    assert report["input_image_count"] == 3
    assert report["image_count"] == 2
    assert report["excluded_count"] == 1
    assert report["split_counts"] == {"train": 1, "test": 1}
    assert report["missing_from_official_depth_split"]["train"] == []
    assert data["dish_ids"].tolist() == ["dish_3", "dish_2"]
    assert data["targets"].shape == (2, 5)
    assert data["ingredient_mass_g"].shape == (2, 2)
    assert (paths.images / "train" / "dish_1.png").exists()


def test_test_set_cannot_be_silently_excluded(tmp_path):
    paths = miniature_project(tmp_path)
    config = {**CONFIG, "excluded_dishes": [{
        "dish_id": "dish_2", "split": "test", "reason": "Visual label review",
    }]}
    with pytest.raises(ValueError, match="training exclusions only"):
        prepare_data(paths, config)
