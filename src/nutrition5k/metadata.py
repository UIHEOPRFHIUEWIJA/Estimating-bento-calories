"""Read the released CSVs: six dish fields followed by seven per ingredient."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path

TARGET_NAMES = ("calories", "mass_g", "fat_g", "carb_g", "protein_g")
TARGET_UNITS = ("kcal", "g", "g", "g", "g")
NUTRIENT_INDICES = (0, 2, 3, 4)


def nonnegative_number(value: str, context: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"Nonfinite or negative value in {context}: {value}")
    return number


@dataclass(frozen=True)
class Ingredient:
    ingredient_id: str
    name: str
    grams: float
    nutrition: tuple[float, float, float, float]


@dataclass(frozen=True)
class Dish:
    dish_id: str
    targets: tuple[float, float, float, float, float]
    ingredients: tuple[Ingredient, ...]


def read_dish_metadata(path: Path) -> dict[str, Dish]:
    dishes: dict[str, Dish] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.reader(stream), 1):
            if not row:
                continue
            context = f"{path.name}, row {line}"
            if len(row) < 6 or (len(row) - 6) % 7:
                raise ValueError(f"{context}: expected 6 + 7*K columns, got {len(row)}")
            dish_id = row[0]
            if not dish_id.startswith("dish_") or dish_id in dishes:
                raise ValueError(f"{context}: invalid or duplicate dish ID {dish_id}")
            targets = tuple(nonnegative_number(v, context) for v in row[1:6])
            ingredients = []
            for offset in range(6, len(row), 7):
                block = row[offset:offset + 7]
                ingredients.append(Ingredient(
                    ingredient_id=block[0],
                    name=block[1],
                    grams=nonnegative_number(block[2], context),
                    nutrition=tuple(nonnegative_number(v, context) for v in block[3:7]),
                ))
            dishes[dish_id] = Dish(dish_id, targets, tuple(ingredients))
    return dishes


def read_ingredient_metadata(path: Path) -> list[dict]:
    ingredients = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        expected = {"ingr", "id", "cal/g", "fat(g)", "carb(g)", "protein(g)"}
        if not expected.issubset(reader.fieldnames or []):
            raise ValueError("Unexpected ingredients_metadata.csv header.")
        for row in reader:
            ingredient_id = f"ingr_{int(row['id']):010d}"
            density = [
                nonnegative_number(row[name], ingredient_id)
                for name in ("cal/g", "fat(g)", "carb(g)", "protein(g)")
            ]
            ingredients.append({
                "ingredient_id": ingredient_id,
                "name": row["ingr"],
                "nutrition_per_g": density,
            })
    ingredients.sort(key=lambda item: item["ingredient_id"])
    if len({item["ingredient_id"] for item in ingredients}) != len(ingredients):
        raise ValueError("Duplicate ingredient IDs in ingredient dictionary.")
    for index, item in enumerate(ingredients):
        item["index"] = index
    return ingredients
