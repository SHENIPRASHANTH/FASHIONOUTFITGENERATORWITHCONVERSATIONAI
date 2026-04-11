import os
import re

import pandas as pd

_PRODUCT_DATASET = None
_PRODUCT_NAME_LOOKUP = None
_PRODUCT_SEARCH_INDEX = None


def normalize_text(value):
    cleaned = re.sub(r"[^a-z0-9]+", " ", str(value or "").lower())
    return " ".join(cleaned.split())


def tokenize_text(value):
    return [token for token in normalize_text(value).split() if token]


def _resolve_row_category(row):
    sub_category = normalize_text(row.get("sub_category"))
    master_category = normalize_text(row.get("master_category"))

    if sub_category in {"topwear", "bottomwear"}:
        return sub_category
    if master_category in {"footwear", "accessories"}:
        return master_category
    if sub_category in {"footwear", "accessories"}:
        return sub_category
    return master_category or sub_category or "unknown"


def _build_search_index(product_dataset):
    items = []
    by_category = {"topwear": [], "bottomwear": [], "footwear": [], "accessories": [], "unknown": []}

    for product_id, row in product_dataset.items():
        category = _resolve_row_category(row)
        normalized_row = dict(row)
        normalized_row["id"] = str(normalized_row.get("id", product_id))
        normalized_row["resolved_category"] = category
        normalized_row["name_key"] = normalize_text(normalized_row.get("product_display_name"))
        normalized_row["brand_name_norm"] = normalize_text(normalized_row.get("brand_name"))
        normalized_row["color_norm"] = normalize_text(normalized_row.get("color"))
        normalized_row["article_type_norm"] = normalize_text(normalized_row.get("article_type"))
        normalized_row["occasion_norm"] = normalize_text(normalized_row.get("occasion"))
        normalized_row["gender_norm"] = normalize_text(normalized_row.get("gender"))
        normalized_row["token_set"] = set(
            tokenize_text(
                " ".join(
                    [
                        str(normalized_row.get("product_display_name", "")),
                        str(normalized_row.get("brand_name", "")),
                        str(normalized_row.get("color", "")),
                        str(normalized_row.get("article_type", "")),
                        str(normalized_row.get("occasion", "")),
                        str(normalized_row.get("usage", "")),
                        str(normalized_row.get("pattern", "")),
                        str(normalized_row.get("fabric", "")),
                        str(normalized_row.get("product_description1", "")),
                    ]
                )
            )
        )
        items.append(normalized_row)
        by_category.setdefault(category, []).append(normalized_row)

    return {"items": items, "by_category": by_category}


def get_product_dataset():
    global _PRODUCT_DATASET, _PRODUCT_NAME_LOOKUP, _PRODUCT_SEARCH_INDEX
    if _PRODUCT_DATASET is not None:
        return _PRODUCT_DATASET, _PRODUCT_NAME_LOOKUP

    dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset", "main_dataset.csv")
    if os.path.exists(dataset_path):
        print(f"Loading dataset from {dataset_path} for metadata enrichment...")
        df_full = pd.read_csv(dataset_path, low_memory=False)
        df_full["id"] = df_full["id"].astype(str)
        df_full["name_key"] = df_full["product_display_name"].astype(str).map(normalize_text)

        _PRODUCT_DATASET = df_full.set_index("id").to_dict(orient="index")
        _PRODUCT_NAME_LOOKUP = df_full.drop_duplicates("name_key").set_index("name_key").to_dict(orient="index")
        _PRODUCT_SEARCH_INDEX = _build_search_index(_PRODUCT_DATASET)

        print(f"Successfully loaded {len(_PRODUCT_DATASET)} products into memory.")
    else:
        print(f"Warning: Dataset not found at {dataset_path}.")
        _PRODUCT_DATASET = {}
        _PRODUCT_NAME_LOOKUP = {}
        _PRODUCT_SEARCH_INDEX = {"items": [], "by_category": {}}

    return _PRODUCT_DATASET, _PRODUCT_NAME_LOOKUP


def get_product_search_index():
    global _PRODUCT_SEARCH_INDEX
    if _PRODUCT_SEARCH_INDEX is None:
        get_product_dataset()
    return _PRODUCT_SEARCH_INDEX
