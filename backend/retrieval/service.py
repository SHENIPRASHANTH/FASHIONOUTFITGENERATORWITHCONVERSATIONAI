import os
import pickle
import re
from copy import deepcopy
from difflib import SequenceMatcher

from PineconeLocal.utils.pinecone_utils import setup_pinecone
from PineconeLocal.utils.user_bio_data.userBio import current_user_bio_data
from utils.data_loader import get_product_search_index, normalize_text, tokenize_text

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES_DIR = os.path.join(BACKEND_DIR, "downloaded_images2")
BM25_PATH = os.path.join(BACKEND_DIR, "PineconeLocal", "bm25.pkl")

SYNONYM_MAP = {
    "sneaker": "sneakers",
    "trainer": "sneakers",
    "trainers": "sneakers",
    "tee": "tshirts",
    "tshirt": "tshirts",
    "t shirt": "tshirts",
    "kurti": "kurtas",
    "heels": "heel",
}

ETHNIC_OCCASIONS = {"ethnic", "festive", "traditional"}
CASUAL_ARTICLE_TYPES = {
    "shorts",
    "casual_shoes",
    "casual shoes",
    "tshirts",
    "track_pants",
    "jeans",
}
ETHNIC_BOTTOMWEAR_TYPES = {
    "kurtas",
    "kurta",
    "pyjamas",
    "pyjama",
    "churidar",
    "dhoti",
    "salwar",
    "sherwani",
}
ETHNIC_FOOTWEAR_TYPES = {
    "sandals",
    "kolhapuris",
    "jutis",
    "juttis",
    "mojaris",
    "mojaris",
}

NEGATIVE_PATTERNS = [
    r"\bnot\s+([a-z0-9_]+)",
    r"\bno\s+([a-z0-9_]+)",
    r"\bwithout\s+([a-z0-9_]+)",
]

_RETRIEVAL_RUNTIME = None


def hybrid_scale(dense, sparse, alpha):
    if alpha < 0 or alpha > 1:
        raise ValueError("Alpha must be between 0 and 1")
    hsparse = {
        "indices": sparse["indices"],
        "values": [value * (1 - alpha) for value in sparse["values"]],
    }
    hdense = [value * alpha for value in dense]
    return hdense, hsparse


def get_retrieval_runtime():
    global _RETRIEVAL_RUNTIME
    if _RETRIEVAL_RUNTIME is not None:
        return _RETRIEVAL_RUNTIME

    pinecone_index, model, bm25 = setup_pinecone()
    if os.path.exists(BM25_PATH):
        with open(BM25_PATH, "rb") as file_handle:
            bm25 = pickle.load(file_handle)

    _RETRIEVAL_RUNTIME = {
        "pinecone_index": pinecone_index,
        "model": model,
        "bm25": bm25,
    }
    return _RETRIEVAL_RUNTIME


def get_bio_data(hard_filters):
    filters = deepcopy(hard_filters or {})
    if "gender" not in filters:
        filters["gender"] = {"$in": ["unisex", current_user_bio_data.gender]}
    return filters


def _extract_filter_value(filter_value):
    if isinstance(filter_value, dict):
        if "$eq" in filter_value:
            return filter_value["$eq"]
        if "$in" in filter_value and filter_value["$in"]:
            return filter_value["$in"][0]
    return filter_value


def _normalize_synonym(value):
    normalized = normalize_text(value)
    return SYNONYM_MAP.get(normalized, normalized)


def _has_local_image(item_id):
    if not item_id:
        return False
    return os.path.exists(os.path.join(IMAGES_DIR, f"{item_id}.jpg"))


def _parse_negative_tokens(user_prompt):
    lowered = str(user_prompt or "").lower()
    negatives = set()
    for pattern in NEGATIVE_PATTERNS:
        for match in re.findall(pattern, lowered):
            normalized = _normalize_synonym(match)
            if normalized:
                negatives.add(normalized)
    return negatives


def _token_overlap(query_tokens, candidate_tokens):
    if not query_tokens or not candidate_tokens:
        return 0.0
    overlap = len(set(query_tokens) & set(candidate_tokens))
    return overlap / max(len(set(query_tokens)), 1)


def _safe_similarity(left, right):
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right).ratio()


def _resolve_candidate_category(candidate):
    sub_category = normalize_text(candidate.get("sub_category"))
    master_category = normalize_text(candidate.get("master_category"))
    resolved_category = normalize_text(candidate.get("resolved_category"))
    if resolved_category:
        return resolved_category
    if sub_category in {"topwear", "bottomwear"}:
        return sub_category
    if master_category in {"footwear", "accessories"}:
        return master_category
    if sub_category in {"footwear", "accessories"}:
        return sub_category
    return master_category or sub_category or "unknown"


def _candidate_identity(candidate):
    item_id = str(candidate.get("id", "")).strip()
    if item_id:
        return item_id
    return normalize_text(candidate.get("product_display_name"))


def _build_prompt_intent(query, hard_filters, category, user_prompt, purchase_query):
    query = str(query or "").strip()
    purchase_query = str(purchase_query or "").strip()
    hard_filters = deepcopy(hard_filters or {})

    preferred = {
        "brand_name": _normalize_synonym(_extract_filter_value(hard_filters.get("brand_name"))),
        "color": _normalize_synonym(_extract_filter_value(hard_filters.get("color"))),
        "occasion": _normalize_synonym(_extract_filter_value(hard_filters.get("occasion"))),
        "article_type": _normalize_synonym(_extract_filter_value(hard_filters.get("article_type"))),
        "gender": _normalize_synonym(_extract_filter_value(hard_filters.get("gender"))),
    }
    category_hint = normalize_text(category)
    user_prompt_norm = normalize_text(user_prompt)
    negative_tokens = _parse_negative_tokens(user_prompt)

    exact_parts = [query]
    semantic_parts = [query, purchase_query, preferred["occasion"], preferred["article_type"], category_hint, user_prompt_norm]
    backup_parts = [purchase_query, preferred["article_type"], preferred["occasion"], category_hint]
    category_parts = [category_hint, preferred["occasion"], preferred["gender"]]

    query_variants = []
    for stage_name, parts in [
        ("exact", exact_parts),
        ("semantic", semantic_parts),
        ("purchase", backup_parts),
        ("category", category_parts),
    ]:
        value = " ".join(part for part in parts if part).strip()
        if value:
            query_variants.append((stage_name, value))

    seen = set()
    deduped_variants = []
    for stage_name, value in query_variants:
        if value not in seen:
            deduped_variants.append((stage_name, value))
            seen.add(value)

    return {
        "category": category_hint,
        "query": query or purchase_query or category_hint,
        "purchase_query": purchase_query,
        "user_prompt": user_prompt_norm,
        "preferred": preferred,
        "negative_tokens": negative_tokens,
        "query_variants": deduped_variants or [("category", category_hint or "fashion")],
        "query_tokens": tokenize_text(" ".join(value for _, value in deduped_variants)),
    }


def _build_relaxation_stages(hard_filters):
    strict_filters = deepcopy(hard_filters or {})
    stages = [("strict", strict_filters, [])]
    relaxed_filters = deepcopy(strict_filters)
    removed = []

    for key in ["brand_name", "color", "occasion", "article_type"]:
        if key in relaxed_filters:
            relaxed_filters.pop(key)
            removed = removed + [key]
            stages.append((f"relaxed_without_{key}", deepcopy(relaxed_filters), list(removed)))

    category_gender_filters = {
        key: deepcopy(value)
        for key, value in strict_filters.items()
        if key in {"master_category", "sub_category", "gender"}
    }
    stages.append(("category_gender_only", category_gender_filters, list(removed)))
    stages.append(("category_only", {key: deepcopy(value) for key, value in strict_filters.items() if key in {"master_category", "sub_category"}}, list(removed) + ["gender"]))
    return stages


def _perform_pinecone_query(query, hard_filters, top_k=20, alpha=0.2):
    runtime = get_retrieval_runtime()
    filters = get_bio_data(hard_filters)
    sparse = runtime["bm25"].encode_queries(query)
    dense = runtime["model"].encode(query).tolist()
    hdense, hsparse = hybrid_scale(dense, sparse, alpha)
    return runtime["pinecone_index"].query(
        top_k=top_k,
        vector=hdense,
        sparse_vector=hsparse,
        include_metadata=True,
        filter=filters,
    )


def _metadata_from_match(match):
    metadata = deepcopy(match.get("metadata", {}))
    if not metadata.get("id") and match.get("id"):
        metadata["id"] = match["id"]
    return metadata


def _score_candidate(candidate, intent, stage_index, rank_index=0):
    preferred = intent["preferred"]
    query_tokens = intent["query_tokens"]
    negative_tokens = intent["negative_tokens"]
    candidate_tokens = candidate.get("token_set") or set(tokenize_text(" ".join(str(candidate.get(key, "")) for key in [
        "product_display_name",
        "brand_name",
        "color",
        "article_type",
        "occasion",
        "usage",
        "product_description1",
    ])))

    category_score = 3.0 if _resolve_candidate_category(candidate) == intent["category"] else 0.0
    article_score = 1.6 if preferred["article_type"] and _normalize_synonym(candidate.get("article_type")) == preferred["article_type"] else 0.0
    gender_norm = _normalize_synonym(candidate.get("gender"))
    requested_gender = preferred["gender"]
    if requested_gender:
        if gender_norm == requested_gender:
            gender_score = 1.4
        elif gender_norm == "unisex":
            gender_score = 0.9
        else:
            gender_score = -1.2
    else:
        gender_score = 0.0

    occasion_score = 0.9 if preferred["occasion"] and _normalize_synonym(candidate.get("occasion")) == preferred["occasion"] else 0.0
    occasion_penalty = 0.0
    candidate_occasion = _normalize_synonym(candidate.get("occasion"))
    candidate_article_type = _normalize_synonym(candidate.get("article_type"))
    candidate_usage = _normalize_synonym(candidate.get("usage"))

    if preferred["occasion"]:
        if candidate_occasion and candidate_occasion != preferred["occasion"]:
            occasion_penalty += 1.35

        # Traditional/ethnic prompts should strongly reject casual items even
        # when retrieval falls back to relaxed stages.
        if preferred["occasion"] in ETHNIC_OCCASIONS:
            if candidate_occasion in {"casual", "western", "sports"}:
                occasion_penalty += 2.25
            if candidate_usage in {"casual", "sports"}:
                occasion_penalty += 1.25
            if candidate_article_type in CASUAL_ARTICLE_TYPES:
                occasion_penalty += 2.5

            resolved_category = _resolve_candidate_category(candidate)
            if resolved_category == "bottomwear":
                if candidate_article_type in {"shorts", "jeans", "track_pants"}:
                    occasion_penalty += 3.5
                elif candidate_article_type == "trousers":
                    occasion_penalty += 4.0
                elif candidate_article_type and candidate_article_type not in ETHNIC_BOTTOMWEAR_TYPES:
                    occasion_penalty += 2.0
            if resolved_category == "footwear":
                if candidate_article_type in {"casual_shoes", "casual shoes", "sports_shoes", "sneakers"}:
                    occasion_penalty += 2.0
                elif candidate_article_type and candidate_article_type not in ETHNIC_FOOTWEAR_TYPES:
                    occasion_penalty += 0.8

    color_score = 0.8 if preferred["color"] and _normalize_synonym(candidate.get("color")) == preferred["color"] else 0.0
    brand_score = 0.8 if preferred["brand_name"] and _normalize_synonym(candidate.get("brand_name")) == preferred["brand_name"] else 0.0
    lexical_score = 2.0 * _token_overlap(query_tokens, candidate_tokens)
    semantic_score = min(max(float(candidate.get("_pinecone_score", 0.0)), 0.0), 2.5)
    name_similarity = _safe_similarity(intent["query"], normalize_text(candidate.get("product_display_name")))
    image_bonus = 0.35 if candidate.get("_has_image") else 0.0

    completeness_fields = ["product_display_name", "brand_name", "article_type", "color", "landing_page_url", "style_image"]
    completeness_bonus = 0.1 * sum(1 for key in completeness_fields if candidate.get(key))
    rank_bonus = max(0.0, 0.75 - (0.05 * rank_index))
    stage_penalty = 0.35 * stage_index

    negative_penalty = 0.0
    for token in negative_tokens:
        if token and token in candidate_tokens:
            negative_penalty += 0.75

    score_breakdown = {
        "category_match": round(category_score, 4),
        "article_type_match": round(article_score, 4),
        "gender_compatibility": round(gender_score, 4),
        "occasion_match": round(occasion_score, 4),
        "occasion_penalty": round(occasion_penalty, 4),
        "color_match": round(color_score, 4),
        "brand_match": round(brand_score, 4),
        "dense_sparse_score": round(semantic_score, 4),
        "lexical_match": round(lexical_score, 4),
        "name_similarity": round(name_similarity, 4),
        "image_bonus": round(image_bonus, 4),
        "metadata_bonus": round(completeness_bonus, 4),
        "rank_bonus": round(rank_bonus, 4),
        "stage_penalty": round(stage_penalty, 4),
        "negative_penalty": round(negative_penalty, 4),
    }
    total_score = (
        category_score
        + article_score
        + gender_score
        + occasion_score
        + color_score
        + brand_score
        + semantic_score
        + lexical_score
        + name_similarity
        + image_bonus
        + completeness_bonus
        + rank_bonus
        - stage_penalty
        - occasion_penalty
        - negative_penalty
    )
    return round(total_score, 4), score_breakdown


def _build_local_candidate(row, stage_name):
    candidate = deepcopy(row)
    candidate["_source"] = "local_csv"
    candidate["_retrieval_stage"] = stage_name
    candidate["_pinecone_score"] = 0.0
    candidate["_has_image"] = _has_local_image(candidate.get("id"))
    return candidate


def _filter_local_rows(rows, filters):
    filtered_rows = []
    for row in rows:
        keep = True
        for key, filter_value in (filters or {}).items():
            desired = _normalize_synonym(_extract_filter_value(filter_value))
            if not desired:
                continue
            if key == "gender":
                row_gender = _normalize_synonym(row.get("gender"))
                if row_gender not in {desired, "unisex"}:
                    keep = False
                    break
            else:
                row_value = _normalize_synonym(row.get(key))
                if row_value != desired:
                    keep = False
                    break
        if keep:
            filtered_rows.append(row)
    return filtered_rows


def _retrieve_local_candidates(intent, stage_name, stage_filters, limit=40):
    search_index = get_product_search_index()
    category_rows = list(search_index["by_category"].get(intent["category"], []))
    if not category_rows:
        category_rows = list(search_index["items"])

    filtered_rows = _filter_local_rows(category_rows, stage_filters)
    if not filtered_rows and category_rows is not search_index["items"]:
        filtered_rows = category_rows

    scored_rows = []
    for row in filtered_rows:
        candidate = _build_local_candidate(row, stage_name)
        score, breakdown = _score_candidate(candidate, intent, stage_index=0, rank_index=0)
        candidate["_composite_score"] = score
        candidate["_score_breakdown"] = breakdown
        scored_rows.append(candidate)

    scored_rows.sort(key=lambda item: item.get("_composite_score", 0.0), reverse=True)
    return scored_rows[:limit]


def _enrich_with_local_dataset(candidate):
    if not candidate:
        return candidate

    search_index = get_product_search_index()
    product_id = str(candidate.get("id", "")).strip()
    item_name = normalize_text(candidate.get("product_display_name"))
    enrichment = None

    for row in search_index["items"]:
        if product_id and str(row.get("id")) == product_id:
            enrichment = row
            break
        if item_name and row.get("name_key") == item_name:
            enrichment = row
            break

    if enrichment:
        for key, value in enrichment.items():
            if key.startswith("_") or key in {"token_set", "resolved_category", "name_key", "brand_name_norm", "color_norm", "article_type_norm", "occasion_norm", "gender_norm"}:
                continue
            if not candidate.get(key) or str(candidate.get(key)).lower() == "none":
                candidate[key] = value

    candidate["_has_image"] = _has_local_image(candidate.get("id"))
    return candidate


def _public_candidate(candidate):
    if not candidate:
        return candidate
    hidden_keys = {
        "token_set",
        "resolved_category",
        "name_key",
        "brand_name_norm",
        "color_norm",
        "article_type_norm",
        "occasion_norm",
        "gender_norm",
    }
    return {
        key: value
        for key, value in candidate.items()
        if not str(key).startswith("_") and key not in hidden_keys
    }


def _collect_candidates(intent, hard_filters):
    candidate_map = {}
    stages = _build_relaxation_stages(hard_filters)

    for stage_index, (stage_name, stage_filters, relaxed_constraints) in enumerate(stages):
        for variant_name, variant_query in intent["query_variants"]:
            try:
                result = _perform_pinecone_query(variant_query, stage_filters, top_k=20 if stage_index == 0 else 35)
            except Exception as exc:
                print(f"Pinecone query failed for stage={stage_name}, variant={variant_name}: {exc}")
                result = {"matches": []}

            for rank_index, match in enumerate(result.get("matches", [])):
                metadata = _metadata_from_match(match)
                metadata["_source"] = "pinecone"
                metadata["_retrieval_stage"] = stage_name
                metadata["_query_variant"] = variant_name
                metadata["_relaxed_constraints"] = list(relaxed_constraints)
                metadata["_pinecone_score"] = float(match.get("score", 0.0))
                metadata["_has_image"] = _has_local_image(metadata.get("id"))
                metadata = _enrich_with_local_dataset(metadata)
                identity = _candidate_identity(metadata)
                score, breakdown = _score_candidate(metadata, intent, stage_index=stage_index, rank_index=rank_index)
                metadata["_composite_score"] = score
                metadata["_score_breakdown"] = breakdown

                previous = candidate_map.get(identity)
                if previous is None or score > previous.get("_composite_score", float("-inf")):
                    candidate_map[identity] = metadata

        local_stage_candidates = _retrieve_local_candidates(intent, stage_name, stage_filters, limit=15)
        for rank_index, candidate in enumerate(local_stage_candidates):
            identity = _candidate_identity(candidate)
            score, breakdown = _score_candidate(candidate, intent, stage_index=stage_index + 1, rank_index=rank_index)
            candidate["_composite_score"] = score
            candidate["_score_breakdown"] = breakdown
            candidate["_relaxed_constraints"] = list(relaxed_constraints)
            previous = candidate_map.get(identity)
            if previous is None or score > previous.get("_composite_score", float("-inf")):
                candidate_map[identity] = candidate

    candidates = sorted(candidate_map.values(), key=lambda item: item.get("_composite_score", 0.0), reverse=True)
    return candidates


def _should_prefer_image(top_candidate, next_candidate):
    if not top_candidate or not next_candidate:
        return False
    if top_candidate.get("_has_image"):
        return False
    if not next_candidate.get("_has_image"):
        return False
    score_gap = top_candidate.get("_composite_score", 0.0) - next_candidate.get("_composite_score", 0.0)
    return score_gap <= 0.45


def run_retrieval_pipeline(query, hard_filters, category=None, user_prompt="", purchase_query="", debug=False, excluded_ids=None):
    intent = _build_prompt_intent(
        query=query,
        hard_filters=hard_filters,
        category=category,
        user_prompt=user_prompt,
        purchase_query=purchase_query,
    )
    candidates = _collect_candidates(intent, hard_filters)
    excluded_ids = {str(item_id).strip() for item_id in (excluded_ids or []) if item_id}

    filtered_candidates = [
        candidate
        for candidate in candidates
        if (
            f"id:{str(candidate.get('id', '')).strip()}" not in excluded_ids
            and f"name:{normalize_text(candidate.get('product_display_name'))}" not in excluded_ids
        )
    ]

    selected_pool = filtered_candidates or candidates
    selected = selected_pool[0] if selected_pool else {}
    if len(selected_pool) > 1 and _should_prefer_image(selected, selected_pool[1]):
        selected = selected_pool[1]

    if selected:
        selected = deepcopy(selected)
        selected = _enrich_with_local_dataset(selected)

    result = {
        "selected_item": _public_candidate(selected),
        "candidate_items": selected_pool[:10],
        "retrieval_stage": selected.get("_retrieval_stage") if selected else "none",
        "relaxed_constraints": selected.get("_relaxed_constraints", []) if selected else [],
        "score_breakdown": selected.get("_score_breakdown", {}) if selected else {},
        "source": selected.get("_source") if selected else "none",
    }
    if debug:
        print("Retrieval debug:", result["retrieval_stage"], result["source"], result["relaxed_constraints"])
        if selected:
            print("Selected candidate:", selected.get("id"), selected.get("product_display_name"), result["score_breakdown"])
    return result
