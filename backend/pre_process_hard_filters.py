from get_filters_from_insights import (
    analyse_user_prompt_insights,
    analyse_user_purchase_insights_simple,
    categorize_filters,
    unique_array_dict,
)
from prompt_insights import get_prompt
from PineconeLocal.utils.filters import build_hard_filters
from PineconeLocal.query_pinecone import run_pinecone_query
from utils.data_loader import get_product_dataset

# Synonyms that should always map to the 'ethnic' occasion in Pinecone
ETHNIC_KEYWORDS = [
    "traditional",
    "ethnic",
    "ethnic wear",
    "indian wear",
    "desi",
    "traditional indian",
    "festive",
    "pooja",
    "puja",
    "indian outfit",
    "wedding",
    "marriage",
    "karwa chauth",
    "diwali",
    "rakhi",
    "navratri",
    "eid",
    "durga puja",
    "holi",
    "pongal",
    "onam",
]

ETHNIC_DEFAULTS_BY_GENDER = {
    "men": {
        "topwear": "kurtas",
        "bottomwear": "pyjamas",
        "footwear": "sandals",
        "accessories": "stoles",
    },
    "women": {
        "topwear": "kurtas",
        "bottomwear": "leggings",
        "footwear": "sandals",
        "accessories": "jewellery",
    },
    "default": {
        "topwear": "kurtas",
        "bottomwear": "pyjamas",
        "footwear": "sandals",
        "accessories": "accessories",
    },
}

WESTERN_ARTICLE_TYPES = {
    "shirts",
    "shirt",
    "trousers",
    "jeans",
    "shorts",
    "tshirts",
    "tshirt",
    "casual_shoes",
    "casual shoes",
    "sports_shoes",
    "sports shoes",
}

ETHNIC_QUERY_HINTS = {
    "topwear": "ethnic traditional kurta kurta men",
    "bottomwear": "ethnic traditional pyjama churidar dhoti salwar",
    "footwear": "ethnic traditional sandals mojari jutti kolhapuri",
    "accessories": "ethnic traditional stole safa dupatta jewellery",
}


def _normalize_gender_from_filters(hard_filters_prompt, soft_filters_prompt):
    for container in (hard_filters_prompt, soft_filters_prompt):
        for category_data in container.values():
            raw_gender = str(category_data.get("gender", "none")).lower()
            if raw_gender in {"men", "male", "m", "boy"}:
                return "men"
            if raw_gender in {"women", "female", "f", "girl"}:
                return "women"
    return "default"


def _force_ethnic_occasion_if_needed(user_prompt, hard_filters_prompt, soft_filters_prompt):
    """If the prompt is ethnic/traditional, force ethnic occasion and category defaults."""
    prompt_lower = user_prompt.lower()
    is_ethnic = any(kw in prompt_lower for kw in ETHNIC_KEYWORDS)
    if not is_ethnic:
        return hard_filters_prompt, soft_filters_prompt

    print("DEBUG: Ethnic/traditional keyword detected - forcing ethnic defaults.")
    categories = ["topwear", "bottomwear", "footwear", "accessories"]
    gender_key = _normalize_gender_from_filters(hard_filters_prompt, soft_filters_prompt)
    defaults = ETHNIC_DEFAULTS_BY_GENDER.get(
        gender_key, ETHNIC_DEFAULTS_BY_GENDER["default"]
    )

    for cat in categories:
        hard_filters_prompt.setdefault(cat, {})["occasion"] = "ethnic"
        if cat in soft_filters_prompt and "occasion" in soft_filters_prompt[cat]:
            soft_filters_prompt[cat]["occasion"] = "none"

        current_hard_article_type = str(
            hard_filters_prompt.get(cat, {}).get("article_type", "none")
        ).lower()
        current_soft_article_type = str(
            soft_filters_prompt.get(cat, {}).get("article_type", "none")
        ).lower()
        desired_article_type = defaults.get(cat, "none")

        should_override_hard = (
            current_hard_article_type in {"none", ""}
            or current_hard_article_type in WESTERN_ARTICLE_TYPES
        )
        should_override_soft = (
            current_soft_article_type in {"none", ""}
            or current_soft_article_type in WESTERN_ARTICLE_TYPES
        )

        if should_override_hard:
            hard_filters_prompt.setdefault(cat, {})["article_type"] = desired_article_type
        if should_override_soft:
            soft_filters_prompt.setdefault(cat, {})["article_type"] = desired_article_type

    return hard_filters_prompt, soft_filters_prompt


def pre_process_filters(
    user_prompt, user_purchase_csv, change_prompt_insights=None, change_prompt=False
):
    if change_prompt:
        hard_filters_prompt, soft_filters_prompt = categorize_filters(
            change_prompt_insights, unique_array_dict
        )
    else:
        hard_filters_prompt, soft_filters_prompt = analyse_user_prompt_insights(
            user_prompt
        )

    # Safety net: guaranteed ethnic occasion mapping regardless of LLM output
    if not change_prompt:
        hard_filters_prompt, soft_filters_prompt = _force_ethnic_occasion_if_needed(
            user_prompt, hard_filters_prompt, soft_filters_prompt
        )

    pinecone_queries_purchase = analyse_user_purchase_insights_simple(
        user_purchase_csv
    )
    hard_filters_to_be_used = process_hard_filters(hard_filters_prompt)
    pinecone_filters = generate_pinecone_metadata_filters(hard_filters_to_be_used)
    pinecone_queries = process_soft_filters(soft_filters_prompt)
    return pinecone_filters, pinecone_queries, pinecone_queries_purchase


def process_soft_filters(soft_filters):
    categories = ["topwear", "bottomwear", "footwear", "accessories"]
    pinecone_queries = []

    for category in categories:
        category_data = soft_filters.get(category, {})
        pinecone_query = ""

        for key, value in category_data.items():
            if key != "category" and value != "none":
                if pinecone_query:
                    pinecone_query += " "
                pinecone_query += value

        if category_data.get("occasion") == "ethnic":
            ethnic_hint = ETHNIC_QUERY_HINTS.get(category, "")
            if ethnic_hint:
                pinecone_query = f"{pinecone_query} {ethnic_hint}".strip()

        pinecone_queries.append(pinecone_query)

    return pinecone_queries


def process_soft_filters_trends(soft_filters, trends_filters):
    categories = ["topwear", "bottomwear", "footwear", "accessories"]
    pinecone_queries = []

    for category in categories:
        category_data_soft_filters = soft_filters.get(category, {})
        category_data_trends_filters = trends_filters(category, {})
        pinecone_query = ""

        for key, value in category_data_soft_filters.items():
            if key in ["color", "occasion", "brand_name", "other_info"] and value != "none":
                if pinecone_query:
                    pinecone_query += " "
                pinecone_query += value

        for key, value in category_data_trends_filters.items():
            if key in ["article_type"] and value != "none":
                if pinecone_query:
                    pinecone_query += " "
                pinecone_query += value

        pinecone_queries.append(pinecone_query)

    return pinecone_queries


def process_hard_filters(hard_filters_prompt):
    categories = ["topwear", "bottomwear", "footwear", "accessories"]
    hard_filters_to_be_used = {}

    for category in categories:
        prompt_category_filters = hard_filters_prompt.get(category, {})
        if any(
            value != "none" and key != "category"
            for key, value in prompt_category_filters.items()
        ):
            hard_filters_to_be_used[category] = prompt_category_filters

    return hard_filters_to_be_used


def generate_pinecone_metadata_filters(hard_filters_to_be_used):
    categories = ["topwear", "bottomwear", "footwear", "accessories"]
    filters = {}

    for category in categories:
        if category in hard_filters_to_be_used:
            filter_data = hard_filters_to_be_used[category]
            raw_gender = str(filter_data.get("gender", "none")).lower()
            mapped_gender = None
            if raw_gender not in ["none", "null", ""]:
                if raw_gender in ["male", "m", "boy"]:
                    mapped_gender = "men"
                elif raw_gender in ["female", "f", "girl"]:
                    mapped_gender = "women"
                else:
                    mapped_gender = raw_gender

            filters[category] = build_hard_filters(
                occasion=None
                if filter_data.get("occasion") == "none"
                else filter_data.get("occasion"),
                article_type=None
                if filter_data.get("article_type") == "none"
                else filter_data.get("article_type"),
                color=None
                if filter_data.get("color") == "none"
                else filter_data.get("color"),
                brand_name=None
                if filter_data.get("brand_name") == "none"
                else filter_data.get("brand_name"),
                gender=mapped_gender,
                is_jewellery=None,
                master_category=None,
                product_display_name=None,
                season=None,
                style_image=None,
                sub_category=None,
            )

    return filters


def process_category(
    category,
    index,
    filters,
    queries,
    queries_purchase,
    dataset_lookups=None,
    user_prompt="",
    excluded_ids=None,
):
    print("\nProcessing category:", category)
    category_filters = dict(filters.get(category, {}))
    category_query = queries[index]
    purchase_query = queries_purchase[index] if index < len(queries_purchase) else ""

    if not category_filters and not category_query:
        category_query = purchase_query

    if not category_query:
        category_query = category

    if category == "topwear":
        category_filters["sub_category"] = {"$eq": category}
    if category == "bottomwear":
        category_filters["sub_category"] = {"$eq": category}
    if category == "footwear":
        category_filters["master_category"] = {"$eq": category}
    if category == "accessories":
        category_filters["master_category"] = {"$eq": category}

    print("Category Filters:")
    print(category_filters)
    print("Category Query:")
    print(category_query)

    category_outfit = run_pinecone_query(
        category_query,
        category_filters,
        dataset_lookups=dataset_lookups,
        category=category,
        user_prompt=user_prompt,
        purchase_query=purchase_query,
        debug=True,
        excluded_ids=excluded_ids,
    )
    print("\nGenerated Outfit for", category, "is:", category_outfit)
    print("\n--------------------------\n")
    return category_outfit


def get_outfit_from_prompt(user_prompt, user_purchase_csv, excluded_ids_by_category=None):
    pinecone_filters, pinecone_queries, pinecone_queries_purchase = pre_process_filters(
        user_prompt, user_purchase_csv
    )
    print("pinecone_filters:", pinecone_filters)
    print("pinecone_queries", pinecone_queries)
    print("pinecone_queries_purchase", pinecone_queries_purchase)

    outfit = []
    categories = ["topwear", "bottomwear", "footwear", "accessories"]
    dataset_lookups = get_product_dataset()
    for index, category in enumerate(categories):
        category_outfit = process_category(
            category,
            index,
            pinecone_filters,
            pinecone_queries,
            pinecone_queries_purchase,
            dataset_lookups=dataset_lookups,
            user_prompt=user_prompt,
            excluded_ids=(excluded_ids_by_category or {}).get(category, []),
        )
        outfit.append(category_outfit)

    print("\n\n **************\n\n")
    print("\n Generated Outfit is: ")
    print("\n -------------------------")
    print("\noutfit:\n", outfit)
    print("\n -------------------------")
    return outfit


def get_outfit_selected(user_prompt, user_purchase_csv, curr_categories, category_dict_array):
    pinecone_filters, pinecone_queries, pinecone_queries_purchase = pre_process_filters(
        user_prompt, user_purchase_csv, category_dict_array, change_prompt=True
    )
    outfit = []
    dataset_lookups = get_product_dataset()
    for index, category in enumerate(curr_categories):
        if category == "none":
            outfit.append(None)
            continue

        category_outfit = process_category(
            category,
            index,
            pinecone_filters,
            pinecone_queries,
            pinecone_queries_purchase,
            dataset_lookups=dataset_lookups,
            user_prompt=user_prompt,
        )
        outfit.append(category_outfit)
    return outfit


if __name__ == "__main__":
    soft_filters = {
        "topwear": {
            "category": "topwear",
            "other_info": "none",
            "color": "red",
            "article_type": "pants",
            "brand_name": "none",
            "occasion": "none",
        },
        "bottomwear": {
            "category": "bottomwear",
            "other_info": "none",
            "color": "none",
            "article_type": "none",
            "brand_name": "none",
            "occasion": "none",
        },
        "footwear": {
            "category": "footwear",
            "other_info": "none",
            "color": "none",
            "article_type": "none",
            "brand_name": "none",
            "occasion": "none",
        },
        "accessories": {
            "category": "accessories",
            "other_info": "none",
            "color": "none",
            "article_type": "none",
            "brand_name": "none",
            "occasion": "none",
        },
    }

    trends_filters = {
        "topwear": {
            "category": "topwear",
            "other_info": "none",
            "color": "blue",
            "article_type": "tshirts",
            "brand_name": "none",
            "occasion": "none",
        },
        "bottomwear": {
            "category": "bottomwear",
            "other_info": "none",
            "color": "none",
            "article_type": "none",
            "brand_name": "none",
            "occasion": "none",
        },
        "footwear": {
            "category": "footwear",
            "other_info": "none",
            "color": "none",
            "article_type": "none",
            "brand_name": "none",
            "occasion": "none",
        },
        "accessories": {
            "category": "accessories",
            "other_info": "none",
            "color": "none",
            "article_type": "none",
            "brand_name": "none",
            "occasion": "none",
        },
    }

    process_soft_filters_trends(soft_filters, trends_filters)
