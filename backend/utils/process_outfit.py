def extract_category_info(data):
    categories = {
        "topwear": {},
        "bottomwear": {},
        "footwear": {},
        "accessories": {}
    }
    categories_array = ["topwear", "bottomwear", "footwear", "accessories"]

    for i, item in enumerate(data["outfit"]):
        category = categories_array[i]  # Get category based on index
        # Skip empty items (e.g., when no match was found for a category)
        if not item or not isinstance(item, dict) or len(item) == 0:
            continue
        info = {
            "product_display_name": item.get("product_display_name", "none"),
            "brand_name": item.get("brand_name", "none"),
            "color": item.get("color", "none"),
            "article_type": item.get("article_type", "none"),
            "gender": item.get("gender", "none"),
            "master_category": item.get("master_category", "none"),
            "style_image": item.get("style_image"),
            "landing_page_url": item.get("landing_page_url")
        }
        categories[category] = info

    return categories