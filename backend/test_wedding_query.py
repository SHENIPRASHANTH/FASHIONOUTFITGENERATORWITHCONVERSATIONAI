import sys
import os

# Add the backend directory to sys.path
backend_dir = r"c:\Users\prash\Downloads\Flipkart\backend"
sys.path.append(backend_dir)

from PineconeLocal.query_pinecone import run_pinecone_query
from PineconeLocal.utils.filters import build_hard_filters

def test_wedding_query():
    query = "outfit for men for wedding"
    
    # Simulate Topwear search for wedding
    # GPT might extract: occasion='wedding', gender='men', article_type='shirts' or 'none'
    
    categories = ["topwear", "bottomwear", "footwear", "accessories"]
    
    for cat in categories:
        print(f"\n--- Testing Category: {cat} ---")
        # Trying with 'wedding' as occasion (which will be in query, not in filters if not in uniqueValues)
        hard_filters = {
            "gender": "men"
        }
        if cat == 'topwear': hard_filters['sub_category'] = 'topwear'
        if cat == 'bottomwear': hard_filters['sub_category'] = 'bottomwear'
        
        # Note: run_pinecone_query takes (query, hard_filters)
        # The 'wedding' part is in the 'query' string
        result = run_pinecone_query(query, hard_filters)
        print(f"Result for {cat}:", result)
        
        if result and 'id' in result:
            img_path = os.path.join(backend_dir, "downloaded_images2", f"{result['id']}.jpg")
            exists = os.path.exists(img_path)
            print(f"Image {result['id']}.jpg exists: {exists}")
            if not exists:
                print(f"WARNING: Image {result['id']}.jpg NOT FOUND in {img_path}")

if __name__ == "__main__":
    test_wedding_query()
