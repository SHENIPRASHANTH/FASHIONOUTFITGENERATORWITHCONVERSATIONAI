import sys
import os

# Add the backend directory to sys.path
backend_dir = r"c:\Users\prash\Downloads\Flipkart\backend"
sys.path.append(backend_dir)

from PineconeLocal.query_pinecone import run_pinecone_query
from PineconeLocal.utils.filters import build_hard_filters

def inspect_metadata():
    query = "ethnic wedding wear for men"
    hard_filters = {"gender": "men", "sub_category": "topwear"}
    
    # Let's see what we get for a more specific query
    result = run_pinecone_query(query, hard_filters)
    print("\n--- Metadata Inspection ---")
    if result:
        print("Keys present in metadata:", result.keys())
        for key, value in result.items():
            print(f"{key}: {value}")
    else:
        print("No match found.")

if __name__ == "__main__":
    inspect_metadata()
