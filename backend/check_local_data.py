import sys
import os

# Add the backend directory to sys.path
backend_dir = r"c:\Users\prash\Downloads\Flipkart\backend"
sys.path.append(backend_dir)

from PineconeLocal.utils.pinecone_utils import setup_pinecone
import pickle

def check_local_images():
    images_dir = os.path.join(backend_dir, "downloaded_images2")
    local_ids = [f.replace('.jpg', '') for f in os.listdir(images_dir) if f.endswith('.jpg')]
    
    print(f"Total local images: {len(local_ids)}")
    print(f"Sample IDs: {local_ids[:10]}")
    
    pinecone_index, model, bm25 = setup_pinecone()
    
    # Query Pinecone for some of these IDs to see what they are
    for iid in local_ids[:20]:
        try:
            res = pinecone_index.fetch(ids=[iid])
            if iid in res['vectors']:
                meta = res['vectors'][iid]['metadata']
                print(f"ID {iid}: {meta.get('product_display_name')} | Usage: {meta.get('usage')} | Gender: {meta.get('gender')}")
        except Exception as e:
            print(f"Error fetching {iid}: {e}")

if __name__ == "__main__":
    check_local_images()
