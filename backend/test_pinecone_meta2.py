from PineconeLocal.utils.pinecone_utils import setup_pinecone
import sys

idx, model, bm25 = setup_pinecone()
zero_vec = [0.0] * 512

res1 = idx.query(vector=zero_vec, top_k=5, filter={'gender': {'$eq': 'men'}, 'sub_category': {'$eq': 'topwear'}}, include_metadata=True)

with open('test_pinecone_meta2.txt', 'w') as f:
    f.write(f"Matches for men+topwear: {len(res1['matches'])}\n")
    for match in res1['matches']:
        f.write(f"ID: {match['id']}\n")
        f.write(f"Metadata: {match['metadata']}\n")
        f.write("-" * 40 + "\n")
