from PineconeLocal.utils.pinecone_utils import setup_pinecone
import sys

idx, model, bm25 = setup_pinecone()
zero_vec = [0.0] * 512

res1 = idx.query(vector=zero_vec, top_k=5, filter={'gender': {'$eq': 'men'}}, include_metadata=True)

with open('test_pinecone_metadata.txt', 'w') as f:
    for match in res1['matches']:
        f.write(f"ID: {match['id']}\n")
        f.write(f"Metadata: {match['metadata']}\n")
        f.write("-" * 40 + "\n")
