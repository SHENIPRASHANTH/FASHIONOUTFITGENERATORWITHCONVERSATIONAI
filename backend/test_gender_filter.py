from PineconeLocal.utils.pinecone_utils import setup_pinecone
import sys

idx, model, bm25 = setup_pinecone()
zero_vec = [0.0] * 512

res1 = idx.query(vector=zero_vec, top_k=5, filter={'gender': 'Men'}, include_metadata=True)
res2 = idx.query(vector=zero_vec, top_k=5, filter={'gender': 'men'}, include_metadata=True)
res3 = idx.query(vector=zero_vec, top_k=5, filter={'gender': 'Women'}, include_metadata=True)
res4 = idx.query(vector=zero_vec, top_k=5, filter={'gender': 'women'}, include_metadata=True)

with open('test_gender.txt', 'w') as f:
    f.write(f"Men caps: {len(res1['matches'])}\n")
    f.write(f"men lower: {len(res2['matches'])}\n")
    f.write(f"Women caps: {len(res3['matches'])}\n")
    f.write(f"women lower: {len(res4['matches'])}\n")
