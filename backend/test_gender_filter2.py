from PineconeLocal.utils.pinecone_utils import setup_pinecone

idx, model, bm25 = setup_pinecone()
zero_vec = [0.0] * 512

res1 = idx.query(vector=zero_vec, top_k=5, filter={'gender': {'$eq': 'men'}}, include_metadata=True)
res2 = idx.query(vector=zero_vec, top_k=5, filter={'gender': {'$eq': 'men'}, 'occasion': {'$eq': 'ethnic'}}, include_metadata=True)

with open('test_gender2.txt', 'w') as f:
    f.write(f"men eq matches: {len(res1['matches'])}\n")
    f.write(f"men ethnic eq matches: {len(res2['matches'])}\n")
