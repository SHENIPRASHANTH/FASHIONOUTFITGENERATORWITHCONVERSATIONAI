"""
quick_upsert_test.py
====================
Quick end-to-end pipeline test: downloads images for the first 500 products
from main_dataset.csv, generates CLIP + BM25 embeddings, creates the
Pinecone index (if it doesn't exist), then upserts all vectors.

Run from the backend/ directory:
    python quick_upsert_test.py

Requirements:
    - PINECONE_API_KEY and PINECONE_ENVIRONMENT set in backend/.env
    - pip install pinecone pinecone-text sentence-transformers pillow pandas requests chardet python-dotenv
"""

import os
import sys
import time
import pickle
import chardet
import requests
import pandas as pd
from io import BytesIO
from PIL import Image
from dotenv import load_dotenv, find_dotenv

# ── Load .env (looks upward from this file) ──────────────────────────────────
load_dotenv(find_dotenv(usecwd=True))

PINECONE_API_KEY  = os.getenv("PINECONE_API_KEY")
PINECONE_ENV      = os.getenv("PINECONE_ENVIRONMENT")   # e.g. "us-east-1-aws"
INDEX_NAME        = "final-database"
DIMENSION         = 512
SAMPLE_SIZE       = 500        # number of products to test with
BATCH_SIZE        = 50         # vectors per upsert call
IMG_DIR           = "downloaded_images2"
CSV_PATH          = "dataset/main_dataset.csv"
BM25_PKL          = "bm25_test.pkl"

# ── Validate keys ─────────────────────────────────────────────────────────────
if not PINECONE_API_KEY or PINECONE_API_KEY.startswith("your_"):
    print("❌  PINECONE_API_KEY is not set in backend/.env — please fill it in first.")
    sys.exit(1)

# ── Imports that take time (after .env check so failure is fast) ──────────────
print("⏳  Loading models (CLIP + BM25) — this takes ~30s on first run …")
import torch
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
from pinecone_text.sparse import BM25Encoder

# ─────────────────────────────────────────────────────────────────────────────
# 1. Read & sample CSV
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n📂  Reading CSV: {CSV_PATH}")
with open(CSV_PATH, "rb") as f:
    enc = chardet.detect(f.read(100_000))["encoding"]
df = pd.read_csv(CSV_PATH, encoding=enc)

required_cols = [
    "id", "product_display_name", "brand_name", "master_category",
    "sub_category", "article_type", "gender", "color", "season",
    "occasion", "style_image", "landing_page_url"
]
# Keep only columns that exist (graceful handling)
available = [c for c in required_cols if c in df.columns]
df = df[available].head(SAMPLE_SIZE).reset_index(drop=True)
print(f"✅  Loaded {len(df)} rows  |  columns: {available}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Download images
# ─────────────────────────────────────────────────────────────────────────────
os.makedirs(IMG_DIR, exist_ok=True)
print(f"\n🌐  Downloading images → ./{IMG_DIR}/  (skips already-downloaded)")

ok, failed = 0, 0
for _, row in df.iterrows():
    img_path = os.path.join(IMG_DIR, f"{row['id']}.jpg")
    if os.path.exists(img_path):
        ok += 1
        continue
    try:
        resp = requests.get(row["style_image"], timeout=10)
        if resp.status_code == 200:
            with open(img_path, "wb") as f:
                f.write(resp.content)
            ok += 1
        else:
            failed += 1
    except Exception:
        failed += 1

print(f"✅  Images ready: {ok}  |  ❌ failed: {failed}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. Load models
# ─────────────────────────────────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n🤖  Loading CLIP model on {device} …")
clip_model = SentenceTransformer("sentence-transformers/clip-ViT-B-32", device=device)

print("🤖  Fitting BM25 on product names …")
bm25 = BM25Encoder()
bm25.fit(df["product_display_name"].fillna("").tolist())
with open(BM25_PKL, "wb") as f:
    pickle.dump(bm25, f)
print(f"✅  BM25 saved → {BM25_PKL}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. Set up Pinecone (new SDK v3+ style)
# ─────────────────────────────────────────────────────────────────────────────
print("\n🌲  Connecting to Pinecone …")
pc = Pinecone(api_key=PINECONE_API_KEY)

existing = [idx.name for idx in pc.list_indexes()]
if INDEX_NAME not in existing:
    print(f"   Creating index '{INDEX_NAME}' …")
    # Determine cloud/region from PINECONE_ENV (e.g. "us-east-1-aws" → cloud=aws, region=us-east-1)
    # Default to serverless on AWS us-east-1 if env not parseable
    cloud  = "aws"
    region = "us-east-1"
    if PINECONE_ENV:
        if PINECONE_ENV.endswith("-aws"):
            region, cloud = PINECONE_ENV.replace("-aws", ""), "aws"
        elif PINECONE_ENV.endswith("-gcp"):
            region, cloud = PINECONE_ENV.replace("-gcp", ""), "gcp"
        elif PINECONE_ENV.endswith("-azure"):
            region, cloud = PINECONE_ENV.replace("-azure", ""), "azure"
        else:
            region, cloud = PINECONE_ENV, "aws"
    pc.create_index(
        name      = INDEX_NAME,
        dimension = DIMENSION,
        metric    = "dotproduct",
        spec      = ServerlessSpec(cloud=cloud, region=region),
    )
    print(f"✅  Index '{INDEX_NAME}' created (cloud={cloud}, region={region})")
else:
    print(f"✅  Index '{INDEX_NAME}' already exists.")

index = pc.Index(INDEX_NAME)

# ─────────────────────────────────────────────────────────────────────────────
# 5. Generate embeddings & upsert in batches
# ─────────────────────────────────────────────────────────────────────────────
text_cols = [c for c in ["product_display_name", "master_category", "sub_category",
                          "color", "occasion"] if c in df.columns]

meta_cols = [c for c in [
    "id", "product_display_name", "brand_name", "master_category",
    "sub_category", "article_type", "gender", "color", "season",
    "occasion", "style_image", "landing_page_url"
] if c in df.columns]

print(f"\n🚀  Upserting {len(df)} vectors in batches of {BATCH_SIZE} …")
total_upserted = 0
t0 = time.time()

for batch_start in range(0, len(df), BATCH_SIZE):
    batch = df.iloc[batch_start : batch_start + BATCH_SIZE]

    # Build text strings for BM25
    text_strings = [
        " ".join(str(row[c]) for c in text_cols if pd.notna(row[c]) and str(row[c]).lower() != "none")
        for _, row in batch.iterrows()
    ]

    # Load images (use blank 224×224 RGB if image missing)
    imgs = []
    for _, row in batch.iterrows():
        img_path = os.path.join(IMG_DIR, f"{row['id']}.jpg")
        if os.path.exists(img_path):
            try:
                imgs.append(Image.open(img_path).convert("RGB"))
                continue
            except Exception:
                pass
        imgs.append(Image.new("RGB", (224, 224), color=(200, 200, 200)))

    # Embeddings
    sparse_embeds = bm25.encode_documents(text_strings)
    dense_embeds  = clip_model.encode(imgs).tolist()

    # Build upsert payload
    upserts = []
    for sparse, dense, (_, row) in zip(sparse_embeds, dense_embeds, batch.iterrows()):
        meta = {c: str(row[c]) if pd.notna(row[c]) else "" for c in meta_cols}
        meta["id"] = int(row["id"])        # keep numeric for filtering
        upserts.append({
            "id":            str(row["id"]),
            "values":        dense,
            "sparse_values": sparse,
            "metadata":      meta,
        })

    index.upsert(vectors=upserts)
    total_upserted += len(upserts)
    elapsed = time.time() - t0
    print(f"   Batch {batch_start // BATCH_SIZE + 1}: upserted {total_upserted}/{len(df)} "
          f"  [{elapsed:.1f}s elapsed]")

# ─────────────────────────────────────────────────────────────────────────────
# 6. Done
# ─────────────────────────────────────────────────────────────────────────────
stats = index.describe_index_stats()
print(f"\n🎉  Done!  Total vectors in index: {stats.get('total_vector_count', stats)}")
print(f"⏱️   Total time: {time.time() - t0:.1f}s")
print("\nNext step → run the backend server:")
print("    python server.py")
