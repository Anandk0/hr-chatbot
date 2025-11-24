#!/usr/bin/env python3
"""
Build FAISS index from document embeddings.

Usage:
    python src/build_index.py
"""

import numpy as np
import faiss
from pathlib import Path


def main():
    # Load embeddings
    embeddings_path = Path('data/embeddings.npy')
    if not embeddings_path.exists():
        print(f"Error: {embeddings_path} not found. Run generate_embeddings.py first.")
        return
    
    embeddings = np.load(embeddings_path)
    
    # Ensure embeddings are 2D and float32
    if embeddings.ndim != 2:
        print(f"Error: Embeddings must be 2D, got {embeddings.ndim}D")
        return
    
    if embeddings.dtype != np.float32:
        embeddings = embeddings.astype(np.float32)
    
    # Create FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    
    # Add embeddings to index
    index.add(embeddings)
    
    # Save index
    output_path = Path('data/faiss_index.bin')
    output_path.parent.mkdir(exist_ok=True)
    faiss.write_index(index, str(output_path))
    
    print(f"Added {embeddings.shape[0]} vectors to FAISS index")
    print(f"Index saved to {output_path}")


if __name__ == "__main__":
    main()