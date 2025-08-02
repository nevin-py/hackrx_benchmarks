#!/usr/bin/env python3
"""
Hybrid RAG Approach Demonstration

This script demonstrates the production-ready hybrid approach:
1. TF-IDF for fast initial filtering (top 100-200 candidates)
2. MiniLM for semantic re-ranking (top 10-20 final results)

This approach combines the speed of traditional methods with the quality
of modern semantic embeddings.
"""

import os
import time
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from pathlib import Path

# Document processing
import PyPDF2
import fitz  # PyMuPDF

# Traditional and semantic embeddings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# Setup
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("hybrid_rag_demo")

class HybridRAGRetriever:
    """
    Production-ready hybrid RAG retrieval system
    """
    
    def __init__(self, device='cpu'):
        self.device = device
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.semantic_model = None
        self.chunks = None
        
    def index_documents(self, chunks: List[str]):
        """Index documents for hybrid retrieval"""
        logger.info(f"🔍 Indexing {len(chunks)} document chunks...")
        
        self.chunks = chunks
        
        # Stage 1: Build TF-IDF index for fast filtering
        logger.info("   Building TF-IDF index for fast filtering...")
        tfidf_start = time.time()
        
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,  # Ignore terms that appear in less than 2 documents
            max_df=0.8  # Ignore terms that appear in more than 80% of documents
        )
        
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(chunks)
        tfidf_time = time.time() - tfidf_start
        logger.info(f"   ✅ TF-IDF index built in {tfidf_time:.2f}s")
        
        # Stage 2: Load semantic model for re-ranking
        logger.info("   Loading semantic model for re-ranking...")
        semantic_start = time.time()
        self.semantic_model = SentenceTransformer('all-MiniLM-L6-v2', device=self.device)
        semantic_time = time.time() - semantic_start
        logger.info(f"   ✅ Semantic model loaded in {semantic_time:.2f}s")
        
        logger.info(f"🎯 Hybrid index ready! Total setup time: {tfidf_time + semantic_time:.2f}s")
    
    def retrieve(self, query: str, top_k_final: int = 10, top_k_candidates: int = 100) -> List[Dict]:
        """
        Hybrid retrieval: TF-IDF filtering + semantic re-ranking
        
        Args:
            query: Search query
            top_k_final: Final number of results to return
            top_k_candidates: Number of candidates from TF-IDF filtering
        
        Returns:
            List of ranked results with scores and metadata
        """
        if self.tfidf_vectorizer is None or self.semantic_model is None:
            raise ValueError("Documents not indexed. Call index_documents() first.")
        
        logger.info(f"🔍 Processing query: '{query[:50]}{'...' if len(query) > 50 else ''}'")
        
        # Stage 1: TF-IDF fast filtering
        logger.info(f"   Stage 1: TF-IDF filtering (top {top_k_candidates} candidates)...")
        tfidf_start = time.time()
        
        # Transform query using existing TF-IDF vectorizer
        query_tfidf = self.tfidf_vectorizer.transform([query])
        
        # Calculate similarities
        tfidf_similarities = cosine_similarity(query_tfidf, self.tfidf_matrix)[0]
        
        # Get top candidates
        top_candidate_indices = np.argsort(tfidf_similarities)[-top_k_candidates:][::-1]
        candidate_chunks = [self.chunks[i] for i in top_candidate_indices]
        
        tfidf_time = time.time() - tfidf_start
        logger.info(f"   ✅ TF-IDF filtering completed in {tfidf_time:.3f}s")
        
        # Stage 2: Semantic re-ranking
        logger.info(f"   Stage 2: Semantic re-ranking (top {top_k_final} results)...")
        semantic_start = time.time()
        
        # Encode query and candidates with semantic model
        query_embedding = self.semantic_model.encode([query], convert_to_numpy=True)
        candidate_embeddings = self.semantic_model.encode(
            candidate_chunks, 
            convert_to_numpy=True,
            show_progress_bar=False
        )
        
        # Calculate semantic similarities
        semantic_similarities = cosine_similarity(query_embedding, candidate_embeddings)[0]
        
        # Get final top-k results
        top_final_indices = np.argsort(semantic_similarities)[-top_k_final:][::-1]
        
        semantic_time = time.time() - semantic_start
        logger.info(f"   ✅ Semantic re-ranking completed in {semantic_time:.3f}s")
        
        # Prepare results
        results = []
        for rank, idx in enumerate(top_final_indices):
            original_idx = top_candidate_indices[idx]
            results.append({
                'rank': rank + 1,
                'chunk_id': original_idx,
                'content': candidate_chunks[idx][:200] + '...' if len(candidate_chunks[idx]) > 200 else candidate_chunks[idx],
                'tfidf_score': float(tfidf_similarities[original_idx]),
                'semantic_score': float(semantic_similarities[idx]),
                'hybrid_score': float(semantic_similarities[idx]),  # Final ranking by semantic score
                'full_content': candidate_chunks[idx]
            })
        
        total_time = tfidf_time + semantic_time
        logger.info(f"🏁 Query processed in {total_time:.3f}s (TF-IDF: {tfidf_time:.3f}s + Semantic: {semantic_time:.3f}s)")
        
        return results
    
    def compare_approaches(self, query: str) -> Dict:
        """Compare different retrieval approaches"""
        results = {}
        
        # 1. TF-IDF only
        logger.info("📊 Comparing retrieval approaches...")
        
        start_time = time.time()
        query_tfidf = self.tfidf_vectorizer.transform([query])
        tfidf_similarities = cosine_similarity(query_tfidf, self.tfidf_matrix)[0]
        top_tfidf_indices = np.argsort(tfidf_similarities)[-10:][::-1]
        tfidf_only_time = time.time() - start_time
        
        results['tfidf_only'] = {
            'time': tfidf_only_time,
            'top_scores': [float(tfidf_similarities[i]) for i in top_tfidf_indices[:5]],
            'method': 'TF-IDF Only'
        }
        
        # 2. Semantic only (MiniLM)
        start_time = time.time()
        query_embedding = self.semantic_model.encode([query], convert_to_numpy=True)
        all_embeddings = self.semantic_model.encode(self.chunks, convert_to_numpy=True, show_progress_bar=False)
        semantic_similarities = cosine_similarity(query_embedding, all_embeddings)[0]
        top_semantic_indices = np.argsort(semantic_similarities)[-10:][::-1]
        semantic_only_time = time.time() - start_time
        
        results['semantic_only'] = {
            'time': semantic_only_time,
            'top_scores': [float(semantic_similarities[i]) for i in top_semantic_indices[:5]],
            'method': 'Semantic Only (MiniLM)'
        }
        
        # 3. Hybrid approach
        start_time = time.time()
        hybrid_results = self.retrieve(query, top_k_final=10, top_k_candidates=100)
        hybrid_time = time.time() - start_time
        
        results['hybrid'] = {
            'time': hybrid_time,
            'top_scores': [r['semantic_score'] for r in hybrid_results[:5]],
            'method': 'Hybrid (TF-IDF + MiniLM)'
        }
        
        return results

def load_documents_from_cache(cache_folder: str) -> List[str]:
    """Load and chunk documents from cache folder"""
    cache_path = Path(cache_folder)
    documents = []
    
    for pdf_file in cache_path.glob("*.pdf"):
        try:
            doc = fitz.open(str(pdf_file))
            text = ""
            for page in doc:
                text += page.get_text()
            documents.append(text)
            logger.info(f"Loaded: {pdf_file.name}")
        except Exception as e:
            logger.error(f"Error loading {pdf_file}: {e}")
    
    return documents

def chunk_text(text: str, chunk_size: int = 2000, overlap: int = 400) -> List[str]:
    """Chunk text using Extra_Large strategy"""
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        if chunk.strip():
            chunks.append(chunk.strip())
        
        start = end - overlap
        if start >= len(text):
            break
    
    return chunks

def main():
    """Demonstrate hybrid RAG approach"""
    print("🚀 Hybrid RAG Approach Demonstration")
    print("=" * 60)
    
    # Load documents
    cache_folder = "cache"
    documents = load_documents_from_cache(cache_folder)
    
    if not documents:
        print("❌ No documents found in cache folder")
        return
    
    # Chunk all documents
    all_chunks = []
    for doc in documents:
        chunks = chunk_text(doc)
        all_chunks.extend(chunks)
    
    logger.info(f"📚 Loaded {len(documents)} documents, created {len(all_chunks)} chunks")
    
    # Initialize hybrid retriever
    retriever = HybridRAGRetriever()
    retriever.index_documents(all_chunks)
    
    # Test queries
    test_queries = [
        "machine learning algorithms and neural networks",
        "data processing and analysis techniques",
        "software development best practices",
        "performance optimization methods",
        "security and privacy considerations"
    ]
    
    print("\n🔍 Testing Hybrid Retrieval Approach")
    print("=" * 60)
    
    for i, query in enumerate(test_queries[:3], 1):  # Test first 3 queries
        print(f"\n📝 Query {i}: {query}")
        print("-" * 50)
        
        # Get hybrid results
        results = retriever.retrieve(query, top_k_final=5, top_k_candidates=50)
        
        print("🏆 Top 3 Results:")
        for result in results[:3]:
            print(f"   {result['rank']}. (Score: {result['semantic_score']:.3f}) {result['content']}")
        
        # Compare approaches
        comparison = retriever.compare_approaches(query)
        
        print(f"\n⚡ Performance Comparison:")
        for approach, data in comparison.items():
            print(f"   {data['method']}: {data['time']:.3f}s")
        
        print(f"\n💡 Speed improvement: {comparison['semantic_only']['time']/comparison['hybrid']['time']:.1f}x faster than semantic-only")
    
    print("\n✅ Hybrid RAG demonstration completed!")
    print("\n📊 Key Benefits of Hybrid Approach:")
    print("   • Fast initial filtering with TF-IDF")
    print("   • High-quality semantic re-ranking with MiniLM") 
    print("   • Best of both worlds: speed + accuracy")
    print("   • Production-ready scalability")

if __name__ == "__main__":
    main()
