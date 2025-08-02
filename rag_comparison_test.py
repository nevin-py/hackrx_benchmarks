#!/usr/bin/env python3
"""
RAG Query Comparison Test
Compare TF-IDF+LSA vs SentenceTransformers for typical RAG queries
"""

import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

def test_rag_scenarios():
    """Test both methods with typical RAG scenarios"""
    
    # Sample document chunks (your actual chunks would be larger)
    documents = [
        "Machine learning is a subset of artificial intelligence that enables computers to learn without being explicitly programmed.",
        "Neural networks are computing systems inspired by biological neural networks. They consist of interconnected nodes called neurons.",
        "Deep learning uses artificial neural networks with multiple layers to model and understand complex patterns in data.",
        "Natural language processing helps computers understand, interpret and generate human language in a valuable way.",
        "Computer vision enables machines to interpret and understand visual information from the world around them.",
        "Reinforcement learning is a type of machine learning where agents learn through interaction with an environment.",
        "Data preprocessing involves cleaning, transforming and organizing raw data before analysis or model training.",
        "Feature engineering is the process of selecting and transforming variables for machine learning models."
    ]
    
    # Typical RAG queries
    queries = [
        "How do computers learn?",  # Semantic understanding needed
        "What is machine learning?",  # Exact term match
        "Explain neural networks",  # Technical explanation
        "How does AI understand language?",  # Cross-concept query
        "What's the difference between ML and deep learning?"  # Comparison query
    ]
    
    print("🔍 RAG Query Comparison Test")
    print("=" * 50)
    
    # Test TF-IDF + LSA
    print("\n1️⃣ Testing TF-IDF + LSA...")
    start_time = time.time()
    
    vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(documents)
    
    # Adjust SVD components based on actual features
    n_features = tfidf_matrix.shape[1]
    n_components = min(50, n_features - 1)  # Use fewer components
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    tfidf_lsa_embeddings = svd.fit_transform(tfidf_matrix)
    
    tfidf_setup_time = time.time() - start_time
    print(f"   Setup time: {tfidf_setup_time:.3f}s")
    
    # Test queries
    tfidf_results = []
    for query in queries:
        start_time = time.time()
        query_tfidf = vectorizer.transform([query])
        query_lsa = svd.transform(query_tfidf)
        similarities = cosine_similarity(query_lsa, tfidf_lsa_embeddings)[0]
        top_match_idx = np.argmax(similarities)
        query_time = time.time() - start_time
        
        tfidf_results.append({
            'query': query,
            'top_match': documents[top_match_idx],
            'similarity': similarities[top_match_idx],
            'time': query_time
        })
    
    # Test SentenceTransformers
    print("\n2️⃣ Testing SentenceTransformers MiniLM...")
    start_time = time.time()
    
    model = SentenceTransformer('all-MiniLM-L6-v2')
    doc_embeddings = model.encode(documents)
    
    st_setup_time = time.time() - start_time
    print(f"   Setup time: {st_setup_time:.3f}s")
    
    # Test queries
    st_results = []
    for query in queries:
        start_time = time.time()
        query_embedding = model.encode([query])
        similarities = cosine_similarity(query_embedding, doc_embeddings)[0]
        top_match_idx = np.argmax(similarities)
        query_time = time.time() - start_time
        
        st_results.append({
            'query': query,
            'top_match': documents[top_match_idx],
            'similarity': similarities[top_match_idx],
            'time': query_time
        })
    
    # Compare results
    print("\n📊 Query-by-Query Comparison:")
    print("=" * 80)
    
    for i, query in enumerate(queries):
        print(f"\n🔍 Query: \"{query}\"")
        print(f"TF-IDF+LSA → Similarity: {tfidf_results[i]['similarity']:.3f}, Time: {tfidf_results[i]['time']:.4f}s")
        print(f"    Match: {tfidf_results[i]['top_match'][:80]}...")
        print(f"SentenceT → Similarity: {st_results[i]['similarity']:.3f}, Time: {st_results[i]['time']:.4f}s")  
        print(f"    Match: {st_results[i]['top_match'][:80]}...")
        
        # Winner analysis
        if tfidf_results[i]['similarity'] > st_results[i]['similarity']:
            print("    🏆 TF-IDF+LSA found better match")
        elif st_results[i]['similarity'] > tfidf_results[i]['similarity']:
            print("    🏆 SentenceTransformers found better match")
        else:
            print("    🤝 Tie in similarity")
    
    # Overall performance
    print(f"\n⚡ Performance Summary:")
    print(f"TF-IDF+LSA:")
    print(f"   Setup: {tfidf_setup_time:.3f}s")
    print(f"   Avg query: {np.mean([r['time'] for r in tfidf_results]):.4f}s")
    print(f"   Avg similarity: {np.mean([r['similarity'] for r in tfidf_results]):.3f}")
    
    print(f"SentenceTransformers:")
    print(f"   Setup: {st_setup_time:.3f}s") 
    print(f"   Avg query: {np.mean([r['time'] for r in st_results]):.4f}s")
    print(f"   Avg similarity: {np.mean([r['similarity'] for r in st_results]):.3f}")
    
    # Recommendations
    print(f"\n🎯 Recommendations:")
    if np.mean([r['similarity'] for r in tfidf_results]) > np.mean([r['similarity'] for r in st_results]):
        print("   📈 TF-IDF+LSA showed better average retrieval quality")
    else:
        print("   📈 SentenceTransformers showed better average retrieval quality")
    
    speed_advantage = tfidf_setup_time / st_setup_time
    print(f"   ⚡ TF-IDF+LSA is {speed_advantage:.1f}x faster for setup")
    
    query_speed_ratio = np.mean([r['time'] for r in st_results]) / np.mean([r['time'] for r in tfidf_results])
    print(f"   🔍 TF-IDF+LSA is {query_speed_ratio:.1f}x faster for queries")

if __name__ == "__main__":
    test_rag_scenarios()
