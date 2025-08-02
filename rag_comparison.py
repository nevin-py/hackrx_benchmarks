#!/usr/bin/env python3
"""
RAG Performance Comparison: TF-IDF + LSA vs SentenceTransformers MiniLM
Direct comparison for RAG retrieval decision making
"""

import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import re

def load_sample_documents():
    """Load sample documents for testing"""
    return [
        "Machine learning is a subset of artificial intelligence that enables computers to learn without explicit programming.",
        "Neural networks are computing systems inspired by biological neural networks that process information.",
        "Deep learning uses multiple layers of neural networks to model high-level abstractions in data.",
        "Natural language processing helps computers understand and interpret human language effectively.",
        "Computer vision enables machines to interpret and understand visual information from the world.",
        "Reinforcement learning is a type of machine learning where agents learn through trial and error.",
        "Supervised learning uses labeled training data to learn a mapping from inputs to outputs.",
        "Unsupervised learning finds hidden patterns in data without using labeled examples.",
        "Feature engineering involves selecting and transforming variables for machine learning models.",
        "Model evaluation measures how well a machine learning model performs on unseen data."
    ]

def test_rag_queries():
    """Test typical RAG queries"""
    return [
        "What is artificial intelligence?",
        "How do neural networks work?",
        "Explain deep learning concepts",
        "What are the types of machine learning?",
        "How do computers understand language?",
        "What is supervised vs unsupervised learning?",
        "How do you evaluate ML models?",
        "What is computer vision used for?",
        "Explain reinforcement learning",
        "What is feature engineering?"
    ]

class TfIdfLSARetriever:
    def __init__(self, n_components=100):  # Reduced from 300
        self.vectorizer = TfidfVectorizer(
            max_features=1000,  # Reduced from 5000 for small dataset
            stop_words='english',
            ngram_range=(1, 2)
        )
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.doc_embeddings = None
        
    def fit(self, documents):
        """Fit the TF-IDF + LSA model"""
        print("🔧 Training TF-IDF + LSA model...")
        start_time = time.time()
        
        # Create TF-IDF matrix
        tfidf_matrix = self.vectorizer.fit_transform(documents)
        
        # Apply LSA
        self.doc_embeddings = self.svd.fit_transform(tfidf_matrix)
        
        end_time = time.time()
        print(f"   Training time: {end_time - start_time:.3f}s")
        print(f"   Embedding shape: {self.doc_embeddings.shape}")
        
    def query(self, query_text, top_k=3):
        """Retrieve top-k documents for a query"""
        # Transform query
        query_tfidf = self.vectorizer.transform([query_text])
        query_embedding = self.svd.transform(query_tfidf)
        
        # Calculate similarities
        similarities = cosine_similarity(query_embedding, self.doc_embeddings)[0]
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        return [(idx, similarities[idx]) for idx in top_indices]

class SentenceTransformerRetriever:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        print(f"🔧 Loading SentenceTransformer model: {model_name}")
        start_time = time.time()
        self.model = SentenceTransformer(model_name)
        end_time = time.time()
        print(f"   Model loading time: {end_time - start_time:.3f}s")
        self.doc_embeddings = None
        
    def fit(self, documents):
        """Generate embeddings for documents"""
        print("🔧 Generating SentenceTransformer embeddings...")
        start_time = time.time()
        
        self.doc_embeddings = self.model.encode(documents, convert_to_numpy=True)
        
        end_time = time.time()
        print(f"   Embedding time: {end_time - start_time:.3f}s")
        print(f"   Embedding shape: {self.doc_embeddings.shape}")
        
    def query(self, query_text, top_k=3):
        """Retrieve top-k documents for a query"""
        # Generate query embedding
        query_embedding = self.model.encode([query_text], convert_to_numpy=True)
        
        # Calculate similarities
        similarities = cosine_similarity(query_embedding, self.doc_embeddings)[0]
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        return [(idx, similarities[idx]) for idx in top_indices]

def evaluate_retrieval_quality(retriever, documents, queries, method_name):
    """Evaluate retrieval quality"""
    print(f"\n📊 Evaluating {method_name}...")
    
    total_time = 0
    relevance_scores = []
    
    for i, query in enumerate(queries):
        start_time = time.time()
        results = retriever.query(query, top_k=3)
        end_time = time.time()
        
        query_time = end_time - start_time
        total_time += query_time
        
        # Simple relevance scoring based on keyword overlap
        query_words = set(re.findall(r'\w+', query.lower()))
        
        relevance_score = 0
        for doc_idx, similarity in results:
            doc_words = set(re.findall(r'\w+', documents[doc_idx].lower()))
            overlap = len(query_words & doc_words)
            if overlap > 0:
                relevance_score += overlap / len(query_words)
        
        relevance_scores.append(relevance_score / len(results))  # Average relevance
        
        if i < 3:  # Show first 3 examples
            print(f"\n   Query: '{query}'")
            print(f"   Results:")
            for j, (doc_idx, sim) in enumerate(results):
                print(f"     {j+1}. Doc {doc_idx}: {documents[doc_idx][:80]}... (sim: {sim:.3f})")
    
    avg_query_time = total_time / len(queries)
    avg_relevance = np.mean(relevance_scores)
    
    print(f"\n   📈 Performance Summary:")
    print(f"      Average query time: {avg_query_time:.4f}s")
    print(f"      Average relevance score: {avg_relevance:.3f}")
    print(f"      Total evaluation time: {total_time:.3f}s")
    
    return {
        'avg_query_time': avg_query_time,
        'avg_relevance': avg_relevance,
        'total_time': total_time
    }

def main():
    """Compare TF-IDF + LSA vs SentenceTransformers for RAG"""
    print("🎯 RAG Retrieval Comparison: TF-IDF + LSA vs SentenceTransformers MiniLM")
    print("=" * 80)
    
    # Load test data
    documents = load_sample_documents()
    queries = test_rag_queries()
    
    print(f"📚 Test dataset: {len(documents)} documents, {len(queries)} queries")
    
    # Test TF-IDF + LSA
    print("\n" + "="*50)
    print("🔬 Testing TF-IDF + LSA")
    print("="*50)
    
    tfidf_retriever = TfIdfLSARetriever(n_components=100)  # Reduced components
    tfidf_retriever.fit(documents)
    tfidf_results = evaluate_retrieval_quality(tfidf_retriever, documents, queries, "TF-IDF + LSA")
    
    # Test SentenceTransformers
    print("\n" + "="*50)
    print("🔬 Testing SentenceTransformers MiniLM")
    print("="*50)
    
    st_retriever = SentenceTransformerRetriever()
    st_retriever.fit(documents)
    st_results = evaluate_retrieval_quality(st_retriever, documents, queries, "SentenceTransformers")
    
    # Final comparison
    print("\n" + "="*80)
    print("🏆 FINAL COMPARISON FOR RAG SYSTEM")
    print("="*80)
    
    print(f"\n📊 Performance Metrics:")
    print(f"{'Metric':<25} {'TF-IDF + LSA':<15} {'SentenceTransformers':<20}")
    print("-" * 60)
    print(f"{'Query Speed':<25} {tfidf_results['avg_query_time']:.4f}s{'':<8} {st_results['avg_query_time']:.4f}s")
    print(f"{'Relevance Score':<25} {tfidf_results['avg_relevance']:.3f}{'':<12} {st_results['avg_relevance']:.3f}")
    
    speed_ratio = st_results['avg_query_time'] / tfidf_results['avg_query_time']
    print(f"{'Speed Advantage':<25} {'WINNER':<15} {speed_ratio:.1f}x slower")
    
    # Recommendations
    print(f"\n🎯 RECOMMENDATIONS:")
    
    if tfidf_results['avg_relevance'] >= st_results['avg_relevance'] * 0.9:  # Within 10%
        print("✅ **CHOOSE TF-IDF + LSA** for your RAG system:")
        print("   • Similar relevance quality")
        print(f"   • {speed_ratio:.1f}x faster query speed")
        print("   • Lower computational overhead")
        print("   • Deterministic results")
        print("   • No external model dependencies")
    else:
        print("✅ **CHOOSE SentenceTransformers** for your RAG system:")
        print("   • Significantly better semantic understanding")
        print("   • Better handling of paraphrased queries")
        print("   • More robust to vocabulary mismatches")
        print(f"   • Worth the {speed_ratio:.1f}x slower speed for quality")
    
    print(f"\n💡 Additional Considerations:")
    print("   • TF-IDF + LSA: Great for exact term matching, technical documents")
    print("   • SentenceTransformers: Better for natural language queries, conceptual search")
    print("   • Consider hybrid approach: TF-IDF for keyword queries, ST for semantic queries")

if __name__ == "__main__":
    main()
