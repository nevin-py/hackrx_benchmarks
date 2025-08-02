#!/usr/bin/env python3
"""
Extra_Large Chunking Strategy Benchmark for RAG Retrieval System

This script implements the Extra_Large chunking strategy (2000 chars, 400 overlap)
and benchmarks different embedding methods for documents in the cache folder.
Based on benchmark results: optimized for quality and efficiency.
"""

import asyncio
import os
import time
import json
import statistics
import logging
import re
import io
from pathlib import Path
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
from datetime import datetime

# Document processing
import PyPDF2
import fitz  # PyMuPDF

# Traditional embedding methods
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

# Modern embedding models
from sentence_transformers import SentenceTransformer
import torch

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("extra_large_embedding_benchmark")

@dataclass
class EmbeddingConfig:
    """Configuration for embedding model"""
    name: str
    model_name: str
    dimension: int
    device: str = 'cpu'

@dataclass
class BenchmarkResult:
    """Results from benchmarking an embedding method"""
    embedding_method: str
    chunking_method: str
    chunk_size: int
    num_chunks: int
    embedding_time: float
    memory_usage: float
    embedding_dimension: int
    avg_chunk_length: float
    retrieval_accuracy: float
    semantic_coherence: float

class ExtraLargeChunker:
    """Extra Large chunking strategy implementation for RAG benchmarking"""
    
    def __init__(self):
        self.strategy_name = "Extra_Large"
        self.chunk_size = 2000
        self.overlap = 400
        
    def chunk_text_extra_large(self, text: str) -> Tuple[List[str], float]:
        """Extra Large chunking strategy implementation"""
        logger.info(f"🧪 Applying {self.strategy_name} chunking strategy...")
        logger.info(f"📐 Chunk size: {self.chunk_size}, Overlap: {self.overlap}")
        
        start_time = time.time()
        chunks = []
        text_len = len(text)
        
        start = 0
        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            
            # Find better boundary - look for sentence endings
            if end < text_len:
                # Look backwards up to 200 chars for a good break point
                for i in range(min(200, end - start)):
                    char_pos = end - i
                    if text[char_pos] in '.!?\n' and char_pos > 0 and text[char_pos - 1] not in '.!?\n':
                        end = char_pos + 1  # Include the punctuation
                        logger.debug(f"Found good boundary at position {end}")
                        break
                        
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
                
            # Move to next chunk with overlap
            start += (self.chunk_size - self.overlap)
            
        end_time = time.time()
        processing_time = end_time - start_time
        
        logger.info(f"✅ {self.strategy_name} chunking completed in {processing_time:.3f}s")
        logger.info(f"📦 Generated {len(chunks)} chunks")
        
        return chunks, processing_time
        
    def analyze_chunks(self, chunks: List[str], document_text: str) -> Dict[str, Any]:
        """Comprehensive analysis of chunk quality"""
        logger.info("📊 Analyzing chunk quality...")
        
        if not chunks:
            return {}
            
        # Basic statistics
        chunk_lengths = [len(chunk) for chunk in chunks]
        
        # Text coverage
        total_chunk_chars = sum(chunk_lengths)
        text_coverage = min(total_chunk_chars / len(document_text), 1.0) if document_text else 0
        
        # Semantic quality analysis
        semantic_scores = []
        boundary_scores = []
        
        # Analyze first 20 chunks for detailed metrics
        sample_size = min(20, len(chunks))
        
        for i, chunk in enumerate(chunks[:sample_size]):
            # Semantic coherence
            sentences = re.split(r'[.!?]+', chunk)
            complete_sentences = sum(1 for s in sentences if len(s.strip()) > 10)
            total_parts = len(sentences)
            
            # Scientific/technical content detection
            technical_keywords = ['analysis', 'system', 'method', 'process', 'function', 
                                'algorithm', 'implementation', 'framework', 'model', 'data']
            keyword_count = sum(1 for word in technical_keywords if word.lower() in chunk.lower())
            keyword_density = keyword_count / len(technical_keywords)
            
            if total_parts > 0:
                sentence_completeness = complete_sentences / total_parts
                semantic_score = (sentence_completeness * 0.7) + (keyword_density * 0.3)
                semantic_scores.append(semantic_score)
                
            # Boundary quality (for chunks that have next chunk)
            if i < len(chunks) - 1:
                next_chunk = chunks[i + 1]
                
                # Check if current chunk ends well
                ends_well = chunk.rstrip()[-1] in '.!?:;' if chunk.rstrip() else False
                
                # Check if next chunk starts well
                starts_well = next_chunk.lstrip()[0].isupper() if next_chunk.lstrip() else False
                
                # Topic continuity
                current_words = set(re.findall(r'\w+', chunk.lower()[-300:]))
                next_words = set(re.findall(r'\w+', next_chunk.lower()[:300]))
                overlap_ratio = len(current_words & next_words) / max(len(current_words | next_words), 1)
                
                boundary_score = (
                    (0.4 if ends_well else 0.0) +
                    (0.4 if starts_well else 0.0) +
                    (0.2 * min(overlap_ratio * 5, 1.0))
                )
                boundary_scores.append(boundary_score)
        
        # Calculate overall quality score
        semantic_score = statistics.mean(semantic_scores) if semantic_scores else 0.0
        boundary_score = statistics.mean(boundary_scores) if boundary_scores else 0.0
        
        chunk_quality_score = (
            text_coverage * 0.3 +
            semantic_score * 0.4 +
            boundary_score * 0.3
        )
        
        analysis = {
            "strategy_name": self.strategy_name,
            "chunk_count": len(chunks),
            "avg_chunk_length": statistics.mean(chunk_lengths),
            "min_chunk_length": min(chunk_lengths),
            "max_chunk_length": max(chunk_lengths),
            "median_chunk_length": statistics.median(chunk_lengths),
            "chunk_length_std": statistics.stdev(chunk_lengths) if len(chunk_lengths) > 1 else 0,
            "text_coverage": text_coverage,
            "semantic_quality": semantic_score,
            "boundary_quality": boundary_score,
            "overall_quality_score": chunk_quality_score,
            "total_characters": total_chunk_chars,
            "chunk_size_target": self.chunk_size,
            "overlap_target": self.overlap,
            "size_efficiency": statistics.mean(chunk_lengths) / self.chunk_size,  # How close to target size
        }
        
        return analysis

class EmbeddingBenchmark:
    """Main benchmarking class for different embedding methods"""
    
    def __init__(self, cache_folder: str = "cache"):
        self.doc_processor = DocumentProcessor(cache_folder)
        self.chunker = TextChunker()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Using device: {self.device}")
        
        # Initialize embedding models
        self.embedding_models = self._initialize_embedding_models()
        
    def _initialize_embedding_models(self) -> Dict[str, EmbeddingConfig]:
        """Initialize different embedding model configurations"""
        models = {
            'sentence_transformers_mini': EmbeddingConfig(
                name='SentenceTransformers MiniLM',
                model_name='all-MiniLM-L6-v2',
                dimension=384,
                device=self.device
            ),
            'sentence_transformers_base': EmbeddingConfig(
                name='SentenceTransformers Base',
                model_name='all-mpnet-base-v2',
                dimension=768,
                device=self.device
            ),
            'tfidf': EmbeddingConfig(
                name='TF-IDF',
                model_name='tfidf',
                dimension=1000,  # Will be set based on vocabulary
                device='cpu'
            ),
            'tfidf_lsa': EmbeddingConfig(
                name='TF-IDF + LSA',
                model_name='tfidf_lsa',
                dimension=300,
                device='cpu'
            )
        }
        
        return models
    
    def get_embeddings(self, texts: List[str], config: EmbeddingConfig) -> Tuple[np.ndarray, float]:
        """Generate embeddings for texts using specified model"""
        start_time = time.time()
        
        if config.model_name == 'tfidf':
            embeddings = self._get_tfidf_embeddings(texts)
        elif config.model_name == 'tfidf_lsa':
            embeddings = self._get_tfidf_lsa_embeddings(texts, config.dimension)
        elif config.model_name.startswith('all-'):
            embeddings = self._get_sentence_transformer_embeddings(texts, config.model_name)
        else:
            raise ValueError(f"Unsupported model: {config.model_name}")
        
        embedding_time = time.time() - start_time
        return embeddings, embedding_time
    
    def _get_tfidf_embeddings(self, texts: List[str]) -> np.ndarray:
        """Generate TF-IDF embeddings"""
        vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        embeddings = vectorizer.fit_transform(texts).toarray()
        return embeddings
    
    def _get_tfidf_lsa_embeddings(self, texts: List[str], n_components: int) -> np.ndarray:
        """Generate TF-IDF + LSA embeddings"""
        vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        tfidf_matrix = vectorizer.fit_transform(texts)
        
        # Apply LSA (SVD)
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        embeddings = svd.fit_transform(tfidf_matrix)
        return embeddings
    
    def _get_sentence_transformer_embeddings(self, texts: List[str], model_name: str) -> np.ndarray:
        """Generate SentenceTransformer embeddings"""
        model = SentenceTransformer(model_name, device=self.device)
        embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        return embeddings
    
    def evaluate_retrieval_quality(self, embeddings: np.ndarray, chunks: List[str]) -> Tuple[float, float]:
        """Evaluate retrieval quality using synthetic queries"""
        if len(chunks) < 2:
            return 0.0, 0.0
        
        # Calculate semantic coherence (average cosine similarity between adjacent chunks)
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = cosine_similarity([embeddings[i]], [embeddings[i + 1]])[0][0]
            similarities.append(sim)
        
        semantic_coherence = np.mean(similarities) if similarities else 0.0
        
        # Simple retrieval accuracy simulation
        # (In practice, you'd use actual queries and ground truth)
        random_indices = np.random.choice(len(embeddings), min(10, len(embeddings)), replace=False)
        retrieval_scores = []
        
        for idx in random_indices:
            query_embedding = embeddings[idx]
            similarities = cosine_similarity([query_embedding], embeddings)[0]
            top_k_indices = np.argsort(similarities)[-5:][::-1]  # Top 5
            retrieval_scores.append(1.0 if idx in top_k_indices else 0.0)
        
        retrieval_accuracy = np.mean(retrieval_scores) if retrieval_scores else 0.0
        
        return retrieval_accuracy, semantic_coherence
    
    def benchmark_embedding_method(self, documents: Dict[str, str], 
                                 embedding_config: EmbeddingConfig,
                                 chunk_config: ChunkConfig) -> BenchmarkResult:
        """Benchmark a specific embedding method and chunking strategy"""
        logger.info(f"Benchmarking {embedding_config.name} with {chunk_config.method} chunking")
        
        # Combine all documents and chunk them
        all_text = "\n\n".join(documents.values())
        chunks = self.chunker.chunk_text(all_text, chunk_config)
        
        # Filter out very small chunks
        chunks = [chunk for chunk in chunks if len(chunk) >= chunk_config.min_chunk_size]
        
        if not chunks:
            logger.warning("No valid chunks generated")
            return BenchmarkResult(
                embedding_method=embedding_config.name,
                chunking_method=chunk_config.method,
                chunk_size=chunk_config.size,
                num_chunks=0,
                embedding_time=0.0,
                memory_usage=0.0,
                embedding_dimension=0,
                avg_chunk_length=0.0
            )
        
        # Generate embeddings
        try:
            embeddings, embedding_time = self.get_embeddings(chunks, embedding_config)
            
            # Calculate metrics
            avg_chunk_length = np.mean([len(chunk) for chunk in chunks])
            memory_usage = embeddings.nbytes / (1024 * 1024)  # MB
            
            # Evaluate retrieval quality
            retrieval_accuracy, semantic_coherence = self.evaluate_retrieval_quality(embeddings, chunks)
            
            result = BenchmarkResult(
                embedding_method=embedding_config.name,
                chunking_method=chunk_config.method,
                chunk_size=chunk_config.size,
                num_chunks=len(chunks),
                embedding_time=embedding_time,
                memory_usage=memory_usage,
                embedding_dimension=embeddings.shape[1],
                avg_chunk_length=avg_chunk_length,
                retrieval_accuracy=retrieval_accuracy,
                semantic_coherence=semantic_coherence
            )
            
            logger.info(f"Completed: {embedding_config.name} - {chunk_config.method}")
            return result
            
        except Exception as e:
            logger.error(f"Error benchmarking {embedding_config.name}: {str(e)}")
            return BenchmarkResult(
                embedding_method=embedding_config.name,
                chunking_method=chunk_config.method,
                chunk_size=chunk_config.size,
                num_chunks=len(chunks),
                embedding_time=0.0,
                memory_usage=0.0,
                embedding_dimension=0,
                avg_chunk_length=0.0
            )
    
    def run_comprehensive_benchmark(self) -> pd.DataFrame:
        """Run comprehensive benchmark across all configurations"""
        logger.info("Starting comprehensive embedding benchmark")
        
        # Load documents
        documents = self.doc_processor.load_documents()
        if not documents:
            logger.error("No documents found in cache folder")
            return pd.DataFrame()
        
        logger.info(f"Loaded {len(documents)} documents")
        
        # Define chunking configurations
        chunk_configs = [
            ChunkConfig(method='fixed_size', size=256, overlap=25),
            ChunkConfig(method='fixed_size', size=512, overlap=50),
            ChunkConfig(method='fixed_size', size=1024, overlap=100),
            ChunkConfig(method='sentence', size=512),
            ChunkConfig(method='sentence', size=1024),
            ChunkConfig(method='paragraph', size=1024),
            ChunkConfig(method='semantic', size=512),
        ]
        
        results = []
        total_combinations = len(self.embedding_models) * len(chunk_configs)
        current_combination = 0
        
        for embedding_name, embedding_config in self.embedding_models.items():
            for chunk_config in chunk_configs:
                current_combination += 1
                logger.info(f"Progress: {current_combination}/{total_combinations}")
                
                result = self.benchmark_embedding_method(
                    documents, embedding_config, chunk_config
                )
                results.append(asdict(result))
        
        # Create DataFrame and save results
        df = pd.DataFrame(results)
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = f"embedding_benchmark_results_{timestamp}.csv"
        df.to_csv(results_file, index=False)
        logger.info(f"Results saved to {results_file}")
        
        # Save detailed JSON results
        json_file = f"embedding_benchmark_results_{timestamp}.json"
        with open(json_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        return df
    
    def analyze_results(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze benchmark results and provide recommendations"""
        if df.empty:
            return {}
        
        analysis = {}
        
        # Best overall performance (balanced metrics)
        df['composite_score'] = (
            df['retrieval_accuracy'] * 0.4 +
            df['semantic_coherence'] * 0.3 +
            (1 / (df['embedding_time'] + 1)) * 0.2 +  # Faster is better
            (1 / (df['memory_usage'] + 1)) * 0.1   # Less memory is better
        )
        
        best_overall = df.loc[df['composite_score'].idxmax()]
        analysis['best_overall'] = {
            'embedding_method': best_overall['embedding_method'],
            'chunking_method': best_overall['chunking_method'],
            'chunk_size': best_overall['chunk_size'],
            'composite_score': best_overall['composite_score']
        }
        
        # Best for speed
        best_speed = df.loc[df['embedding_time'].idxmin()]
        analysis['fastest'] = {
            'embedding_method': best_speed['embedding_method'],
            'chunking_method': best_speed['chunking_method'],
            'embedding_time': best_speed['embedding_time']
        }
        
        # Best for retrieval accuracy
        best_accuracy = df.loc[df['retrieval_accuracy'].idxmax()]
        analysis['best_accuracy'] = {
            'embedding_method': best_accuracy['embedding_method'],
            'chunking_method': best_accuracy['chunking_method'],
            'retrieval_accuracy': best_accuracy['retrieval_accuracy']
        }
        
        # Memory efficiency
        best_memory = df.loc[df['memory_usage'].idxmin()]
        analysis['most_memory_efficient'] = {
            'embedding_method': best_memory['embedding_method'],
            'chunking_method': best_memory['chunking_method'],
            'memory_usage': best_memory['memory_usage']
        }
        
        return analysis

def main():
    """Main function to run the embedding benchmark"""
    print("🚀 Starting Embedding Benchmark for RAG System")
    print("=" * 60)
    
    # Initialize benchmark
    benchmark = EmbeddingBenchmark(cache_folder="cache")
    
    # Run comprehensive benchmark
    results_df = benchmark.run_comprehensive_benchmark()
    
    if not results_df.empty:
        print("\n📊 Benchmark Results Summary:")
        print("=" * 60)
        print(results_df.groupby(['embedding_method', 'chunking_method']).agg({
            'embedding_time': 'mean',
            'memory_usage': 'mean',
            'retrieval_accuracy': 'mean',
            'semantic_coherence': 'mean'
        }).round(4))
        
        # Analyze results
        analysis = benchmark.analyze_results(results_df)
        
        print("\n🏆 Recommendations:")
        print("=" * 60)
        for category, recommendation in analysis.items():
            print(f"{category.replace('_', ' ').title()}:")
            for key, value in recommendation.items():
                print(f"  {key}: {value}")
            print()
        
        print("✅ Benchmark completed successfully!")
        print(f"📁 Detailed results saved to CSV and JSON files")
    else:
        print("❌ No results generated. Please check your documents and try again.")

if __name__ == "__main__":
    main()
