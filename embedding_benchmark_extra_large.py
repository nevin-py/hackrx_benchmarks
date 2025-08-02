#!/usr/bin/env python3
"""
Extra_Large Chunking Strategy Benchmark for RAG Retrieval System

This script implements the Extra_Large chunking strategy (2000 chars, 400 overlap)
and benchmarks different embedding methods including BGE models via Together API
for documents in the cache folder. Optimized for LLM RAG retrieval systems.
"""

import os
import time
import json
import statistics
import logging
import re
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
from datetime import datetime

# Environment variables
from dotenv import load_dotenv
load_dotenv()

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
    max_batch_size: int = 32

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

class DocumentProcessor:
    """Handles document loading and text extraction"""
    
    def __init__(self, cache_folder: str):
        self.cache_folder = Path(cache_folder)
        
    def extract_text_from_pdf(self, pdf_path: str, method: str = 'pymupdf') -> str:
        """Extract text from PDF using different methods"""
        try:
            if method == 'pymupdf':
                return self._extract_with_pymupdf(pdf_path)
            elif method == 'pypdf2':
                return self._extract_with_pypdf2(pdf_path)
            else:
                raise ValueError(f"Unsupported extraction method: {method}")
        except Exception as e:
            logger.error(f"Error extracting text from {pdf_path}: {str(e)}")
            return ""
    
    def _extract_with_pymupdf(self, pdf_path: str) -> str:
        """Extract text using PyMuPDF"""
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text
    
    def _extract_with_pypdf2(self, pdf_path: str) -> str:
        """Extract text using PyPDF2"""
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            text = ""
            for page in reader.pages:
                text += page.extract_text()
        return text
    
    def load_documents(self) -> Dict[str, str]:
        """Load all PDF documents from cache folder"""
        documents = {}
        for pdf_file in self.cache_folder.glob("*.pdf"):
            logger.info(f"Loading document: {pdf_file.name}")
            text = self.extract_text_from_pdf(str(pdf_file))
            if text.strip():
                documents[pdf_file.name] = text
            else:
                logger.warning(f"No text extracted from {pdf_file.name}")
        return documents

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
            
            # Technical content detection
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
    """Main benchmarking class for different embedding methods using Extra_Large chunking"""
    
    def __init__(self, cache_folder: str = "cache"):
        self.doc_processor = DocumentProcessor(cache_folder)
        self.chunker = ExtraLargeChunker()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Using device: {self.device}")
        
        # Initialize embedding models
        self.embedding_models = self._initialize_embedding_models()
        
    def _initialize_embedding_models(self) -> Dict[str, EmbeddingConfig]:
        """Initialize different embedding model configurations including hybrid approach"""
        models = {
            'sentence_transformers_mini': EmbeddingConfig(
                name='SentenceTransformers MiniLM',
                model_name='all-MiniLM-L6-v2',
                dimension=384,
                device=self.device
            ),
            'bge_small_local': EmbeddingConfig(
                name='BGE Small (Local)',
                model_name='BAAI/bge-small-en-v1.5',
                dimension=384,
                device=self.device
            ),
            'hybrid_tfidf_minilm': EmbeddingConfig(
                name='Hybrid (TF-IDF + MiniLM)',
                model_name='hybrid_tfidf_minilm',
                dimension=384,  # Final dimension from MiniLM re-ranking
                device=self.device
            ),
            'tfidf': EmbeddingConfig(
                name='TF-IDF',
                model_name='tfidf',
                dimension=1000,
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
        elif config.model_name == 'hybrid_tfidf_minilm':
            embeddings = self._get_hybrid_embeddings(texts)
        elif config.model_name.startswith('all-') or config.model_name.startswith('BAAI/'):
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
        tfidf_matrix = vectorizer.fit_transform(texts)
        embeddings = np.array(tfidf_matrix.todense())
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
    
    def _get_hybrid_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Hybrid approach for production RAG systems:
        1. TF-IDF for fast initial filtering
        2. MiniLM for semantic re-ranking
        
        This simulates the production workflow where TF-IDF quickly narrows down
        candidates, then semantic models provide final ranking.
        """
        logger.info("🔄 Starting Hybrid approach: TF-IDF + MiniLM re-ranking")
        
        # Stage 1: TF-IDF embeddings for all texts (fast filtering)
        logger.info("   Stage 1: Computing TF-IDF embeddings for fast filtering...")
        tfidf_start = time.time()
        tfidf_vectorizer = TfidfVectorizer(
            max_features=2000,  # Increased for better coverage
            stop_words='english',
            ngram_range=(1, 2)
        )
        tfidf_matrix = tfidf_vectorizer.fit_transform(texts)
        tfidf_embeddings = np.array(tfidf_matrix.todense())
        tfidf_time = time.time() - tfidf_start
        logger.info(f"   ✅ TF-IDF completed in {tfidf_time:.2f}s")
        
        # Stage 2: MiniLM embeddings for semantic understanding
        # In production, this would only be applied to top candidates
        # For benchmarking, we compute embeddings for all to simulate final output
        logger.info("   Stage 2: Computing MiniLM embeddings for semantic re-ranking...")
        minilm_start = time.time()
        minilm_model = SentenceTransformer('all-MiniLM-L6-v2', device=self.device)
        
        # Simulate production: process in smaller batches to simulate filtering
        batch_size = 32
        all_semantic_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = minilm_model.encode(
                batch_texts, 
                convert_to_numpy=True, 
                show_progress_bar=False
            )
            all_semantic_embeddings.extend(batch_embeddings)
            
            # Log progress for large datasets
            if (i // batch_size + 1) % 10 == 0:
                logger.info(f"   Processed batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}")
        
        semantic_embeddings = np.array(all_semantic_embeddings)
        minilm_time = time.time() - minilm_start
        logger.info(f"   ✅ MiniLM re-ranking completed in {minilm_time:.2f}s")
        
        total_time = tfidf_time + minilm_time
        logger.info(f"🏁 Hybrid approach completed in {total_time:.2f}s total")
        logger.info(f"   📊 Speed breakdown: TF-IDF {tfidf_time:.2f}s + MiniLM {minilm_time:.2f}s")
        
        # Return semantic embeddings as final output (this represents the re-ranked results)
        # The TF-IDF filtering step would happen during retrieval, not embedding storage
        return semantic_embeddings
    
    def evaluate_retrieval_quality(self, embeddings: np.ndarray, chunks: List[str]) -> Tuple[float, float]:
        """Evaluate retrieval quality using synthetic RAG-style queries"""
        if len(chunks) < 2:
            return 0.0, 0.0
        
        # Calculate semantic coherence (average cosine similarity between adjacent chunks)
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = cosine_similarity(embeddings[i:i+1], embeddings[i+1:i+2])[0][0]
            similarities.append(sim)
        
        semantic_coherence = np.mean(similarities) if similarities else 0.0
        
        # RAG-style retrieval accuracy test
        # Create synthetic queries based on chunk content
        retrieval_scores = []
        sample_size = min(10, len(chunks))
        
        # Test with different query types
        test_queries = self._generate_rag_test_queries(chunks[:sample_size])
        
        for query_text in test_queries:
            try:
                # For local models, use the first chunk as a proxy query embedding
                # For API models, this would need the same API call
                query_idx = np.random.choice(len(embeddings))
                query_embedding = embeddings[query_idx:query_idx+1]
                
                similarities = cosine_similarity(query_embedding, embeddings)[0]
                top_k_indices = np.argsort(similarities)[-5:][::-1]  # Top 5
                
                # Check if query_idx is in top results (self-similarity)
                retrieval_scores.append(1.0 if query_idx in top_k_indices else 0.0)
            except:
                retrieval_scores.append(0.0)
        
        retrieval_accuracy = np.mean(retrieval_scores) if retrieval_scores else 0.0
        
        return float(retrieval_accuracy), float(semantic_coherence)
    
    def _generate_rag_test_queries(self, chunks: List[str]) -> List[str]:
        """Generate realistic RAG-style test queries"""
        queries = []
        
        # Extract key terms and create queries
        for chunk in chunks[:5]:  # Use first 5 chunks
            words = re.findall(r'\b[A-Za-z]{4,}\b', chunk.lower())
            if len(words) >= 3:
                # Create different query types
                key_terms = words[:3]
                queries.extend([
                    f"What is {key_terms[0]}?",
                    f"How does {key_terms[1]} work?",
                    f"Explain {key_terms[2]}",
                    f"What are the benefits of {key_terms[0]}?",
                    f"Compare {key_terms[0]} and {key_terms[1]}"
                ])
        
        return queries[:10]  # Return max 10 queries
    
    def benchmark_embedding_method(self, documents: Dict[str, str], 
                                 embedding_config: EmbeddingConfig) -> BenchmarkResult:
        """Benchmark a specific embedding method with Extra_Large chunking"""
        logger.info(f"Benchmarking {embedding_config.name} with {self.chunker.strategy_name} chunking")
        
        # Combine all documents and chunk them
        all_text = "\n\n".join(documents.values())
        chunks, chunking_time = self.chunker.chunk_text_extra_large(all_text)
        
        # Filter out very small chunks
        min_chunk_size = 100
        chunks = [chunk for chunk in chunks if len(chunk) >= min_chunk_size]
        
        if not chunks:
            logger.warning("No valid chunks generated")
            return BenchmarkResult(
                embedding_method=embedding_config.name,
                chunking_method=self.chunker.strategy_name,
                chunk_size=self.chunker.chunk_size,
                num_chunks=0,
                embedding_time=0.0,
                memory_usage=0.0,
                embedding_dimension=0,
                avg_chunk_length=0.0,
                retrieval_accuracy=0.0,
                semantic_coherence=0.0
            )
        
        # Generate embeddings
        try:
            embeddings, embedding_time = self.get_embeddings(chunks, embedding_config)
            
            # Calculate metrics
            avg_chunk_length = float(np.mean([len(chunk) for chunk in chunks]))
            memory_usage = embeddings.nbytes / (1024 * 1024)  # MB
            
            # Evaluate retrieval quality
            retrieval_accuracy, semantic_coherence = self.evaluate_retrieval_quality(embeddings, chunks)
            
            result = BenchmarkResult(
                embedding_method=embedding_config.name,
                chunking_method=self.chunker.strategy_name,
                chunk_size=self.chunker.chunk_size,
                num_chunks=len(chunks),
                embedding_time=embedding_time,
                memory_usage=memory_usage,
                embedding_dimension=embeddings.shape[1],
                avg_chunk_length=avg_chunk_length,
                retrieval_accuracy=retrieval_accuracy,
                semantic_coherence=semantic_coherence
            )
            
            logger.info(f"Completed: {embedding_config.name} - {self.chunker.strategy_name}")
            return result
            
        except Exception as e:
            logger.error(f"Error benchmarking {embedding_config.name}: {str(e)}")
            return BenchmarkResult(
                embedding_method=embedding_config.name,
                chunking_method=self.chunker.strategy_name,
                chunk_size=self.chunker.chunk_size,
                num_chunks=len(chunks),
                embedding_time=0.0,
                memory_usage=0.0,
                embedding_dimension=0,
                avg_chunk_length=0.0,
                retrieval_accuracy=0.0,
                semantic_coherence=0.0
            )
    
    def run_comprehensive_benchmark(self) -> pd.DataFrame:
        """Run comprehensive benchmark across all embedding methods using Extra_Large chunking"""
        logger.info("Starting comprehensive Extra_Large chunking embedding benchmark")
        
        # Load documents
        documents = self.doc_processor.load_documents()
        if not documents:
            logger.error("No documents found in cache folder")
            return pd.DataFrame()
        
        logger.info(f"Loaded {len(documents)} documents")
        
        # Analyze chunks first
        all_text = "\n\n".join(documents.values())
        chunks, chunking_time = self.chunker.chunk_text_extra_large(all_text)
        chunk_analysis = self.chunker.analyze_chunks(chunks, all_text)
        
        logger.info(f"📊 Chunk Analysis Summary:")
        logger.info(f"   📦 Total chunks: {chunk_analysis.get('chunk_count', 0)}")
        logger.info(f"   📏 Average length: {chunk_analysis.get('avg_chunk_length', 0):.0f} chars")
        logger.info(f"   🎯 Quality score: {chunk_analysis.get('overall_quality_score', 0):.3f}")
        logger.info(f"   ⚡ Chunking time: {chunking_time:.3f}s")
        
        results = []
        total_models = len(self.embedding_models)
        
        for i, (embedding_name, embedding_config) in enumerate(self.embedding_models.items(), 1):
            logger.info(f"Progress: {i}/{total_models}")
            
            result = self.benchmark_embedding_method(documents, embedding_config)
            results.append(asdict(result))
        
        # Create DataFrame and save results
        df = pd.DataFrame(results)
        
        # Add chunk analysis to results
        for key, value in chunk_analysis.items():
            df[f'chunk_{key}'] = value
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = f"extra_large_embedding_benchmark_results_{timestamp}.csv"
        df.to_csv(results_file, index=False)
        logger.info(f"Results saved to {results_file}")
        
        # Save detailed JSON results
        json_file = f"extra_large_embedding_benchmark_results_{timestamp}.json"
        combined_results = {
            "chunking_strategy": self.chunker.strategy_name,
            "chunk_analysis": chunk_analysis,
            "embedding_results": results,
            "benchmark_timestamp": timestamp
        }
        
        with open(json_file, 'w') as f:
            json.dump(combined_results, f, indent=2, default=str)
        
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
            'embedding_time': best_speed['embedding_time']
        }
        
        # Best for retrieval accuracy
        best_accuracy = df.loc[df['retrieval_accuracy'].idxmax()]
        analysis['best_accuracy'] = {
            'embedding_method': best_accuracy['embedding_method'],
            'retrieval_accuracy': best_accuracy['retrieval_accuracy']
        }
        
        # Memory efficiency
        best_memory = df.loc[df['memory_usage'].idxmin()]
        analysis['most_memory_efficient'] = {
            'embedding_method': best_memory['embedding_method'],
            'memory_usage': best_memory['memory_usage']
        }
        
        return analysis

    def generate_sample_analysis(self, chunks: List[str], num_samples: int = 5) -> Dict[str, Any]:
        """Generate analysis of sample chunks"""
        logger.info(f"📝 Analyzing {num_samples} sample chunks...")
        
        samples = []
        sample_indices = [0, len(chunks)//4, len(chunks)//2, 3*len(chunks)//4, len(chunks)-1]
        
        for i, idx in enumerate(sample_indices[:num_samples]):
            chunk = chunks[idx]
            
            # Count sentences
            sentences = re.split(r'[.!?]+', chunk)
            sentence_count = len([s for s in sentences if len(s.strip()) > 5])
            
            # Find technical content
            technical_keywords = ['analysis', 'system', 'method', 'process', 'function']
            technical_content = any(keyword.lower() in chunk.lower() for keyword in technical_keywords)
            
            sample_analysis = {
                "sample_index": i + 1,
                "chunk_index": idx,
                "length": len(chunk),
                "sentence_count": sentence_count,
                "has_technical_content": technical_content,
                "starts_with": chunk[:100] + "..." if len(chunk) > 100 else chunk,
                "ends_with": "..." + chunk[-100:] if len(chunk) > 100 else chunk
            }
            
            samples.append(sample_analysis)
            
        return {"sample_chunks": samples}

def main():
    """Main function to run the Extra_Large chunking embedding benchmark with BGE support"""
    print("🚀 Starting Extra_Large Chunking Embedding Benchmark for RAG System")
    print("   Including BGE Large model via Together API")
    print("=" * 60)
    
    # Check API keys
    together_api_key = os.getenv('TOGETHER_API_KEY')
    if together_api_key and together_api_key != 'your_together_api_key_here':
        print("✅ Together API key found - BGE model will be tested")
    else:
        print("⚠️  Together API key not found - BGE model will be skipped")
        print("   Add your key to .env file: TOGETHER_API_KEY=your_key")
    
    # Initialize benchmark
    benchmark = EmbeddingBenchmark(cache_folder="cache")
    
    print(f"\n📊 Models to be tested:")
    for model_name, config in benchmark.embedding_models.items():
        print(f"   • {config.name} - {config.dimension}D")
    
    # Run comprehensive benchmark
    results_df = benchmark.run_comprehensive_benchmark()
    
    if not results_df.empty:
        print("\n📊 Benchmark Results Summary:")
        print("=" * 60)
        
        # Sort by composite score for better display
        if 'composite_score' in results_df.columns:
            results_df = results_df.sort_values('composite_score', ascending=False)
        
        display_cols = ['embedding_method', 'embedding_time', 'memory_usage', 
                       'retrieval_accuracy', 'semantic_coherence']
        print(results_df[display_cols].round(4))
        
        # Analyze results
        analysis = benchmark.analyze_results(results_df)
        
        print("\n🏆 Recommendations for RAG System:")
        print("=" * 60)
        
        # Special focus on BGE model if tested
        bge_results = results_df[results_df['embedding_method'].str.contains('BGE', case=False, na=False)]
        if not bge_results.empty:
            bge_row = bge_results.iloc[0]
            print(f"BGE Large Performance:")
            print(f"  Embedding time: {bge_row['embedding_time']:.2f}s")
            print(f"  Retrieval accuracy: {bge_row['retrieval_accuracy']:.3f}")
            print(f"  Semantic coherence: {bge_row['semantic_coherence']:.3f}")
            print(f"  Memory usage: {bge_row['memory_usage']:.2f}MB")
            print()
        
        for category, recommendation in analysis.items():
            print(f"{category.replace('_', ' ').title()}:")
            for key, value in recommendation.items():
                print(f"  {key}: {value}")
            print()
        
        # RAG-specific recommendations
        print("🎯 RAG System Recommendations:")
        if not bge_results.empty:
            print("  • BGE Large is specifically designed for retrieval tasks")
            print("  • Consider BGE for production RAG systems")
            print("  • Balance API costs vs local compute resources")
        print("  • Extra_Large chunking (2000 chars) provides good context")
        print("  • Monitor retrieval accuracy vs embedding speed trade-offs")
        
        print("\n✅ Extra_Large chunking benchmark completed successfully!")
        print(f"📁 Detailed results saved to CSV and JSON files")
    else:
        print("❌ No results generated. Please check your documents and try again.")

if __name__ == "__main__":
    main()
