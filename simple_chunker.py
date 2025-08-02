#!/usr/bin/env python3
"""
Enhanced Autonomous Document Processor with Semantic Chunking
- Automatic semantic boundary detection
- Multi-level chunking strategies
- Intelligent content-aware splitting
- Zero user interaction required
"""

import asyncio
import time
from typing import List, Dict, Any, Tuple, Optional
import io
import os
import requests
import fitz  # PyMuPDF
import gc
import concurrent.futures
from tqdm import tqdm
import hashlib
from urllib.parse import urlparse, unquote
import sys
import re
import numpy as np
from collections import defaultdict
from sentence_transformers import SentenceTransformer

class SemanticAutonomousProcessor:
    """
    Enhanced processor with semantic chunking capabilities
    """
    
    def __init__(self):
        """Initialize with semantic analysis capabilities"""
        self.sentence_endings = ['. ', '! ', '? ', '.\n', '!\n', '?\n']
        self.chunk_size = None
        self.overlap = None
        self.processing_profile = None
        self.semantic_mode = None
        
        # Initialize BGE model for embeddings
        self.embedding_model = None
        self.model_name = "BAAI/bge-small-en-v1.5"  # Fast and efficient BGE model
        
        # Semantic indicators
        self.topic_indicators = [
            # Section headers
            r'^[A-Z][A-Z\s]{2,}$',  # ALL CAPS headers
            r'^\d+\.\s+[A-Z]',       # 1. Numbered sections
            r'^[IVX]+\.\s+[A-Z]',    # I. Roman numerals
            r'^Chapter\s+\d+',       # Chapter numbers
            r'^Section\s+\d+',       # Section numbers
            r'^Part\s+[IVX\d]+',     # Part numbers
            
            # Topic transitions
            r'In conclusion,?',
            r'Furthermore,?',
            r'However,?',
            r'Moreover,?',
            r'Nevertheless,?',
            r'On the other hand,?',
            r'In contrast,?',
            r'Additionally,?',
            r'Meanwhile,?',
            r'Subsequently,?',
        ]
        
        self.topic_patterns = [re.compile(pattern, re.IGNORECASE | re.MULTILINE) 
                              for pattern in self.topic_indicators]
        
        print("🧠 Semantic Autonomous Document Processor - AI-Powered Chunking")
    
    def analyze_document_characteristics(self, text: str) -> Dict[str, Any]:
        """Enhanced analysis including semantic characteristics"""
        text_length = len(text)
        
        # Basic metrics
        sentence_count = sum(text.count(ending) for ending in ['. ', '! ', '? '])
        paragraph_count = text.count('\n\n') + text.count('\n \n')
        line_count = text.count('\n')
        word_count = len(text.split())
        
        # Calculate averages
        avg_sentence_length = text_length / max(sentence_count, 1)
        avg_paragraph_length = text_length / max(paragraph_count, 1)
        avg_word_length = text_length / max(word_count, 1) if word_count > 0 else 0
        
        # Semantic analysis
        semantic_score = self.calculate_semantic_score(text)
        structure_indicators = self.detect_structure_indicators(text)
        topic_transitions = self.count_topic_transitions(text)
        
        # Document type detection
        doc_type = self.detect_document_type(text, structure_indicators)
        
        # Complexity assessment
        if avg_sentence_length > 200 and avg_paragraph_length > 1000:
            complexity = "high"
        elif avg_sentence_length > 100 and avg_paragraph_length > 500:
            complexity = "medium"
        else:
            complexity = "low"
        
        # Size categorization
        if text_length > 5_000_000:
            size_category = "very_large"
        elif text_length > 1_000_000:
            size_category = "large"
        elif text_length > 200_000:
            size_category = "medium"
        else:
            size_category = "small"
        
        analysis = {
            "text_length": text_length,
            "sentence_count": sentence_count,
            "paragraph_count": paragraph_count,
            "word_count": word_count,
            "avg_sentence_length": avg_sentence_length,
            "avg_paragraph_length": avg_paragraph_length,
            "avg_word_length": avg_word_length,
            "complexity": complexity,
            "size_category": size_category,
            "structure_score": min(paragraph_count / max(line_count, 1), 1.0),
            "semantic_score": semantic_score,
            "structure_indicators": structure_indicators,
            "topic_transitions": topic_transitions,
            "document_type": doc_type
        }
        
        return analysis
    
    def calculate_semantic_score(self, text: str) -> float:
        """Calculate semantic richness score"""
        # Count semantic indicators
        transition_words = len(re.findall(r'\b(however|furthermore|moreover|therefore|consequently|thus|hence|accordingly|nevertheless|nonetheless)\b', text, re.IGNORECASE))
        
        # Count topic markers
        topic_markers = sum(1 for pattern in self.topic_patterns if pattern.search(text))
        
        # Count lists and enumerations
        bullet_lists = text.count('•') + text.count('*') + text.count('-')
        numbered_lists = len(re.findall(r'^\s*\d+[\.\)]\s+', text, re.MULTILINE))
        
        # Calculate relative density
        word_count = len(text.split())
        if word_count == 0:
            return 0.0
        
        semantic_density = (transition_words + topic_markers + bullet_lists + numbered_lists) / word_count
        return min(semantic_density * 1000, 1.0)  # Normalize to 0-1
    
    def detect_structure_indicators(self, text: str) -> Dict[str, int]:
        """Detect various structural elements"""
        indicators = {
            "headers": 0,
            "sections": 0,
            "chapters": 0,
            "figures": 0,
            "tables": 0,
            "references": 0,
            "footnotes": 0
        }
        
        # Headers (various formats)
        indicators["headers"] = len(re.findall(r'^[A-Z][A-Z\s]{2,}$', text, re.MULTILINE))
        indicators["headers"] += len(re.findall(r'^\d+\.\s+[A-Z]', text, re.MULTILINE))
        
        # Sections and chapters
        indicators["sections"] = len(re.findall(r'\b[Ss]ection\s+\d+', text))
        indicators["chapters"] = len(re.findall(r'\b[Cc]hapter\s+\d+', text))
        
        # Figures and tables
        indicators["figures"] = len(re.findall(r'\b[Ff]igure\s+\d+', text))
        indicators["tables"] = len(re.findall(r'\b[Tt]able\s+\d+', text))
        
        # References and footnotes
        indicators["references"] = len(re.findall(r'\[\d+\]', text))
        indicators["footnotes"] = len(re.findall(r'\d+\.\s*[A-Z]', text))
        
        return indicators
    
    def count_topic_transitions(self, text: str) -> int:
        """Count topic transition indicators"""
        transitions = 0
        for pattern in self.topic_patterns:
            transitions += len(pattern.findall(text))
        return transitions
    
    def detect_document_type(self, text: str, structure_indicators: Dict[str, int]) -> str:
        """Detect document type for optimal chunking strategy"""
        # Academic paper indicators
        if (structure_indicators["references"] > 10 or 
            "abstract" in text.lower()[:500] or
            "introduction" in text.lower()[:1000]):
            return "academic"
        
        # Technical documentation
        elif (structure_indicators["sections"] > 5 or
              structure_indicators["figures"] > 3 or
              "api" in text.lower() or "documentation" in text.lower()):
            return "technical"
        
        # Legal document
        elif ("whereas" in text.lower() or
              "hereby" in text.lower() or
              structure_indicators["sections"] > 10):
            return "legal"
        
        # Book/narrative
        elif (structure_indicators["chapters"] > 0 or
              len(text) > 100000):
            return "book"
        
        # Article/blog
        else:
            return "article"
    
    def auto_select_optimal_parameters(self, analysis: Dict[str, Any]) -> Tuple[int, int, str, str]:
        """Select optimal parameters including semantic mode"""
        
        complexity = analysis["complexity"]
        size_category = analysis["size_category"]
        semantic_score = analysis["semantic_score"]
        doc_type = analysis["document_type"]
        structure_indicators = analysis["structure_indicators"]
        
        # Determine semantic chunking mode
        if semantic_score > 0.3 or sum(structure_indicators.values()) > 20:
            semantic_mode = "aggressive"  # Heavy semantic boundary detection
        elif semantic_score > 0.1 or sum(structure_indicators.values()) > 5:
            semantic_mode = "balanced"   # Mix of semantic and syntactic
        else:
            semantic_mode = "light"      # Minimal semantic, mostly syntactic
        
        # Base parameters by document type
        if doc_type == "academic":
            if size_category in ["very_large", "large"]:
                chunk_size, overlap = 1600, 250
                profile = "academic_large"
            else:
                chunk_size, overlap = 1400, 200
                profile = "academic_standard"
                
        elif doc_type == "technical":
            if size_category == "very_large":
                chunk_size, overlap = 1400, 200
                profile = "technical_large"
            else:
                chunk_size, overlap = 1200, 180
                profile = "technical_standard"
                
        elif doc_type == "legal":
            chunk_size, overlap = 1800, 300  # Larger chunks for legal context
            profile = "legal_document"
            
        elif doc_type == "book":
            if size_category in ["very_large", "large"]:
                chunk_size, overlap = 1200, 150
                profile = "book_large"
            else:
                chunk_size, overlap = 1000, 120
                profile = "book_standard"
                
        else:  # article
            chunk_size, overlap = 900, 120
            profile = "article_standard"
        
        # Adjust for semantic richness
        if semantic_mode == "aggressive":
            chunk_size = int(chunk_size * 1.2)  # Larger chunks for better context
            overlap = int(overlap * 1.3)
        elif semantic_mode == "light":
            chunk_size = int(chunk_size * 0.9)
            overlap = int(overlap * 0.8)
        
        # Final bounds
        chunk_size = max(600, min(chunk_size, 2000))
        overlap = max(50, min(overlap, chunk_size // 2))
        
        return int(chunk_size), int(overlap), profile, semantic_mode
    
    def find_semantic_boundaries(self, text: str, start_pos: int, end_pos: int, mode: str) -> int:
        """Find optimal semantic boundary within range"""
        search_text = text[start_pos:end_pos]
        
        if mode == "light":
            # Just use sentence boundaries
            for ending in self.sentence_endings:
                last_idx = search_text.rfind(ending)
                if last_idx > len(search_text) * 0.6:
                    return start_pos + last_idx + len(ending)
        
        elif mode == "balanced":
            # Look for paragraph breaks first, then sentences
            paragraph_break = search_text.rfind('\n\n')
            if paragraph_break > len(search_text) * 0.5:
                return start_pos + paragraph_break + 2
            
            # Fall back to sentence boundary
            for ending in self.sentence_endings:
                last_idx = search_text.rfind(ending)
                if last_idx > len(search_text) * 0.6:
                    return start_pos + last_idx + len(ending)
        
        elif mode == "aggressive":
            # Look for topic transitions, then structure, then paragraphs
            
            # Topic transition patterns
            for pattern in self.topic_patterns:
                matches = list(pattern.finditer(search_text))
                if matches:
                    # Take the last match in the acceptable range
                    for match in reversed(matches):
                        if match.start() > len(search_text) * 0.4:
                            return start_pos + match.start()
            
            # Section headers
            section_match = re.search(r'^\d+\.\s+[A-Z]', search_text, re.MULTILINE)
            if section_match and section_match.start() > len(search_text) * 0.4:
                return start_pos + section_match.start()
            
            # Paragraph breaks as fallback
            paragraph_break = search_text.rfind('\n\n')
            if paragraph_break > len(search_text) * 0.3:
                return start_pos + paragraph_break + 2
            
            # Sentence boundary as final fallback
            for ending in self.sentence_endings:
                last_idx = search_text.rfind(ending)
                if last_idx > len(search_text) * 0.5:
                    return start_pos + last_idx + len(ending)
        
        # If no good boundary found, use word boundary
        last_space = search_text.rfind(' ')
        if last_space > len(search_text) * 0.7:
            return start_pos + last_space
        
        return end_pos  # Give up and use hard boundary
    
    def chunk_text_semantic(self, text: str) -> List[str]:
        """Enhanced chunking with semantic boundary detection"""
        # Analyze document and select optimal parameters
        analysis = self.analyze_document_characteristics(text)
        chunk_size, overlap, profile, semantic_mode = self.auto_select_optimal_parameters(analysis)
        
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.processing_profile = profile
        self.semantic_mode = semantic_mode
        
        print(f"🧠 Auto-selected profile: {profile}")
        print(f"🎯 Semantic mode: {semantic_mode}")
        print(f"⚙️  Auto-configured: {chunk_size} chars, {overlap} overlap")
        print(f"📊 Document type: {analysis['document_type']} (semantic score: {analysis['semantic_score']:.3f})")
        
        start_time = time.time()
        chunks = []
        text_len = len(text)
        
        if text_len <= chunk_size:
            return [text.strip()] if text.strip() else []
        
        position = 0
        
        while position < text_len:
            target_end = min(position + chunk_size, text_len)
            
            # Find semantic boundary
            if target_end < text_len:
                # Define search window for boundary
                min_end = position + int(chunk_size * 0.6)  # Don't go below 60% of target
                max_end = min(position + int(chunk_size * 1.2), text_len)  # Don't exceed 120%
                
                if min_end < max_end:
                    optimal_end = self.find_semantic_boundaries(text, min_end, max_end, semantic_mode)
                    if optimal_end > min_end:
                        target_end = optimal_end
            
            # Extract chunk
            chunk = text[position:target_end].strip()
            
            # Quality check - ensure minimum viable chunk size
            if len(chunk) >= 100:  # Increased minimum for semantic coherence
                chunks.append(chunk)
            
            # Calculate next position with semantic-aware overlap
            if semantic_mode == "aggressive":
                # Try to find a good starting point for next chunk
                overlap_start = max(target_end - overlap, position + 50)
                
                # Look for paragraph start within overlap region
                search_region = text[overlap_start:target_end]
                paragraph_start = search_region.find('\n\n')
                if paragraph_start >= 0:
                    next_position = overlap_start + paragraph_start + 2
                else:
                    next_position = target_end - overlap
            else:
                next_position = target_end - overlap
            
            # Ensure progress
            min_advance = max(100, chunk_size // 10)
            if next_position <= position:
                next_position = position + min_advance
            elif next_position - position < min_advance:
                next_position = position + min_advance
            
            position = next_position
            
            # Progress reporting
            if len(chunks) % 500 == 0 and len(chunks) > 0:
                progress = min((position / text_len) * 100, 100)
                print(f"   Semantic chunking: {progress:.1f}% ({len(chunks):,} chunks)")
        
        chunking_time = time.time() - start_time
        
        # Calculate semantic quality metrics
        avg_chunk_size = sum(len(chunk) for chunk in chunks) / len(chunks) if chunks else 0
        size_variance = np.var([len(chunk) for chunk in chunks]) if chunks else 0
        
        print(f"🧠 Semantic chunking complete: {len(chunks):,} chunks in {chunking_time:.3f}s")
        print(f"📏 Chunk sizes: avg={int(avg_chunk_size)}, variance={int(size_variance)}")
        
        return chunks
    
    def load_embedding_model(self):
        """Load BGE embedding model"""
        if self.embedding_model is None:
            print(f"🔄 Loading BGE embedding model: {self.model_name}")
            try:
                self.embedding_model = SentenceTransformer(self.model_name)
                print(f"✅ BGE model loaded successfully")
            except Exception as e:
                print(f"❌ Failed to load BGE model: {e}")
                raise
    
    async def embed_chunks_async(self, chunks: List[str], batch_size: int = 32) -> List[np.ndarray]:
        """
        Asynchronously embed chunks using BGE model
        
        Args:
            chunks: List of text chunks to embed
            batch_size: Number of chunks to process in each batch
            
        Returns:
            List of embedding vectors
        """
        if not chunks:
            return []
        
        # Load model if not already loaded
        self.load_embedding_model()
        
        print(f"🔢 Generating embeddings for {len(chunks):,} chunks...")
        
        def embed_batch(batch_chunks: List[str]) -> List[np.ndarray]:
            """Embed a batch of chunks"""
            try:
                embeddings = self.embedding_model.encode(
                    batch_chunks,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                    normalize_embeddings=True  # L2 normalize for better similarity
                )
                return embeddings
            except Exception as e:
                print(f"❌ Embedding batch failed: {e}")
                return [np.zeros(384) for _ in batch_chunks]  # BGE-small has 384 dimensions
        
        start_time = time.time()
        all_embeddings = []
        
        # Process chunks in batches
        with tqdm(total=len(chunks), desc="Embedding", unit="chunks") as pbar:
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i + batch_size]
                
                # Run embedding in executor to avoid blocking
                loop = asyncio.get_event_loop()
                batch_embeddings = await loop.run_in_executor(
                    None, embed_batch, batch
                )
                
                all_embeddings.extend(batch_embeddings)
                pbar.update(len(batch))
                
                # Optional: Add small delay to prevent overloading
                if len(batch) == batch_size:
                    await asyncio.sleep(0.01)
        
        embedding_time = time.time() - start_time
        
        # Calculate embedding statistics
        if all_embeddings:
            embedding_dim = all_embeddings[0].shape[0] if len(all_embeddings[0].shape) > 0 else len(all_embeddings[0])
            avg_norm = np.mean([np.linalg.norm(emb) for emb in all_embeddings])
            
            print(f"🔢 Embedding complete: {len(all_embeddings):,} vectors in {embedding_time:.2f}s")
            print(f"📊 Dimensions: {embedding_dim}, Avg norm: {avg_norm:.3f}")
            print(f"⚡ Speed: {len(all_embeddings)/embedding_time:.1f} embeddings/sec")
        
        return all_embeddings
    
    def create_embedding_metadata(self, chunks: List[str], embeddings: List[np.ndarray]) -> Dict[str, Any]:
        """Create metadata for embeddings"""
        if not embeddings:
            return {}
        
        return {
            "model_name": self.model_name,
            "embedding_dim": embeddings[0].shape[0] if len(embeddings[0].shape) > 0 else len(embeddings[0]),
            "total_chunks": len(chunks),
            "total_embeddings": len(embeddings),
            "normalized": True,
            "chunk_sizes": [len(chunk) for chunk in chunks],
            "avg_chunk_size": sum(len(chunk) for chunk in chunks) / len(chunks) if chunks else 0,
            "processing_profile": self.processing_profile,
            "semantic_mode": self.semantic_mode
        }
    
    def save_embeddings_to_json(self, chunks: List[str], embeddings: List[np.ndarray], metadata: Dict[str, Any], filename: str = None) -> str:
        """
        Save chunks and embeddings to JSON file
        
        Args:
            chunks: List of text chunks
            embeddings: List of embedding vectors
            metadata: Processing metadata
            filename: Optional custom filename
            
        Returns:
            Filename of saved JSON file
        """
        import json
        
        if filename is None:
            timestamp = int(time.time())
            filename = f"semantic_chunks_with_embeddings_{timestamp}.json"
        
        print(f"💾 Saving {len(chunks):,} chunks with BGE embeddings to JSON...")
        
        # Convert numpy arrays to lists for JSON serialization
        embeddings_list = []
        for emb in embeddings:
            if hasattr(emb, 'tolist'):
                embeddings_list.append(emb.tolist())
            elif isinstance(emb, list):
                embeddings_list.append(emb)
            else:
                embeddings_list.append(list(emb))
        
        # Clean metadata to remove numpy arrays
        clean_metadata = {}
        for key, value in metadata.items():
            if key == 'embeddings':
                continue  # Skip the embeddings in metadata
            elif hasattr(value, 'tolist'):
                clean_metadata[key] = value.tolist()
            elif isinstance(value, (np.integer, np.floating)):
                clean_metadata[key] = value.item()
            else:
                clean_metadata[key] = value
        
        # Create comprehensive save data
        save_data = {
            "metadata": {
                "processing_info": clean_metadata,
                "embedding_model": self.model_name,
                "timestamp": timestamp,
                "total_chunks": len(chunks),
                "total_embeddings": len(embeddings),
                "embedding_dimensions": len(embeddings_list[0]) if embeddings_list else 0,
                "semantic_processing": {
                    "profile": self.processing_profile,
                    "mode": self.semantic_mode,
                    "chunk_size": self.chunk_size,
                    "overlap": self.overlap
                }
            },
            "chunks": [
                {
                    "index": i,
                    "text": chunk,
                    "length": len(chunk),
                    "word_count": len(chunk.split()),
                    "has_structure": '\n\n' in chunk,
                    "sentence_count": sum(chunk.count(end) for end in ['. ', '! ', '? ']),
                    "embedding": embeddings_list[i] if i < len(embeddings_list) else None
                }
                for i, chunk in enumerate(chunks)
            ]
        }
        
        # Calculate file size estimate using sample data
        sample_chunk = {
            "index": 0,
            "text": chunks[0] if chunks else "",
            "length": len(chunks[0]) if chunks else 0,
            "word_count": len(chunks[0].split()) if chunks else 0,
            "has_structure": '\n\n' in chunks[0] if chunks else False,
            "sentence_count": sum(chunks[0].count(end) for end in ['. ', '! ', '? ']) if chunks else 0,
            "embedding": embeddings_list[0] if embeddings_list else []
        }
        sample_size = len(json.dumps(sample_chunk, ensure_ascii=False))
        estimated_size_mb = (sample_size * len(chunks)) / (1024 * 1024)
        
        print(f"📊 Estimated file size: {estimated_size_mb:.1f} MB")
        
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, indent=2, ensure_ascii=False)
            
            actual_size_mb = os.path.getsize(filename) / (1024 * 1024)
            print(f"✅ Saved to: {filename}")
            print(f"📁 File size: {actual_size_mb:.1f} MB")
            print(f"📊 Contains: {len(chunks):,} chunks, {len(embeddings_list):,} embeddings")
            print(f"🔢 Embedding dims: {len(embeddings_list[0]) if embeddings_list else 0}")
            
            return filename
            
        except Exception as e:
            print(f"❌ Failed to save JSON: {e}")
            return ""

    # Include all the existing methods from the original class
    def detect_file_type(self, file_path: str) -> str:
        """Detect file type from path and content"""
        if file_path.startswith(('http://', 'https://')):
            return 'url'
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        ext = os.path.splitext(file_path)[-1].lower()
        if ext in ['.pdf']:
            return 'pdf'
        elif ext in ['.docx', '.doc']:
            return 'docx'
        elif ext in ['.html', '.htm']:
            return 'html'
        elif ext in ['.txt']:
            return 'txt'
        
        try:
            with open(file_path, 'rb') as f:
                header = f.read(16)
                
            if header.startswith(b'%PDF'):
                return 'pdf'
            elif header.startswith(b'PK\x03\x04'):
                return 'docx'
            elif header.startswith(b'<') or b'html' in header.lower():
                return 'html'
            else:
                return 'txt'
                
        except Exception:
            return 'txt'
    
    def download_document_smart(self, url: str) -> str:
        """Smart download with automatic configuration"""
        print(f"📥 Auto-downloading: {url}")
        
        downloads_dir = "auto_downloads"
        os.makedirs(downloads_dir, exist_ok=True)
        
        try:
            parsed_url = urlparse(url)
            filename = unquote(os.path.basename(parsed_url.path))
            if not filename or len(filename) > 100:
                url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
                filename = f"document_{url_hash}.pdf"
        except:
            filename = f"document_{int(time.time())}.pdf"
        
        local_path = os.path.join(downloads_dir, filename)
        
        if os.path.exists(local_path) and os.path.getsize(local_path) > 1024:
            print(f"📋 Using cached file: {filename}")
            return local_path
        
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            
            response = requests.get(url, headers=headers, timeout=120, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            temp_path = local_path + ".tmp"
            with open(temp_path, 'wb') as f:
                if total_size > 0:
                    with tqdm(total=total_size, unit='B', unit_scale=True, desc="Downloading") as pbar:
                        for chunk in response.iter_content(chunk_size=8192):
                            if chunk:
                                f.write(chunk)
                                pbar.update(len(chunk))
                else:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
            
            os.rename(temp_path, local_path)
            file_size = os.path.getsize(local_path)
            print(f"✅ Downloaded: {file_size:,} bytes")
            
            return local_path
            
        except Exception as e:
            print(f"❌ Download failed: {e}")
            raise
    
    def extract_text_auto(self, file_path: str, file_type: str) -> str:
        """Automatically extract text based on detected file type"""
        print(f"🔍 Auto-extracting text from {file_type.upper()} file...")
        
        if file_type == 'pdf':
            return self.extract_pdf_optimized(file_path)
        elif file_type == 'docx':
            return self.extract_docx_text(file_path)
        elif file_type == 'html':
            return self.extract_html_text(file_path)
        elif file_type == 'txt':
            return self.extract_txt_text(file_path)
        else:
            try:
                return self.extract_pdf_optimized(file_path)
            except:
                return self.extract_txt_text(file_path)
    
    def extract_pdf_optimized(self, file_path: str) -> str:
        """Optimized PDF extraction"""
        start_time = time.time()
        
        doc = fitz.open(file_path)
        total_pages = len(doc)
        
        if total_pages == 0:
            doc.close()
            raise ValueError("PDF has no pages")
        
        print(f"📖 Processing {total_pages} pages...")
        
        def extract_page_safe(page_num):
            try:
                thread_doc = fitz.open(file_path)
                page = thread_doc[page_num]
                text = page.get_text("text", flags=fitz.TEXTFLAGS_TEXT)
                thread_doc.close()
                return page_num, text if text and text.strip() else ""
            except:
                return page_num, ""
        
        if total_pages > 8:
            workers = min(6, os.cpu_count() or 4, max(2, total_pages // 10))
            
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(extract_page_safe, i) for i in range(total_pages)]
                
                page_texts = [None] * total_pages
                with tqdm(total=total_pages, desc="Extracting") as pbar:
                    for future in concurrent.futures.as_completed(futures):
                        try:
                            page_num, page_text = future.result(timeout=15)
                            page_texts[page_num] = page_text
                            pbar.update(1)
                        except:
                            pbar.update(1)
            
            text_parts = [text for text in page_texts if text]
        else:
            text_parts = []
            for page_num in range(total_pages):
                _, page_text = extract_page_safe(page_num)
                if page_text:
                    text_parts.append(page_text)
        
        doc.close()
        full_text = "\n".join(text_parts)
        
        extraction_time = time.time() - start_time
        print(f"✅ Extracted {len(full_text):,} characters in {extraction_time:.2f}s")
        
        return full_text
    
    def extract_txt_text(self, file_path: str) -> str:
        """Extract text from TXT files"""
        encodings = ['utf-8', 'utf-16', 'latin-1', 'cp1252']
        
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
        
        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
            return f.read()
    
    def extract_docx_text(self, file_path: str) -> str:
        """Extract text from DOCX files"""
        try:
            import docx
            doc = docx.Document(file_path)
            return "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
        except ImportError:
            raise Exception("python-docx not installed. Run: pip install python-docx")
    
    def extract_html_text(self, file_path: str) -> str:
        """Extract text from HTML files"""
        try:
            from bs4 import BeautifulSoup
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                soup = BeautifulSoup(f.read(), 'html.parser')
                return soup.get_text(separator="\n", strip=True)
        except ImportError:
            raise Exception("beautifulsoup4 not installed. Run: pip install beautifulsoup4")
    
    def clean_text_auto(self, text: str) -> str:
        """Automatic text cleaning"""
        if not text:
            return ""
        
        if len(text) < 500_000:
            lines = text.splitlines()
            return "\n".join([line.strip() for line in lines if line.strip()])
        
        chunk_size = 100_000
        cleaned_chunks = []
        
        for i in range(0, len(text), chunk_size):
            chunk = text[i:i + chunk_size]
            lines = chunk.splitlines()
            cleaned_lines = [line.strip() for line in lines if line.strip()]
            if cleaned_lines:
                cleaned_chunks.append("\n".join(cleaned_lines))
        
        return "\n".join(cleaned_chunks)
    
    async def process_autonomous(self, input_path: str) -> Tuple[List[str], Dict[str, Any]]:
        """Fully autonomous processing with semantic chunking"""
        total_start = time.time()
        
        print("🧠 SEMANTIC AUTONOMOUS DOCUMENT PROCESSING")
        print("=" * 55)
        print(f"📄 Input: {input_path}")
        
        try:
            # Auto-detect and handle input
            if input_path.startswith(('http://', 'https://')):
                print("\n🌐 Detected: URL input")
                file_path = self.download_document_smart(input_path)
                source_type = "url"
            else:
                print("\n📁 Detected: Local file input") 
                file_path = input_path
                source_type = "local"
            
            # Auto-detect file type
            file_type = self.detect_file_type(file_path)
            file_size = os.path.getsize(file_path)
            print(f"🔍 Auto-detected: {file_type.upper()} ({file_size:,} bytes)")
            
            # Auto-extract text
            extract_start = time.time()
            raw_text = self.extract_text_auto(file_path, file_type)
            extract_time = time.time() - extract_start
            
            # Auto-clean text
            clean_start = time.time()
            cleaned_text = self.clean_text_auto(raw_text)
            clean_time = time.time() - clean_start
            
            print(f"🧹 Auto-cleaned: {len(raw_text):,} → {len(cleaned_text):,} chars")
            
            del raw_text
            gc.collect()
            
            # Semantic chunking
            chunk_start = time.time()
            chunks = self.chunk_text_semantic(cleaned_text)
            chunk_time = time.time() - chunk_start
            
            # Generate embeddings asynchronously
            if chunks:
                print(f"\n🔢 Generating BGE embeddings...")
                embedding_start = time.time()
                embeddings = await self.embed_chunks_async(chunks)
                embedding_time = time.time() - embedding_start
            else:
                embeddings = []
                embedding_time = 0
            
            total_time = time.time() - total_start
            
            # Enhanced metrics
            chunk_sizes = [len(chunk) for chunk in chunks]
            avg_chunk_size = sum(chunk_sizes) / len(chunk_sizes) if chunks else 0
            
            # Create embedding metadata
            embedding_metadata = self.create_embedding_metadata(chunks, embeddings)
            
            metadata = {
                "source_type": source_type,
                "file_type": file_type,
                "file_path": file_path,
                "file_size": file_size,
                "processing_profile": self.processing_profile,
                "semantic_mode": self.semantic_mode,
                "auto_config": f"{self.chunk_size}/{self.overlap}",
                "total_processing_time": total_time,
                "extraction_time": extract_time,
                "cleaning_time": clean_time,
                "chunking_time": chunk_time,
                "embedding_time": embedding_time,
                "text_length": len(cleaned_text),
                "total_chunks": len(chunks),
                "avg_chunk_size": avg_chunk_size,
                "min_chunk_size": min(chunk_sizes) if chunks else 0,
                "max_chunk_size": max(chunk_sizes) if chunks else 0,
                "chunk_size_variance": np.var(chunk_sizes) if chunks else 0,
                "processing_rate": len(cleaned_text) / total_time if total_time > 0 else 0,
                "chunks_per_second": len(chunks) / chunk_time if chunk_time > 0 else 0,
                "embeddings": embeddings,
                "embedding_metadata": embedding_metadata
            }
            
            # Enhanced summary
            print(f"\n🎉 SEMANTIC PROCESSING WITH BGE EMBEDDINGS COMPLETE!")
            print(f"📊 INTELLIGENT CONFIGURATION:")
            print(f"   🧠 Profile: {self.processing_profile}")
            print(f"   🎯 Semantic: {self.semantic_mode} mode")
            print(f"   ⚙️  Config: {self.chunk_size} chars, {self.overlap} overlap")
            print(f"   📄 Input: {file_type.upper()} ({file_size:,} bytes)")
            print(f"   ✂️  Output: {len(chunks):,} chunks ({int(avg_chunk_size)} avg chars)")
            print(f"   🔢 Embeddings: {len(embeddings):,} vectors ({embedding_metadata.get('embedding_dim', 'unknown')}D)")
            print(f"   ⏱️  Time: {total_time:.2f}s (chunking: {chunk_time:.2f}s, embedding: {embedding_time:.2f}s)")
            print(f"   🚀 Efficiency: {metadata['chunks_per_second']:.1f} chunks/sec")
            print(f"   📏 Variance: {int(metadata['chunk_size_variance'])}")
            
            # Show sample chunks with semantic quality indicators
            print(f"\n📝 SEMANTIC CHUNKS WITH BGE EMBEDDINGS:")
            for i, chunk in enumerate(chunks[:2]):
                # Analyze chunk quality
                has_complete_sentences = any(ending in chunk for ending in self.sentence_endings)
                has_paragraph_structure = '\n\n' in chunk or chunk.count('\n') > 2
                starts_clean = chunk[0].isupper() if chunk else False
                
                quality_indicators = []
                if has_complete_sentences:
                    quality_indicators.append("✓sentences")
                if has_paragraph_structure:
                    quality_indicators.append("✓structure")
                if starts_clean:
                    quality_indicators.append("✓clean-start")
                
                preview = chunk[:120].replace('\n', ' ')
                quality_str = " ".join(quality_indicators) if quality_indicators else "basic"
                embedding_norm = np.linalg.norm(embeddings[i]) if i < len(embeddings) else 0
                print(f"   Chunk {i+1} ({len(chunk)} chars, {quality_str}, emb_norm: {embedding_norm:.3f}): {preview}...")
            
            if len(chunks) > 2:
                print(f"   ... and {len(chunks)-2:,} more semantic chunks with embeddings")
            
            print(f"\n✅ Ready for RAG, similarity search, or semantic analysis!")
            print(f"🔢 BGE embeddings enable high-quality semantic search")
            print("=" * 55)
            
            return chunks, metadata
            
        except Exception as e:
            print(f"❌ Semantic processing failed: {e}")
            import traceback
            traceback.print_exc()
            return [], {}

# Simple semantic function for direct use
async def process_document_semantic(input_path: str) -> Tuple[List[str], Dict[str, Any]]:
    """
    Simple semantic document processing function
    
    Args:
        input_path: URL or local file path
        
    Returns:
        Tuple of (semantic_chunks, metadata)
    """
    processor = SemanticAutonomousProcessor()
    return await processor.process_autonomous(input_path)

# Backward compatibility function
async def process_document(input_path: str) -> Tuple[List[str], Dict[str, Any]]:
    """Backward compatible function - now uses semantic processing"""
    return await process_document_semantic(input_path)

# Command line interface
def main():
    """Enhanced command line interface with semantic processing and BGE embeddings"""
    print("🧠 SEMANTIC AUTONOMOUS DOCUMENT PROCESSOR WITH BGE EMBEDDINGS")
    print("Intelligent chunking with semantic boundary detection + BGE embeddings!")
    print("=" * 75)
    
    if len(sys.argv) > 1:
        input_path = sys.argv[1]
        print(f"📄 Processing: {input_path}")
    else:
        input_path = input("📥 Enter URL or file path: ").strip()
        if not input_path:
            # Demo with Newton's Principia
            input_path = "https://hackrx.blob.core.windows.net/assets/principia_newton.pdf?sv=2023-01-03&st=2025-07-28T07%3A20%3A32Z&se=2026-07-29T07%3A20%3A00Z&sr=b&sp=r&sig=V5I1QYyigoxeUMbnUKsdEaST99F5%2FDfo7wpKg9XXF5w%3D"
            print("📝 Using Newton's Principia for semantic chunking + embedding demo")
    
    # Process with semantic awareness and embeddings
    async def run_semantic_processing():
        processor = SemanticAutonomousProcessor()
        chunks, metadata = await processor.process_autonomous(input_path)
        
        if chunks:
            embeddings = metadata.get('embeddings', [])
            embedding_metadata = metadata.get('embedding_metadata', {})
            
            print(f"\n🧠 FINAL RESULTS:")
            print(f"   📄 Document Type: {metadata.get('processing_profile', 'unknown')}")
            print(f"   🎯 Semantic Mode: {metadata.get('semantic_mode', 'unknown')}")
            print(f"   ✂️  Total Chunks: {len(chunks):,}")
            print(f"   🔢 BGE Embeddings: {len(embeddings):,} vectors")
            print(f"   📏 Embedding Dims: {embedding_metadata.get('embedding_dim', 'unknown')}")
            print(f"   ⏱️  Total Time: {metadata.get('total_processing_time', 0):.2f}s")
            print(f"   🚀 Processing Rate: {int(metadata.get('processing_rate', 0)):,} chars/sec")
            
            if embeddings:
                # Show embedding quality metrics
                avg_norm = np.mean([np.linalg.norm(emb) for emb in embeddings[:100]])  # Sample first 100
                print(f"   📊 Avg Embedding Norm: {avg_norm:.3f}")
                
                # Optional: Test similarity between first two chunks
                if len(embeddings) >= 2:
                    similarity = np.dot(embeddings[0], embeddings[1])
                    print(f"   🔗 Chunk 1-2 Similarity: {similarity:.3f}")
            
            # Ask user if they want to save embeddings to JSON
            save_json = input(f"\n💾 Save {len(chunks):,} chunks with BGE embeddings to JSON? (y/n): ").strip().lower()
            if save_json == 'y':
                saved_file = processor.save_embeddings_to_json(chunks, embeddings, metadata)
                if saved_file:
                    print(f"🎉 Successfully saved chunks and embeddings!")
            
            print(f"\n✅ Processing completed successfully!")
            print(f"🔢 Chunks are ready for RAG, semantic search, or similarity analysis")
            print(f"🧠 BGE embeddings provide high-quality semantic representations")
            return chunks, metadata
        else:
            print("❌ Processing failed")
            return [], {}
    
    # Run the semantic processing with embeddings
    return asyncio.run(run_semantic_processing())

if __name__ == "__main__":

    main()