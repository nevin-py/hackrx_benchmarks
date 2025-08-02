#!/usr/bin/env python3
"""
Enhanced Ultra-Fast Document Processor with Complete Functionality
Combines async architecture with all features from the first program:
- Multiple file format support (PDF, DOCX, HTML, TXT)
- File caching system
- Advanced extraction methods
- Multiple chunking strategies
- Token-based chunking with embedding support
"""

import asyncio
import time
import os
import gc
import io
import mmap
import re
import json
from typing import List, Dict, Any, Tuple, Optional
import concurrent.futures
from tqdm import tqdm

# HTTP and file processing
import httpx
import fitz  # PyMuPDF
import docx
from bs4 import BeautifulSoup

# Tokenization and embeddings
import tiktoken
from sentence_transformers import SentenceTransformer

class EnhancedUltraFastProcessor:
    """
    Complete document processor with all functionality from first program
    Plus async optimizations from second program
    """
    
    def _init_(self, 
                 chunk_size: int = 1024,
                 overlap: int = 100,
                 model_name: str = "all-MiniLM-L6-v2"):
        """Initialize processor with complete functionality"""
        self.chunk_size = chunk_size
        self.overlap = min(overlap, chunk_size // 2)
        self.model_name = model_name
        
        # Initialize embedding model & tokenizer
        print(f"🤖 Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
        print(f"🚀 Enhanced Ultra-Fast Processor initialized")
        print(f"   📏 Chunk size: {chunk_size} tokens")
        print(f"   🔄 Overlap: {self.overlap} tokens")
        print(f"   🤖 Model: {model_name}")
    
    async def download_file(self, url: str, dest_folder: str = "downloads") -> str:
        """
        Complete download functionality with caching and file system storage
        Combines async streaming with file caching from first program
        """
        os.makedirs(dest_folder, exist_ok=True)
        
        # Smart filename extraction (from first program)
        filename = url.split("/")[-1].split("?")[0]
        if not filename or not any(filename.endswith(ext) for ext in ['.pdf', '.docx', '.html', '.htm', '.txt']):
            filename = "downloaded_file.pdf"
        
        local_filename = os.path.join(dest_folder, filename)
        
        print(f"⬇ Downloading: {url}")
        print(f"📁 Saving as: {filename}")
        
        # File caching system (from first program)
        if os.path.exists(local_filename):
            print(f"📋 File already exists, using cached version: {local_filename}")
            return local_filename
        
        # Async streaming download with progress tracking
        start_time = time.time()
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream('GET', url) as response:
                response.raise_for_status()
                total_size = int(response.headers.get('content-length', 0))
                
                # Use larger chunk size for faster download (64KB)
                chunk_size = 64 * 1024
                
                with open(local_filename, "wb") as f:
                    if total_size > 0:
                        with tqdm(total=total_size, unit='B', unit_scale=True, desc="Downloading") as pbar:
                            async for chunk in response.aiter_bytes(chunk_size):
                                if chunk:
                                    f.write(chunk)
                                    pbar.update(len(chunk))
                    else:
                        async for chunk in response.aiter_bytes(chunk_size):
                            if chunk:
                                f.write(chunk)
        
        download_time = time.time() - start_time
        file_size = os.path.getsize(local_filename)
        print(f"✅ Downloaded {file_size:,} bytes in {download_time:.2f}s ({file_size/download_time/1024/1024:.1f} MB/s)")
        
        return local_filename
    
    def extract_text(self, file_path: str) -> str:
        """
        Complete text extraction with multi-format support
        Exact functionality from first program
        """
        ext = os.path.splitext(file_path)[-1].lower()
        print(f"🔍 Extracting text from {ext}")
        
        if ext == ".pdf":
            return self.extract_pdf_text(file_path)
        elif ext == ".docx":
            return self.extract_docx_text(file_path)
        elif ext in [".html", ".htm"]:
            return self.extract_html_text(file_path)
        elif ext == ".txt":
            return self.extract_txt_text(file_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")
    
    def extract_pdf_text(self, file_path: str) -> str:
        """Ultra-optimized PDF text extraction with PyMuPDF (exact from first program)"""
        start_time = time.time()
        doc = fitz.open(file_path)
        total_pages = len(doc)
        print(f"📖 Extracting text from {total_pages} pages...")
        
        def extract_page_text_fast(page_num):
            """Extract text from a single page with optimized settings"""
            try:
                thread_doc = fitz.open(file_path)
                page = thread_doc[page_num]
                # Use optimized flags from first program
                text = page.get_text("text", flags=fitz.TEXTFLAGS_TEXT)
                thread_doc.close()
                return page_num, text
            except Exception as e:
                return page_num, ""
        
        # Parallel processing for PDFs with >3 pages
        if total_pages > 3:
            max_workers = min(8, os.cpu_count() or 4, total_pages)
            print(f"🚀 Using {max_workers} workers for parallel extraction...")
            
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [executor.submit(extract_page_text_fast, i) for i in range(total_pages)]
                page_texts = [None] * total_pages
                
                with tqdm(total=total_pages, desc="Extracting pages") as pbar:
                    for future in concurrent.futures.as_completed(futures):
                        page_num, page_text = future.result()
                        page_texts[page_num] = page_text
                        pbar.update(1)
            
            text = "\n".join([page_text for page_text in page_texts if page_text])
        else:
            # Sequential processing for small PDFs
            text_parts = []
            for page_num in tqdm(range(total_pages), desc="Extracting pages"):
                page = doc[page_num]
                page_text = page.get_text("text", flags=fitz.TEXTFLAGS_TEXT)
                if page_text:
                    text_parts.append(page_text)
            text = "\n".join(text_parts)
        
        doc.close()
        extraction_time = time.time() - start_time
        print(f"✅ Extracted {len(text):,} characters in {extraction_time:.2f}s ({len(text)/extraction_time/1000:.1f}k chars/sec)")
        return text
    
    def extract_docx_text(self, file_path: str) -> str:
        """Complete DOCX extraction with table support (exact from first program)"""
        start_time = time.time()
        print("📄 Extracting DOCX text...")
        
        doc = docx.Document(file_path)
        paragraphs = doc.paragraphs
        total_paras = len(paragraphs)
        
        if total_paras > 100:
            print(f"🚀 Processing {total_paras} paragraphs in parallel...")
            
            def extract_paragraph_text(para_batch):
                return [para.text for para in para_batch if para.text.strip()]
            
            batch_size = max(50, total_paras // 4)
            para_batches = [paragraphs[i:i + batch_size] for i in range(0, total_paras, batch_size)]
            
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                futures = [executor.submit(extract_paragraph_text, batch) for batch in para_batches]
                
                all_texts = []
                with tqdm(total=len(para_batches), desc="Processing batches") as pbar:
                    for future in concurrent.futures.as_completed(futures):
                        batch_texts = future.result()
                        all_texts.extend(batch_texts)
                        pbar.update(1)
            
            text = "\n".join(all_texts)
        else:
            paragraph_texts = [para.text for para in paragraphs if para.text.strip()]
            text = "\n".join(paragraph_texts)
        
        # Extract text from tables (from first program)
        if doc.tables:
            print(f"📊 Processing {len(doc.tables)} tables...")
            table_texts = []
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join([cell.text.strip() for cell in row.cells if cell.text.strip()])
                    if row_text:
                        table_texts.append(row_text)
            
            if table_texts:
                text += "\n\n" + "\n".join(table_texts)
        
        extraction_time = time.time() - start_time
        print(f"✅ Extracted {len(text):,} characters from {total_paras} paragraphs in {extraction_time:.2f}s")
        return text
    
    def extract_html_text(self, file_path: str) -> str:
        """Complete HTML extraction with tag cleanup (exact from first program)"""
        start_time = time.time()
        print("🌐 Extracting HTML text...")
        
        with open(file_path, "r", encoding="utf-8", buffering=8192*4) as f:
            html_content = f.read()
        
        # Use fastest available parser
        try:
            soup = BeautifulSoup(html_content, "lxml")
        except:
            try:
                soup = BeautifulSoup(html_content, "html5lib")
            except:
                soup = BeautifulSoup(html_content, "html.parser")
        
        # Remove unwanted elements (from first program)
        unwanted_tags = ["script", "style", "nav", "footer", "header", "aside", "noscript"]
        for tag_name in unwanted_tags:
            for tag in soup.find_all(tag_name):
                tag.decompose()
        
        text = soup.get_text(separator="\n", strip=True)
        
        # Fast cleanup of excessive whitespace
        text = re.sub(r'\n\s*\n', '\n\n', text)
        text = re.sub(r'[ \t]+', ' ', text)
        
        extraction_time = time.time() - start_time
        print(f"✅ Extracted {len(text):,} characters in {extraction_time:.2f}s")
        return text
    
    def extract_txt_text(self, file_path: str) -> str:
        """Memory-mapped TXT reading (exact from first program)"""
        start_time = time.time()
        print("📄 Extracting TXT text...")
        
        file_size = os.path.getsize(file_path)
        
        # Use memory mapping for large files (>10MB)
        if file_size > 10 * 1024 * 1024:
            print(f"🗺 Using memory mapping for large file ({file_size:,} bytes)...")
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mmapped_file:
                        text = mmapped_file.read().decode('utf-8')
            except:
                with open(file_path, "r", encoding="utf-8", buffering=1024*1024) as f:
                    text = f.read()
        else:
            with open(file_path, "r", encoding="utf-8", buffering=1024*1024) as f:
                text = f.read()
        
        extraction_time = time.time() - start_time
        print(f"✅ Extracted {len(text):,} characters in {extraction_time:.2f}s")
        return text
    
    def clean_text(self, text: str) -> str:
        """Memory-efficient text cleaning (exact from first program)"""
        if len(text) > 1_000_000:
            print("🧹 Cleaning large text with memory-efficient method...")
            chunk_size = 100_000
            cleaned_chunks = []
            
            for i in range(0, len(text), chunk_size):
                chunk = text[i:i + chunk_size]
                lines = chunk.splitlines()
                cleaned_chunk_lines = [line.strip() for line in lines if line.strip()]
                if cleaned_chunk_lines:
                    cleaned_chunks.append("\n".join(cleaned_chunk_lines))
            
            return "\n".join(cleaned_chunks)
        else:
            lines = text.splitlines()
            cleaned = [line.strip() for line in lines if line.strip()]
            return "\n".join(cleaned)
    
    def chunk_with_strategy(self, text: str, strategy: str = "sliding_window") -> List[Dict[str, Any]]:
        """
        Complete chunking with multiple strategies (exact from first program)
        
        Strategies:
        - 'sliding_window': Overlapping chunks (default)
        - 'semantic': Sentence boundary aware
        - 'fixed': Simple token-based splitting
        """
        if strategy == "semantic":
            return self.semantic_chunk_with_tokens(text)
        elif strategy == "fixed":
            return self.fixed_chunk_with_tokens(text)
        else:  # sliding_window (default)
            return self.sliding_window_chunk_with_tokens(text)
    
    def sliding_window_chunk_with_tokens(self, text: str) -> List[Dict[str, Any]]:
        """Sliding window chunking with tiktoken (exact from first program)"""
        start_time = time.time()
        tokens = self.tokenizer.encode(text)
        chunks = []
        start, idx = 0, 0
        
        total_tokens = len(tokens)
        print(f"🔧 Processing {total_tokens:,} tokens with sliding window...")
        
        with tqdm(desc="Creating chunks", unit="chunks") as pbar:
            while start < len(tokens):
                end = min(start + self.chunk_size, len(tokens))
                chunk_text = self.tokenizer.decode(tokens[start:end])
                chunks.append({
                    "chunk_index": idx,
                    "start_token": start,
                    "end_token": end,
                    "text": chunk_text,
                    "tokens": end - start,
                    "strategy": "sliding_window"
                })
                if end >= len(tokens):
                    break
                start = max(start + self.chunk_size - self.overlap, start + 1)
                idx += 1
                pbar.update(1)
        
        chunk_time = time.time() - start_time
        print(f"⚡ Created {len(chunks)} chunks in {chunk_time:.2f}s")
        return chunks
    
    def semantic_chunk_with_tokens(self, text: str) -> List[Dict[str, Any]]:
        """Semantic chunking with sentence boundaries (exact from first program)"""
        start_time = time.time()
        
        sentence_pattern = re.compile(r'(?<=[.!?])\s+')
        sentences = sentence_pattern.split(text)
        
        print(f"🔧 Processing {len(sentences):,} sentences with semantic chunking...")
        
        chunks = []
        current_chunk = []
        current_tokens = 0
        idx = 0
        
        sentence_token_counts = []
        with tqdm(desc="Pre-processing sentences", total=len(sentences)) as pbar:
            for sentence in sentences:
                token_count = len(self.tokenizer.encode(sentence))
                sentence_token_counts.append(token_count)
                pbar.update(1)
        
        with tqdm(desc="Creating semantic chunks", total=len(sentences)) as pbar:
            for i, sentence in enumerate(sentences):
                sentence_tokens = sentence_token_counts[i]
                
                if current_tokens + sentence_tokens <= self.chunk_size:
                    current_chunk.append(sentence)
                    current_tokens += sentence_tokens
                else:
                    if current_chunk:
                        chunk_text = " ".join(current_chunk)
                        token_ids = self.tokenizer.encode(chunk_text)
                        chunks.append({
                            "chunk_index": idx,
                            "start_token": 0,
                            "end_token": len(token_ids),
                            "text": chunk_text,
                            "tokens": len(token_ids),
                            "strategy": "semantic"
                        })
                        idx += 1
                    current_chunk = [sentence]
                    current_tokens = sentence_tokens
                pbar.update(1)
        
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            token_ids = self.tokenizer.encode(chunk_text)
            chunks.append({
                "chunk_index": idx,
                "start_token": 0,
                "end_token": len(token_ids),
                "text": chunk_text,
                "tokens": len(token_ids),
                "strategy": "semantic"
            })
        
        chunk_time = time.time() - start_time
        print(f"⚡ Created {len(chunks)} semantic chunks in {chunk_time:.2f}s")
        return chunks
    
    def fixed_chunk_with_tokens(self, text: str) -> List[Dict[str, Any]]:
        """Fixed chunking without overlap (exact from first program)"""
        start_time = time.time()
        tokens = self.tokenizer.encode(text)
        chunks = []
        start, idx = 0, 0
        
        total_tokens = len(tokens)
        expected_chunks = (total_tokens + self.chunk_size - 1) // self.chunk_size
        print(f"🔧 Processing {total_tokens:,} tokens with fixed chunking...")
        
        with tqdm(desc="Creating fixed chunks", total=expected_chunks) as pbar:
            while start < len(tokens):
                end = min(start + self.chunk_size, len(tokens))
                chunk_text = self.tokenizer.decode(tokens[start:end])
                chunks.append({
                    "chunk_index": idx,
                    "start_token": start,
                    "end_token": end,
                    "text": chunk_text,
                    "tokens": end - start,
                    "strategy": "fixed"
                })
                start = end
                idx += 1
                pbar.update(1)
        
        chunk_time = time.time() - start_time
        print(f"⚡ Created {len(chunks)} fixed chunks in {chunk_time:.2f}s")
        return chunks
    
    def embed_chunks(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Generate embeddings for chunks (exact from first program)"""
        print(f"🔍 Embedding {len(chunks)} chunks with model: {self.model_name}")
        
        start_time = time.time()
        texts = [chunk["text"] for chunk in chunks]
        
        batch_size = min(64, len(chunks))
        
        embeddings = self.model.encode(
            texts, 
            batch_size=batch_size, 
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        for i, chunk in enumerate(chunks):
            chunk["embedding"] = embeddings[i].tolist()
        
        embed_time = time.time() - start_time
        print(f"⚡ Generated {len(embeddings)} embeddings in {embed_time:.2f}s")
        print(f"📏 Embedding dimension: {len(embeddings[0])}")
        
        return chunks
    
    async def process_document_complete(self, url: str, chunking_strategy: str = "sliding_window") -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Complete processing pipeline with all functionality
        Combines first program's features with async optimizations
        """
        total_start_time = time.time()
        print(f"🚀 STARTING COMPLETE DOCUMENT PROCESSING")
        print("="*60)
        
        # Download with caching
        print("📥 STEP 1: Downloading document...")
        download_start = time.time()
        file_path = await self.download_file(url)
        download_time = time.time() - download_start
        print(f"⏱  STEP 1 COMPLETED in {download_time:.2f}s")
        print("-" * 40)
        
        # Extract text with multi-format support
        print("\n🔍 STEP 2: Extracting and cleaning text...")
        extract_start = time.time()
        raw_text = self.extract_text(file_path)
        text_extract_time = time.time() - extract_start
        
        print(f"📊 Raw text extracted: {len(raw_text):,} characters")
        
        # Clean text
        clean_start = time.time()
        cleaned = self.clean_text(raw_text)
        clean_time = time.time() - clean_start
        extract_time = time.time() - extract_start
        
        print(f"📄 Cleaned text length: {len(cleaned):,} chars")
        print(f"📊 Total tokens: {len(self.tokenizer.encode(cleaned)):,}")
        print(f"⏱  STEP 2 COMPLETED in {extract_time:.2f}s")
        print("-" * 40)
        
        # Chunk with selected strategy
        print(f"\n✂ STEP 3: Chunking with strategy: {chunking_strategy}")
        chunk_start = time.time()
        chunks = self.chunk_with_strategy(cleaned, strategy=chunking_strategy)
        chunk_time = time.time() - chunk_start
        
        print(f"✂ Created {len(chunks)} chunks")
        print(f"⏱  STEP 3 COMPLETED in {chunk_time:.2f}s")
        print("-" * 40)
        
        # Generate embeddings
        print(f"\n🤖 STEP 4: Generating embeddings...")
        embed_start = time.time()
        embedded_chunks = self.embed_chunks(chunks)
        embed_time = time.time() - embed_start
        print(f"⏱  STEP 4 COMPLETED in {embed_time:.2f}s")
        print("-" * 40)
        
        total_time = time.time() - total_start_time
        
        # Complete metadata
        metadata = {
            "total_processing_time": total_time,
            "download_time": download_time,
            "extraction_time": extract_time,
            "chunking_time": chunk_time,
            "embedding_time": embed_time,
            "text_length": len(cleaned),
            "total_chunks": len(chunks),
            "chunking_strategy": chunking_strategy,
            "chunk_config": f"{self.chunk_size}/{self.overlap}",
            "model_name": self.model_name,
            "file_path": file_path,
            "optimization_features": [
                "Multi-format support (PDF, DOCX, HTML, TXT)",
                "File caching system",
                "Parallel extraction",
                "Memory-mapped reading",
                "Multiple chunking strategies",
                "Token-based chunking",
                "Embedding generation",
                "Async download with progress tracking"
            ]
        }
        
        print(f"\n🎉 COMPLETE PROCESSING FINISHED in {total_time:.2f}s")
        print(f"📊 Final Results: {len(embedded_chunks)} chunks with embeddings")
        
        return embedded_chunks, metadata

# Test function with interactive options
async def complete_test():
    """Test the complete enhanced processor"""
    
    processor = EnhancedUltraFastProcessor(
        chunk_size=1024,
        overlap=100,
        model_name="all-MiniLM-L6-v2"
    )
    
    print("🚀 Enhanced Document Processing System")
    print("="*50)
    
    url = input("📥 Enter document URL (PDF, DOCX, HTML, TXT): ").strip()
    
    print("\n📝 Available chunking strategies:")
    print("1. sliding_window - Overlapping chunks (recommended for RAG)")
    print("2. semantic - Respects sentence boundaries")
    print("3. fixed - Simple non-overlapping chunks")
    
    strategy_choice = input("\n🎯 Choose strategy (1-3) or press Enter for default [1]: ").strip()
    
    strategy_map = {
        "1": "sliding_window",
        "2": "semantic", 
        "3": "fixed",
        "": "sliding_window"
    }
    
    chunking_strategy = strategy_map.get(strategy_choice, "sliding_window")
    print(f"✅ Selected: {chunking_strategy}")
    
    try:
        chunks, metadata = await processor.process_document_complete(url, chunking_strategy)
        
        print(f"\n📊 FINAL RESULTS:")
        print(f"   ⏱  Total Time: {metadata['total_processing_time']:.2f}s")
        print(f"   📥 Download: {metadata['download_time']:.2f}s")
        print(f"   🔍 Extract: {metadata['extraction_time']:.2f}s")
        print(f"   ✂  Chunk: {metadata['chunking_time']:.2f}s")
        print(f"   🤖 Embed: {metadata['embedding_time']:.2f}s")
        print(f"   📦 Total Chunks: {metadata['total_chunks']:,}")
        print(f"   🎯 Strategy: {metadata['chunking_strategy']}")
        print(f"   📁 Saved to: {metadata['file_path']}")
        
        # Show optimization features
        print(f"\n💡 FEATURES USED:")
        for feature in metadata['optimization_features']:
            print(f"   ⚡ {feature}")
        
        # Show sample chunks with embeddings
        print(f"\n📝 Sample Chunks with Embeddings:")
        for i, chunk in enumerate(chunks[:2]):
            preview = chunk['text'][:100].replace('\n', ' ')
            print(f"   {i+1}. {chunk['tokens']} tokens, embedding dim: {len(chunk['embedding'])}")
            print(f"      Preview: {preview}...")
        
        # Option to save results
        save_choice = input("\n💾 Save results to JSON file? (y/n): ").strip().lower()
        if save_choice == 'y':
            output_file = f"enhanced_chunks_{chunking_strategy}_{len(chunks)}.json"
            json_data = []
            for chunk in chunks:
                chunk_copy = chunk.copy()
                chunk_copy.pop('embedding', None)  # Remove embeddings for JSON
                json_data.append(chunk_copy)
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)
            print(f"💾 Saved chunk metadata to: {output_file}")
        
        return chunks, metadata
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return [], {}

if _name_ == "_main_":
    print("🚀 Enhanced Ultra-Fast Document Processor")
    print("Complete functionality: Multi-format + Async + Embeddings")
    print("-" * 60)
    
    asyncio.run(complete_test())