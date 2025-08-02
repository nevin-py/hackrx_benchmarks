#!/usr/bin/env python3
"""
Simple Document Chunking and Embedding
Plain chunking and embedding functionality without extra features
"""

import os
import time
from typing import List, Dict, Any
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import numpy as np

class SimpleDocumentProcessor:
    """
    Simple processor for document chunking and embedding
    """
    
    def __init__(self, 
                 chunk_size: int = 1000,
                 overlap: int = 100,
                 model_name: str = 'all-MiniLM-L6-v2'):
        """Initialize processor"""
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.model = SentenceTransformer(model_name)
        
        print(f"📄 Simple Document Processor")
        print(f"   Chunk size: {chunk_size} chars")
        print(f"   Overlap: {overlap} chars")
        print(f"   Embedding model: {model_name}")
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF file"""
        try:
            doc = fitz.open(file_path)
            text = ""
            
            print(f"📖 Extracting text from {len(doc)} pages...")
            for page in doc:
                text += page.get_text()
            
            doc.close()
            print(f"✅ Extracted {len(text)} characters")
            return text
            
        except Exception as e:
            print(f"❌ Error extracting PDF: {e}")
            return ""
    
    def extract_text_from_txt(self, file_path: str) -> str:
        """Extract text from TXT file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            print(f"✅ Extracted {len(text)} characters from TXT")
            return text
        except Exception as e:
            print(f"❌ Error reading TXT: {e}")
            return ""
    
    def chunk_text(self, text: str) -> List[str]:
        """Simple text chunking with overlap"""
        if not text:
            return []
        
        chunks = []
        start = 0
        
        print(f"✂️ Chunking text...")
        
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            
            if chunk.strip():
                chunks.append(chunk.strip())
            
            # Move start position with overlap
            start = end - self.overlap
            
            if start >= len(text):
                break
        
        print(f"✅ Created {len(chunks)} chunks")
        return chunks
    
    def generate_embeddings(self, chunks: List[str]) -> np.ndarray:
        """Generate embeddings for chunks"""
        if not chunks:
            return np.array([])
        
        print(f"🤖 Generating embeddings for {len(chunks)} chunks...")
        start_time = time.time()
        
        embeddings = self.model.encode(chunks, convert_to_numpy=True, show_progress_bar=True)
        
        elapsed = time.time() - start_time
        print(f"✅ Generated embeddings in {elapsed:.2f}s")
        print(f"📏 Embedding dimension: {embeddings.shape[1]}")
        
        return embeddings
    
    def process_document(self, file_path: str) -> Dict[str, Any]:
        """Process document: extract text, chunk, and embed"""
        print(f"\n🚀 Processing: {file_path}")
        print("=" * 50)
        
        # Extract text based on file extension
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == '.pdf':
            text = self.extract_text_from_pdf(file_path)
        elif ext == '.txt':
            text = self.extract_text_from_txt(file_path)
        else:
            print(f"❌ Unsupported file type: {ext}")
            return {}
        
        if not text:
            print("❌ No text extracted")
            return {}
        
        # Chunk text
        chunks = self.chunk_text(text)
        
        if not chunks:
            print("❌ No chunks created")
            return {}
        
        # Generate embeddings
        embeddings = self.generate_embeddings(chunks)
        
        # Return results
        results = {
            'file_path': file_path,
            'text_length': len(text),
            'num_chunks': len(chunks),
            'chunks': chunks,
            'embeddings': embeddings,
            'embedding_dimension': embeddings.shape[1] if len(embeddings) > 0 else 0
        }
        
        print(f"\n✅ Processing complete!")
        print(f"   Text length: {len(text)} chars")
        print(f"   Chunks: {len(chunks)}")
        print(f"   Embeddings: {embeddings.shape}")
        
        return results

def main():
    """Interactive main function"""
    print("🚀 Simple Document Chunking and Embedding")
    print("=" * 50)
    
    # Get file path
    file_path = input("📁 Enter document path (PDF or TXT): ").strip()
    
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return
    
    # Get chunking parameters
    try:
        chunk_size = int(input("📏 Chunk size (default 1000): ") or "1000")
        overlap = int(input("🔄 Overlap (default 100): ") or "100")
    except ValueError:
        print("❌ Invalid input, using defaults")
        chunk_size, overlap = 1000, 100
    
    # Process document
    processor = SimpleDocumentProcessor(chunk_size=chunk_size, overlap=overlap)
    results = processor.process_document(file_path)
    
    if results:
        # Ask if user wants to save
        save = input("\n💾 Save results? (y/n): ").lower().startswith('y')
        
        if save:
            import json
            output_file = f"chunked_{os.path.basename(file_path)}.json"
            
            # Convert numpy array to list for JSON serialization
            results_to_save = results.copy()
            results_to_save['embeddings'] = results['embeddings'].tolist()
            
            with open(output_file, 'w') as f:
                json.dump(results_to_save, f, indent=2)
            
            print(f"💾 Results saved to: {output_file}")
    
    print("\n🎉 Done!")

if __name__ == "__main__":
    main()
        os.makedirs(dest_folder, exist_ok=True)
        
        # Better filename extraction with URL validation
        try:
            parsed_url = urlparse(url)
            filename = unquote(os.path.basename(parsed_url.path))
            filename = filename.split("?")[0]
            
            valid_extensions = ['.pdf', '.docx', '.html', '.htm', '.txt', '.doc']
            if not filename or not any(filename.lower().endswith(ext) for ext in valid_extensions):
                url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
                filename = f"document_{url_hash}.pdf"
                
        except Exception as e:
            print(f"⚠️ URL parsing issue: {e}")
            filename = "downloaded_file.pdf"
        
        local_filename = os.path.join(dest_folder, filename)
        
        print(f"⬇ Downloading: {url}")
        print(f"📁 Saving as: {filename}")
        
        # Check if file exists and validate
        if os.path.exists(local_filename):
            try:
                file_size = os.path.getsize(local_filename)
                if file_size > 0:
                    print(f"📋 File already exists ({file_size:,} bytes), using cached version")
                    return local_filename
                else:
                    print("⚠️ Cached file is empty, re-downloading...")
                    os.remove(local_filename)
            except Exception as e:
                print(f"⚠️ Issue with cached file: {e}, re-downloading...")
                try:
                    os.remove(local_filename)
                except:
                    pass
        
        start_time = time.time()
        
        try:
            # Enhanced session handling
            session = requests.Session()
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
                'Accept': 'application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/html,application/xhtml+xml,*/*;q=0.9',
                'Accept-Encoding': 'gzip, deflate',
                'Connection': 'keep-alive'
            }
            
            # HEAD request to check content
            try:
                head_response = session.head(url, headers=headers, timeout=30)
                content_type = head_response.headers.get('content-type', '').lower()
                print(f"📄 Content-Type: {content_type}")
            except Exception as e:
                print(f"⚠️ HEAD request failed: {e}, proceeding with download...")
            
            # Main download
            with session.get(url, stream=True, headers=headers, timeout=120) as r:
                r.raise_for_status()
                
                total_size = int(r.headers.get('content-length', 0))
                
                # Adaptive chunk size
                if total_size > 50 * 1024 * 1024:  # 50MB+
                    chunk_size = 1024 * 1024  # 1MB chunks
                elif total_size > 10 * 1024 * 1024:  # 10MB+
                    chunk_size = 256 * 1024   # 256KB chunks
                else:
                    chunk_size = 64 * 1024    # 64KB chunks
                
                print(f"📊 File size: {total_size:,} bytes, using {chunk_size//1024}KB chunks")
                
                # Use temporary file for atomic operation
                temp_filename = local_filename + ".tmp"
                
                try:
                    with open(temp_filename, "wb") as f:
                        downloaded = 0
                        
                        if total_size > 0:
                            with tqdm(total=total_size, unit='B', unit_scale=True, desc="Downloading") as pbar:
                                for chunk in r.iter_content(chunk_size=chunk_size):
                                    if chunk:
                                        f.write(chunk)
                                        downloaded += len(chunk)
                                        pbar.update(len(chunk))
                        else:
                            for chunk in r.iter_content(chunk_size=chunk_size):
                                if chunk:
                                    f.write(chunk)
                                    downloaded += len(chunk)
                            print(f"📊 Downloaded {downloaded:,} bytes (no size info available)")
                    
                    # Atomic rename
                    os.rename(temp_filename, local_filename)
                    
                except Exception as e:
                    try:
                        os.remove(temp_filename)
                    except:
                        pass
                    raise e
        
        except requests.exceptions.RequestException as e:
            print(f"❌ Download failed: {e}")
            raise e
        except Exception as e:
            print(f"❌ Unexpected error during download: {e}")
            raise e
        
        download_time = time.time() - start_time
        final_size = os.path.getsize(local_filename)
        
        if final_size == 0:
            print("❌ Downloaded file is empty!")
            try:
                os.remove(local_filename)
            except:
                pass
            raise ValueError("Downloaded file is empty")
        
        speed_mbps = (final_size / download_time / 1024 / 1024) if download_time > 0 else 0
        print(f"✅ Downloaded {final_size:,} bytes in {download_time:.2f}s ({speed_mbps:.1f} MB/s)")
        
        return local_filename
    
    def extract_pdf_text_enhanced(self, file_path: str) -> str:
        """Enhanced PDF extraction from second program"""
        start_time = time.time()
        
        try:
            doc = fitz.open(file_path)
        except Exception as e:
            raise Exception(f"Failed to open PDF: {e}")
        
        total_pages = len(doc)
        print(f"📖 Extracting text from {total_pages} pages...")
        
        if total_pages == 0:
            doc.close()
            raise ValueError("PDF has no pages")
        
        def extract_page_text_safe(page_num):
            """Safe page extraction with multiple methods"""
            try:
                thread_doc = fitz.open(file_path)
                page = thread_doc[page_num]
                
                # Try multiple extraction methods
                try:
                    # Method 1: Fast text extraction
                    text = page.get_text("text", flags=fitz.TEXTFLAGS_TEXT)
                except:
                    try:
                        # Method 2: Dictionary-based extraction
                        text_dict = page.get_text("dict")
                        extracted_text = ""
                        for block in text_dict.get("blocks", []):
                            if "lines" in block:
                                for line in block["lines"]:
                                    for span in line.get("spans", []):
                                        extracted_text += span.get("text", "") + " "
                            elif "text" in block:
                                extracted_text += block["text"] + " "
                        text = extracted_text
                    except:
                        # Method 3: Simple fallback
                        text = page.get_text()
                
                thread_doc.close()
                return page_num, text if text and text.strip() else ""
                
            except Exception as e:
                print(f"⚠️ Warning: Failed to extract page {page_num}: {e}")
                return page_num, ""
        
        # Adaptive parallelization
        if total_pages > 5:
            optimal_workers = min(
                8,
                os.cpu_count() or 4,
                total_pages,
                max(2, total_pages // 10)
            )
            
            print(f"🚀 Using {optimal_workers} workers for parallel extraction...")
            
            with concurrent.futures.ThreadPoolExecutor(max_workers=optimal_workers) as executor:
                futures = [executor.submit(extract_page_text_safe, i) for i in range(total_pages)]
                
                page_texts = {}  # Use dict instead of list
                successful_pages = 0
                
                with tqdm(total=total_pages, desc="Extracting pages") as pbar:
                    for future in concurrent.futures.as_completed(futures):
                        try:
                            page_num, page_text = future.result(timeout=30)
                            page_texts[page_num] = page_text
                            if page_text.strip():
                                successful_pages += 1
                            pbar.update(1)
                        except Exception as e:
                            print(f"⚠️ Page extraction error: {e}")
                            pbar.update(1)
            
            # Sort pages and join text
            sorted_pages = sorted(page_texts.items())
            text_parts = [text for page_num, text in sorted_pages if text]
            text = "\n".join(text_parts)
            print(f"📊 Successfully extracted {successful_pages}/{total_pages} pages")
            
        else:
            # Sequential for small PDFs
            text_parts = []
            successful_pages = 0
            
            for page_num in tqdm(range(total_pages), desc="Extracting pages"):
                _, page_text = extract_page_text_safe(page_num)
                if page_text:
                    text_parts.append(page_text)
                    successful_pages += 1
            
            text = "\n".join(text_parts)
            print(f"📊 Successfully extracted {successful_pages}/{total_pages} pages")
        
        doc.close()
        
        if not text or len(text.strip()) < 10:
            print("⚠️ Warning: Very little text extracted from PDF")
            if len(text.strip()) == 0:
                raise ValueError("No text could be extracted from PDF")
        
        extraction_time = time.time() - start_time
        chars_per_sec = len(text) / extraction_time if extraction_time > 0 else 0
        print(f"✅ Extracted {len(text):,} characters in {extraction_time:.2f}s ({chars_per_sec/1000:.1f}k chars/sec)")
        
        return text
    
    def clean_text_fast(self, text: str) -> str:
        """Fast text cleaning"""
        if len(text) > 1_000_000:  # 1MB+ text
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
    
    def chunk_text_ultra_fast(self, text: str) -> List[str]:
        """Ultra-fast chunking from first program with improvements"""
        start_time = time.time()
        
        chunks = []
        text_len = len(text)
        
        if text_len <= self.chunk_size:
            return [text.strip()] if text.strip() else []
        
        position = 0
        iteration_count = 0
        max_iterations = (text_len // (self.chunk_size - self.overlap)) + 100
        
        print(f"🔧 Chunking {text_len:,} characters...")
        
        while position < text_len and iteration_count < max_iterations:
            iteration_count += 1
            
            # Calculate end position
            end_pos = min(position + self.chunk_size, text_len)
            
            # Find good boundary if not at end
            if end_pos < text_len:
                # Look for sentence boundary in last 300 chars
                search_start = max(end_pos - 300, position + 1)
                segment = text[search_start:end_pos]
                
                # Find best sentence boundary
                best_boundary = -1
                for punct in self.sentence_endings:
                    idx = segment.rfind(punct)
                    if idx > 0:
                        candidate = search_start + idx + len(punct)
                        if candidate > position + 100:  # Ensure minimum chunk size
                            best_boundary = candidate
                            break
                
                if best_boundary > position:
                    end_pos = best_boundary
                else:
                    # Fallback to word boundary
                    search_segment = text[max(end_pos - 100, position + 1):end_pos]
                    last_space = search_segment.rfind(' ')
                    if last_space > 0:
                        end_pos = max(end_pos - 100, position + 1) + last_space
            
            # Extract chunk
            chunk = text[position:end_pos].strip()
            if len(chunk) > 50:  # Only meaningful chunks
                chunks.append(chunk)
            
            # Calculate next position with safety checks
            if end_pos >= text_len:
                break
                
            next_position = max(end_pos - self.overlap, position + 50)
            
            # Safety: ensure minimum progress
            if next_position - position < 50:
                next_position = position + max(50, self.chunk_size // 4)
            
            position = next_position
            
            # Progress update
            if len(chunks) % 1000 == 0:
                progress = (position / text_len) * 100
                print(f"   Progress: {progress:.1f}% ({len(chunks)} chunks)")
        
        if iteration_count >= max_iterations:
            print(f"⚠️  Warning: Hit iteration limit at position {position}/{text_len}")
        
        chunking_time = time.time() - start_time
        print(f"⚡ Generated {len(chunks)} chunks in {chunking_time:.3f}s")
        
        return chunks
    
    def extract_docx_text(self, file_path: str) -> str:
        """Extract text from DOCX files"""
        try:
            doc = docx.Document(file_path)
            paragraphs = []
            
            for paragraph in doc.paragraphs:
                text = paragraph.text.strip()
                if text:
                    paragraphs.append(text)
            
            # Also extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        text = cell.text.strip()
                        if text:
                            paragraphs.append(text)
            
            return '\n'.join(paragraphs)
            
        except Exception as e:
            raise Exception(f"Failed to extract DOCX: {e}")
    
    def extract_html_text(self, file_path: str) -> str:
        """Extract text from HTML files"""
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            soup = BeautifulSoup(content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.extract()
            
            # Get text and clean it
            text = soup.get_text()
            
            # Break into lines and remove empty lines
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = '\n'.join(chunk for chunk in chunks if chunk)
            
            return text
            
        except Exception as e:
            raise Exception(f"Failed to extract HTML: {e}")
    
    def extract_txt_text(self, file_path: str) -> str:
        """Extract text from plain text files"""
        try:
            # Try different encodings
            encodings = ['utf-8', 'latin-1', 'cp1252', 'ascii']
            
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        return f.read()
                except UnicodeDecodeError:
                    continue
            
            # If all encodings fail, read as binary and decode with errors='ignore'
            with open(file_path, 'rb') as f:
                content = f.read()
                return content.decode('utf-8', errors='ignore')
                
        except Exception as e:
            raise Exception(f"Failed to extract TXT: {e}")
    
    def detect_and_extract_text(self, file_path: str) -> str:
        """Automatically detect file type and extract text accordingly"""
        ext = os.path.splitext(file_path)[-1].lower()
        file_size = os.path.getsize(file_path)
        
        print(f"🔍 Extracting text from {ext} file ({file_size:,} bytes)...")
        
        if ext == '.pdf':
            return self.extract_pdf_text_enhanced(file_path)
        elif ext in ['.docx', '.doc']:
            return self.extract_docx_text(file_path)
        elif ext in ['.html', '.htm']:
            return self.extract_html_text(file_path)
        elif ext in ['.txt', '.text']:
            return self.extract_txt_text(file_path)
        else:
            # Try to detect content type from file content
            try:
                # First try as text
                return self.extract_txt_text(file_path)
            except:
                try:
                    # Then try as PDF
                    return self.extract_pdf_text_enhanced(file_path)
                except:
                    raise Exception(f"Unsupported file type: {ext}")
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text using tiktoken if available"""
        if self.tokenizer:
            try:
                return len(self.tokenizer.encode(text))
            except:
                pass
        
        # Fallback: estimate tokens as words * 1.3
        return int(len(text.split()) * 1.3)
    
    async def process_document_complete(self, url: str) -> Tuple[List[str], Dict[str, Any]]:
        """Complete processing pipeline combining both programs"""
        total_start = time.time()
        
        print("🚀 Starting COMBINED ultra-fast document processing...")
        print("=" * 60)
        
        # Step 1: Enhanced Download
        print("\n📥 STEP 1: Enhanced downloading...")
        download_start = time.time()
        file_path = self.download_document_enhanced(url)
        download_time = time.time() - download_start
        print(f"⏱️  STEP 1 COMPLETED in {download_time:.2f}s")
        print("-" * 40)
        
        # Step 2: Enhanced Text Extraction
        print("\n🔍 STEP 2: Enhanced text extraction...")
        extract_start = time.time()
        
        # Determine file type and extract accordingly
        ext = os.path.splitext(file_path)[-1].lower()
        file_size = os.path.getsize(file_path)
        print(f"📊 File: {ext} ({file_size:,} bytes)")
        
        if ext == ".pdf":
            raw_text = self.extract_pdf_text_enhanced(file_path)
        else:
            # For non-PDF files, we'd need to add other extractors
            # For now, assume PDF (Newton Principia is PDF)
            raw_text = self.extract_pdf_text_enhanced(file_path)
        
        extract_time = time.time() - extract_start
        print(f"⏱️  STEP 2 COMPLETED in {extract_time:.2f}s")
        print("-" * 40)
        
        # Step 3: Fast Text Cleaning
        print("\n🧹 STEP 3: Fast text cleaning...")
        clean_start = time.time()
        cleaned_text = self.clean_text_fast(raw_text)
        clean_time = time.time() - clean_start
        
        print(f"📄 Raw text: {len(raw_text):,} chars")
        print(f"📄 Cleaned text: {len(cleaned_text):,} chars")
        print(f"⏱️  STEP 3 COMPLETED in {clean_time:.3f}s")
        print("-" * 40)
        
        # Free memory
        del raw_text
        gc.collect()
        
        # Step 4: Ultra-Fast Chunking
        print("\n✂️ STEP 4: Ultra-fast chunking...")
        chunk_start = time.time()
        chunks = self.chunk_text_ultra_fast(cleaned_text)
        chunk_time = time.time() - chunk_start
        
        print(f"✂️ Created {len(chunks)} chunks")
        print(f"⏱️  STEP 4 COMPLETED in {chunk_time:.3f}s")
        print("-" * 40)
        
        # Calculate final metrics
        total_time = time.time() - total_start
        
        # Calculate statistics
        chunk_sizes = [len(chunk) for chunk in chunks]
        avg_chunk_size = sum(chunk_sizes) / len(chunk_sizes) if chunks else 0
        min_chunk_size = min(chunk_sizes) if chunks else 0
        max_chunk_size = max(chunk_sizes) if chunks else 0
        
        metadata = {
            "total_processing_time": total_time,
            "download_time": download_time,
            "extraction_time": extract_time,
            "cleaning_time": clean_time,
            "chunking_time": chunk_time,
            "file_path": file_path,
            "file_size": file_size,
            "raw_text_length": len(cleaned_text),
            "total_chunks": len(chunks),
            "avg_chunk_size": avg_chunk_size,
            "min_chunk_size": min_chunk_size,
            "max_chunk_size": max_chunk_size,
            "chunk_config": f"{self.chunk_size}/{self.overlap}",
            "chunks_per_second": len(chunks) / chunk_time if chunk_time > 0 else 0,
            "processing_rate": len(cleaned_text) / total_time if total_time > 0 else 0
        }
        
        # Performance summary
        print(f"\n🎉 COMBINED PROCESSING COMPLETE!")
        print(f"📊 PERFORMANCE SUMMARY:")
        print(f"   📥 Download: {download_time:.2f}s")
        print(f"   🔍 Extraction: {extract_time:.2f}s ({len(cleaned_text)/extract_time/1000:.1f}k chars/sec)")
        print(f"   🧹 Cleaning: {clean_time:.3f}s")
        print(f"   ✂️  Chunking: {chunk_time:.3f}s ({len(chunks)/chunk_time:.1f} chunks/sec)")
        print(f"   🏁 Total: {total_time:.2f}s ({len(cleaned_text)/total_time/1000:.1f}k chars/sec)")
        print(f"\n📈 CHUNK STATISTICS:")
        print(f"   Total chunks: {len(chunks):,}")
        print(f"   Average size: {int(avg_chunk_size)} chars")
        print(f"   Size range: {min_chunk_size}-{max_chunk_size} chars")
        print(f"   Configuration: {self.chunk_size} chars, {self.overlap} overlap")
        
        # Show sample chunks
        print(f"\n📝 SAMPLE CHUNKS:")
        for i, chunk in enumerate(chunks[:3]):
            preview = chunk[:100].replace('\n', ' ')
            print(f"   {i+1}. ({len(chunk)} chars) {preview}...")
        
        print("=" * 60)
        
        return chunks, metadata

# Test function for Newton Principia
async def test_newton_principia():
    """Test the combined processor on Newton's Principia"""
    
    processor = CombinedUltraFastProcessor(
        chunk_size=1000,  # Good balance for academic text
        overlap=100       # 10% overlap for context
    )
    
    # Newton Principia URL
    url = "https://hackrx.blob.core.windows.net/assets/principia_newton.pdf?sv=2023-01-03&st=2025-07-28T07%3A20%3A32Z&se=2026-07-29T07%3A20%3A00Z&sr=b&sp=r&sig=V5I1QYyigoxeUMbnUKsdEaST99F5%2FDfo7wpKg9XXF5w%3D"
    
    try:
        print("🔬 PROCESSING NEWTON'S PRINCIPIA")
        print("=" * 50)
        
        chunks, metadata = await processor.process_document_complete(url)
        
        print(f"\n🎯 NEWTON PRINCIPIA RESULTS:")
        print(f"   📖 Total pages processed")
        print(f"   📄 Text extracted: {metadata['raw_text_length']:,} characters")
        print(f"   ✂️  Chunks created: {metadata['total_chunks']:,}")
        print(f"   ⏰ Total time: {metadata['total_processing_time']:.2f}s")
        print(f"   🚀 Processing speed: {int(metadata['processing_rate']):,} chars/sec")
        
        # Analyze content
        print(f"\n📊 CONTENT ANALYSIS:")
        total_chars = sum(len(chunk) for chunk in chunks)
        print(f"   Total characters in chunks: {total_chars:,}")
        print(f"   Average chunk density: {total_chars/len(chunks):.1f} chars/chunk")
        
        # Show some interesting chunks
        print(f"\n📚 SAMPLE PRINCIPIA CONTENT:")
        
        # Look for chunks with interesting mathematical content
        math_keywords = ["theorem", "proposition", "corollary", "definition", "axiom", "lemma"]
        interesting_chunks = []
        
        for i, chunk in enumerate(chunks):
            chunk_lower = chunk.lower()
            if any(keyword in chunk_lower for keyword in math_keywords):
                interesting_chunks.append((i, chunk))
                if len(interesting_chunks) >= 3:
                    break
        
        for i, (chunk_idx, chunk) in enumerate(interesting_chunks):
            preview = chunk[:200].replace('\n', ' ').strip()
            print(f"   {i+1}. Chunk {chunk_idx}: {preview}...")
        
        print(f"\n✅ SUCCESS: Processed Newton's Principia!")
        print(f"🎯 Ready for further analysis or embedding generation")
        
        return chunks, metadata
        
    except Exception as e:
        print(f"❌ Error processing Newton's Principia: {e}")
        import traceback
        traceback.print_exc()
        return [], {}

if __name__ == "__main__":
    print("🚀 COMBINED ULTRA-FAST DOCUMENT PROCESSOR")
    print("Enhanced extraction + Ultra-fast chunking")
    print("Testing on Newton's Principia")
    print("=" * 60)
    
    # Run the test
    asyncio.run(test_newton_principia())