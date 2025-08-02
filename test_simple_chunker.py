#!/usr/bin/env python3
"""
Test Simple Document Chunker
"""

from simple_chunker import SimpleDocumentProcessor
import os

def test_simple_chunker():
    """Test the simple chunker with a local file"""
    
    # Find a PDF file in cache
    cache_dir = "cache"
    pdf_files = [f for f in os.listdir(cache_dir) if f.endswith('.pdf')]
    
    if not pdf_files:
        print("❌ No PDF files found in cache")
        return
    
    pdf_path = os.path.join(cache_dir, pdf_files[0])
    print(f"🔍 Testing with: {pdf_path}")
    
    # Create processor with default settings
    processor = SimpleDocumentProcessor(
        chunk_size=1000,
        overlap=100,
        model_name='all-MiniLM-L6-v2'
    )
    
    # Process the document
    results = processor.process_document(pdf_path)
    
    if results:
        print(f"\n📊 Results Summary:")
        print(f"   File: {results['file_path']}")
        print(f"   Text length: {results['text_length']:,} characters")
        print(f"   Number of chunks: {results['num_chunks']}")
        print(f"   Embedding dimension: {results['embedding_dimension']}")
        print(f"   Embeddings shape: {results['embeddings'].shape}")
        
        # Show first chunk sample
        if results['chunks']:
            print(f"\n📄 First chunk sample:")
            print(f"   {results['chunks'][0][:200]}...")
        
        print(f"\n✅ Simple chunking and embedding test completed!")
    else:
        print(f"❌ Processing failed")

if __name__ == "__main__":
    test_simple_chunker()
