#!/usr/bin/env python3
"""
Quick test script to demonstrate the Extra_Large chunking strategy
"""

from embedding_benchmark_extra_large import ExtraLargeChunker, DocumentProcessor
import time

def demo_extra_large_chunking():
    """Demonstrate the Extra_Large chunking strategy"""
    print("🔍 Extra_Large Chunking Strategy Demo")
    print("=" * 50)
    
    # Initialize
    doc_processor = DocumentProcessor("cache")
    chunker = ExtraLargeChunker()
    
    # Load documents
    print("📁 Loading documents...")
    documents = doc_processor.load_documents()
    
    if not documents:
        print("❌ No documents found in cache folder")
        return
    
    # Combine all text
    all_text = "\n\n".join(documents.values())
    print(f"📄 Total text length: {len(all_text):,} characters")
    
    # Apply Extra_Large chunking
    print(f"\n🧪 Applying Extra_Large chunking (size: {chunker.chunk_size}, overlap: {chunker.overlap})...")
    start_time = time.time()
    chunks, processing_time = chunker.chunk_text_extra_large(all_text)
    
    # Analyze chunks
    print(f"\n📊 Chunk Analysis:")
    print(f"   📦 Total chunks: {len(chunks)}")
    print(f"   📏 Average chunk size: {sum(len(chunk) for chunk in chunks) / len(chunks):.0f} chars")
    print(f"   📐 Size range: {min(len(chunk) for chunk in chunks)} - {max(len(chunk) for chunk in chunks)} chars")
    print(f"   ⚡ Processing time: {processing_time:.3f}s")
    
    # Show sample chunks
    print(f"\n📝 Sample chunks:")
    sample_indices = [0, len(chunks)//2, len(chunks)-1]
    
    for i, idx in enumerate(sample_indices):
        chunk = chunks[idx]
        print(f"\n   Sample {i+1} (Chunk #{idx+1}, {len(chunk)} chars):")
        print(f"   Start: {chunk[:100]}...")
        print(f"   End: ...{chunk[-100:]}")
    
    # Detailed analysis
    analysis = chunker.analyze_chunks(chunks, all_text)
    print(f"\n🎯 Quality Metrics:")
    print(f"   📊 Overall quality score: {analysis['overall_quality_score']:.3f}")
    print(f"   📝 Semantic quality: {analysis['semantic_quality']:.3f}")
    print(f"   🔗 Boundary quality: {analysis['boundary_quality']:.3f}")
    print(f"   📋 Text coverage: {analysis['text_coverage']:.3f}")
    print(f"   ⚙ Size efficiency: {analysis['size_efficiency']:.3f}")
    
    print(f"\n✅ Extra_Large chunking demo completed!")

if __name__ == "__main__":
    demo_extra_large_chunking()
