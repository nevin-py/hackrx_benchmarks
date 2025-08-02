# Semantic Document Chunker with BGE Embeddings

An advanced document processing system that performs intelligent semantic chunking and generates high-quality embeddings using BAAI's BGE (Beijing Academy of Artificial Intelligence) model.

## 🌟 Features

- **Semantic Chunking**: Intelligent boundary detection that preserves semantic coherence
- **BGE Embeddings**: State-of-the-art sentence transformer embeddings (BAAI/bge-small-en-v1.5)
- **Autonomous Processing**: Zero user interaction required with automatic parameter optimization
- **Multi-format Support**: PDF, DOCX, HTML, TXT files and URLs
- **Asynchronous Processing**: Fast, memory-efficient embedding generation
- **Document Type Detection**: Automatic optimization for academic, technical, legal, and narrative documents

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run with default demo (Newton's Principia)
python simple_chunker.py

# Process a local file
python simple_chunker.py "path/to/your/document.pdf"

# Process a URL
python simple_chunker.py "https://example.com/document.pdf"
```

## 📊 Output

The system generates:
- **Semantic Chunks**: Intelligently segmented text chunks
- **BGE Embeddings**: 384-dimensional normalized vectors
- **Metadata**: Processing statistics and configuration details
- **JSON Export**: Complete data package for downstream applications

## 🎯 Use Cases

- **RAG Systems**: High-quality chunks for retrieval-augmented generation
- **Semantic Search**: Similarity-based document retrieval
- **Content Analysis**: Document structure and topic analysis
- **Knowledge Bases**: Structured information extraction

## 🔧 Technical Details

### Semantic Chunking Modes
- **Aggressive**: Heavy semantic boundary detection with topic transitions
- **Balanced**: Mix of semantic and syntactic boundaries
- **Light**: Minimal semantic processing, mostly syntactic

### Document Types
- **Academic**: Papers, research documents
- **Technical**: Documentation, manuals
- **Legal**: Contracts, policies
- **Narrative**: Books, articles

### Performance
- Processing: ~325k chars/sec
- Embedding: ~15 embeddings/sec
- Memory: Optimized for large documents

## 📁 Project Structure

```
├── simple_chunker.py          # Main processing script
├── requirements.txt           # Python dependencies
├── auto_downloads/            # Downloaded documents cache
├── semantic_chunks_*.json     # Generated output files
└── README.md                 # This file
```

## 🛠 Dependencies

- **PyMuPDF**: PDF text extraction
- **sentence-transformers**: BGE embedding model
- **numpy**: Numerical operations
- **tqdm**: Progress bars
- **requests**: HTTP downloads

## 📈 Example Output

```json
{
  "metadata": {
    "total_chunks": 119,
    "embedding_dim": 384,
    "processing_time": 14.08,
    "semantic_mode": "aggressive",
    "document_type": "technical_standard"
  },
  "chunks": [
    {
      "index": 0,
      "text": "Document content...",
      "embedding": [0.123, -0.456, ...],
      "length": 1676,
      "semantic_quality": "high"
    }
  ]
}
```

## 🆕 Previous Features (Embedding Benchmark)

- **BGE Large Model Support**: Now includes BAAI/bge-large-en-v1.5 via Together API
- **RAG-Optimized Testing**: Enhanced evaluation for retrieval tasks
- **API Integration**: Support for cloud-based embedding models
- **Extra_Large Chunking**: Optimized 2000-character chunks with 400-character overlap

## Features

- **Multiple Embedding Methods**: Compare SentenceTransformers, BGE (via API), TF-IDF, TF-IDF+LSA
- **Extra_Large Chunking Strategy**: Optimized for RAG with larger context windows
- **Comprehensive Metrics**: Embedding time, memory usage, retrieval accuracy, semantic coherence
- **Visual Analysis**: Generate charts and heatmaps to understand performance trade-offs
- **API Support**: Integration with Together AI for state-of-the-art models

## Quick Start

1. **Setup Environment**:
   ```powershell
   # The virtual environment is already configured
   # Install any missing packages if needed
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Configure API Keys**:
   - Copy the `.env` file and add your Together API key:
   ```
   TOGETHER_API_KEY=your_together_api_key_here
   ```
   - Get your Together API key from: https://together.ai/

3. **Test API Connection** (Optional):
   ```powershell
   .\.venv\Scripts\python.exe test_together_api.py
   ```

4. **Add Your Documents**:
   - Place your PDF documents in the `cache/` folder
   - The benchmark will process all PDF files found in this directory

5. **Run the Benchmark**:
   ```powershell
   # Full benchmark including BGE model (if API key configured)
   .\.venv\Scripts\python.exe embedding_benchmark_extra_large.py

   # Using the runner script
   .\.venv\Scripts\python.exe run_benchmark.py --visualize
   ```

## Embedding Methods Tested

### 1. SentenceTransformers (Local)
- **all-MiniLM-L6-v2**: Fast, lightweight model (384 dimensions)
- **all-mpnet-base-v2**: Higher quality, slower model (768 dimensions)

### 2. BGE Large (API-based) 🆕
- **BAAI/bge-large-en-v1.5**: State-of-the-art retrieval model (1024 dimensions)
- Specifically designed for RAG and information retrieval
- Requires Together API key

### 3. Traditional Methods
- **TF-IDF**: Classic term frequency-inverse document frequency
- **TF-IDF + LSA**: TF-IDF with Latent Semantic Analysis dimensionality reduction

### 4. Easily Extensible
Add more models by modifying the `_initialize_embedding_models()` method.

## Chunking Strategy

### Extra_Large Chunking
- **Chunk Size**: 2000 characters
- **Overlap**: 400 characters  
- **Optimized for**: RAG systems requiring larger context
- **Benefits**: Better semantic coherence, fewer API calls, improved context retention
- **Smart Boundaries**: Attempts to break at sentence endings for better coherence

## Evaluation Metrics

### Performance Metrics
- **Embedding Time**: Time to generate embeddings for all chunks
- **Memory Usage**: Memory footprint of generated embeddings

### Quality Metrics
- **Retrieval Accuracy**: How well the embeddings support retrieval tasks
- **Semantic Coherence**: Consistency of meaning within and between chunks

### Composite Score
Balanced metric combining all factors:
- Retrieval Accuracy (40%)
- Semantic Coherence (30%)
- Speed (20%)
- Memory Efficiency (10%)

## File Structure

```
hack_benchmark/
├── cache/                          # PDF documents for benchmarking
├── embedding_benchmark.py          # Main benchmarking script
├── benchmark_analysis.py           # Analysis and visualization tools
├── run_benchmark.py               # Simple runner script
├── config.ini                    # Configuration file
├── requirements.txt              # Python dependencies
├── README.md                     # This file
└── visualizations/              # Generated charts and graphs
```

## Usage Examples

### Basic Usage
```powershell
# Run complete benchmark
.\.venv\Scripts\python.exe embedding_benchmark.py
```

### Using the Runner Script
```powershell
# Full benchmark with visualizations
.\.venv\Scripts\python.exe run_benchmark.py --visualize

# Quick test with minimal configurations
.\.venv\Scripts\python.exe run_benchmark.py --quick

# Custom cache folder
.\.venv\Scripts\python.exe run_benchmark.py --cache-folder my_documents --visualize
```

### Analysis Only
```powershell
# Analyze existing results
.\.venv\Scripts\python.exe run_benchmark.py --analyze-only results.csv
```

## Customization

### Adding New Embedding Models

1. **SentenceTransformers Model**:
   ```python
   'model_name': EmbeddingConfig(
       name='Display Name',
       model_name='huggingface-model-name',
       dimension=embedding_dimension,
       device=self.device
   )
   ```

2. **Custom Model**:
   - Add configuration to `_initialize_embedding_models()`
   - Implement extraction method in `get_embeddings()`

### Modifying Chunking Strategies

Edit the `TextChunker` class methods:
- `_fixed_size_chunks()`: Modify fixed-size logic
- `_sentence_chunks()`: Adjust sentence boundary handling
- `_paragraph_chunks()`: Change paragraph detection
- `_semantic_chunks()`: Implement advanced semantic segmentation

### Adjusting Evaluation Metrics

Modify weights in the composite score calculation:
```python
df['composite_score'] = (
    df['retrieval_accuracy'] * 0.4 +      # Adjust weight
    df['semantic_coherence'] * 0.3 +      # Adjust weight
    (1 / (df['embedding_time'] + 1)) * 0.2 +  # Adjust weight
    (1 / (df['memory_usage'] + 1)) * 0.1      # Adjust weight
)
```

## Output Files

### CSV Results
- `embedding_benchmark_results_YYYYMMDD_HHMMSS.csv`: Tabular results for analysis

### JSON Results
- `embedding_benchmark_results_YYYYMMDD_HHMMSS.json`: Detailed results with metadata

### Visualizations
- `performance_overview.png`: Overall performance comparison
- `heatmap_comparison.png`: Method comparison heatmaps
- `detailed_analysis.png`: Advanced analysis charts

### Reports
- `benchmark_report.txt`: Comprehensive text report with recommendations

## Recommendations by Use Case

The benchmark provides specific recommendations for different scenarios:

### Speed-Critical Applications
- Fastest embedding generation
- Minimal processing time
- Good for real-time systems

### Accuracy-Critical Applications
- Highest retrieval accuracy
- Best semantic understanding
- Good for research or high-precision tasks

### Memory-Constrained Environments
- Lowest memory footprint
- Efficient storage requirements
- Good for edge devices or limited resources

### Balanced Requirements
- Optimal trade-off between all metrics
- Good for general-purpose applications

## Troubleshooting

### Common Issues

1. **No PDF files found**:
   - Ensure PDF files are in the `cache/` folder
   - Check file permissions

2. **Out of memory errors**:
   - Reduce chunk sizes in configuration
   - Use smaller embedding models
   - Process fewer documents at once

3. **Slow performance**:
   - Use CPU instead of GPU for small datasets
   - Reduce number of test configurations
   - Use the `--quick` option

4. **Import errors**:
   - Ensure all dependencies are installed: `pip install -r requirements.txt`
   - Activate the virtual environment

### Performance Tips

1. **GPU Acceleration**: Ensure CUDA is available for SentenceTransformers models
2. **Batch Processing**: The benchmark automatically handles batching for efficiency
3. **Memory Management**: Large documents are processed in chunks to manage memory usage

## Contributing

To add new embedding methods or improve the benchmark:

1. Fork the repository
2. Add your embedding method to the `EmbeddingBenchmark` class
3. Update the configuration options
4. Test with your specific use case
5. Submit a pull request

## License

This project is open source. Please ensure compliance with the licenses of the underlying models and libraries used.

## Support

For issues or questions:
1. Check the troubleshooting section
2. Review the configuration options
3. Examine the generated log files for detailed error information
