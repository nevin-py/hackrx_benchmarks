"""
Simple runner script for the Extra_Large chunking embedding benchmark

This script provides an easy way to run the benchmark with the Extra_Large chunking strategy.
"""

import argparse
import sys
from pathlib import Path
from embedding_benchmark_extra_large import EmbeddingBenchmark
from benchmark_analysis import analyze_existing_results

def main():
    parser = argparse.ArgumentParser(description='Run Extra_Large chunking embedding benchmark for RAG system')
    parser.add_argument('--cache-folder', default='cache', 
                       help='Folder containing PDF documents (default: cache)')
    parser.add_argument('--analyze-only', type=str, metavar='RESULTS_FILE',
                       help='Analyze existing results file instead of running new benchmark')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualizations after benchmark')
    
    args = parser.parse_args()
    
    if args.analyze_only:
        # Analyze existing results
        print(f"Analyzing existing results from: {args.analyze_only}")
        analyze_existing_results(args.analyze_only)
        return
    
    # Check if cache folder exists
    cache_path = Path(args.cache_folder)
    if not cache_path.exists():
        print(f"Error: Cache folder '{args.cache_folder}' does not exist.")
        print("Please ensure you have PDF documents in the cache folder.")
        sys.exit(1)
    
    # Check for PDF files
    pdf_files = list(cache_path.glob("*.pdf"))
    if not pdf_files:
        print(f"Error: No PDF files found in '{args.cache_folder}'.")
        print("Please add PDF documents to the cache folder.")
        sys.exit(1)
    
    print(f"Found {len(pdf_files)} PDF files in {args.cache_folder}")
    for pdf_file in pdf_files:
        print(f"  - {pdf_file.name}")
    
    # Initialize and run benchmark
    print("\nInitializing Extra_Large chunking benchmark...")
    benchmark = EmbeddingBenchmark(cache_folder=args.cache_folder)
    
    # Run benchmark
    results_df = benchmark.run_comprehensive_benchmark()
    
    if results_df.empty:
        print("No results generated. Please check your documents and try again.")
        sys.exit(1)
    
    # Analyze results
    print("\nAnalyzing results...")
    analysis = benchmark.analyze_results(results_df)
    
    # Print summary
    print("\n" + "="*60)
    print("EXTRA_LARGE CHUNKING BENCHMARK SUMMARY")
    print("="*60)
    
    print(f"Configurations tested: {len(results_df)}")
    print(f"Documents processed: {len(pdf_files)}")
    print(f"Chunking strategy: Extra_Large (2000 chars, 400 overlap)")
    
    if analysis:
        print(f"\nBest overall: {analysis['best_overall']['embedding_method']}")
        print(f"Fastest method: {analysis['fastest']['embedding_method']}")
        print(f"Most accurate: {analysis['best_accuracy']['embedding_method']}")
        print(f"Most memory efficient: {analysis['most_memory_efficient']['embedding_method']}")
    
    # Generate visualizations if requested
    if args.visualize:
        try:
            from benchmark_analysis import BenchmarkVisualizer
            print("\nGenerating visualizations...")
            visualizer = BenchmarkVisualizer(results_df)
            visualizer.generate_all_visualizations()
            print("Visualizations saved to 'visualizations/' folder")
        except ImportError as e:
            print(f"Could not generate visualizations: {e}")
    
    print(f"\nDetailed results saved to CSV and JSON files with timestamp.")
    print("Use the analysis script to generate comprehensive reports and visualizations.")

if __name__ == "__main__":
    main()
