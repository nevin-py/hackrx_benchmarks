"""
Visualization and Analysis Module for Embedding Benchmark Results

This module provides comprehensive visualization and analysis tools
for the embedding benchmark results.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import json
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

class BenchmarkVisualizer:
    """Create visualizations for benchmark results"""
    
    def __init__(self, results_df: pd.DataFrame):
        self.df = results_df
        self.setup_style()
    
    def setup_style(self):
        """Setup matplotlib and seaborn style"""
        plt.style.use('default')
        sns.set_palette("husl")
        
    def create_performance_overview(self, save_path: str = None) -> None:
        """Create overview dashboard of all metrics"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Embedding Methods Performance Overview', fontsize=16, fontweight='bold')
        
        # 1. Embedding Time by Method
        self.df.groupby('embedding_method')['embedding_time'].mean().plot(
            kind='bar', ax=axes[0, 0], color='skyblue'
        )
        axes[0, 0].set_title('Average Embedding Time by Method')
        axes[0, 0].set_ylabel('Time (seconds)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Memory Usage by Method
        self.df.groupby('embedding_method')['memory_usage'].mean().plot(
            kind='bar', ax=axes[0, 1], color='lightcoral'
        )
        axes[0, 1].set_title('Average Memory Usage by Method')
        axes[0, 1].set_ylabel('Memory (MB)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. Retrieval Accuracy by Method
        self.df.groupby('embedding_method')['retrieval_accuracy'].mean().plot(
            kind='bar', ax=axes[0, 2], color='lightgreen'
        )
        axes[0, 2].set_title('Average Retrieval Accuracy by Method')
        axes[0, 2].set_ylabel('Accuracy')
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        # 4. Semantic Coherence by Method
        self.df.groupby('embedding_method')['semantic_coherence'].mean().plot(
            kind='bar', ax=axes[1, 0], color='gold'
        )
        axes[1, 0].set_title('Average Semantic Coherence by Method')
        axes[1, 0].set_ylabel('Coherence Score')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 5. Chunk Size Impact
        chunk_impact = self.df.groupby('chunk_size').agg({
            'retrieval_accuracy': 'mean',
            'semantic_coherence': 'mean'
        })
        chunk_impact.plot(kind='line', ax=axes[1, 1], marker='o')
        axes[1, 1].set_title('Impact of Chunk Size')
        axes[1, 1].set_xlabel('Chunk Size')
        axes[1, 1].legend()
        
        # 6. Speed vs Accuracy Trade-off
        scatter_data = self.df.groupby('embedding_method').agg({
            'embedding_time': 'mean',
            'retrieval_accuracy': 'mean'
        })
        scatter = axes[1, 2].scatter(
            scatter_data['embedding_time'], 
            scatter_data['retrieval_accuracy'],
            s=100, alpha=0.7
        )
        axes[1, 2].set_xlabel('Embedding Time (seconds)')
        axes[1, 2].set_ylabel('Retrieval Accuracy')
        axes[1, 2].set_title('Speed vs Accuracy Trade-off')
        
        # Add labels to scatter plot
        for i, method in enumerate(scatter_data.index):
            axes[1, 2].annotate(
                method.replace('SentenceTransformers ', ''),
                (scatter_data.iloc[i]['embedding_time'], 
                 scatter_data.iloc[i]['retrieval_accuracy']),
                xytext=(5, 5), textcoords='offset points', fontsize=8
            )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Performance overview saved to {save_path}")
        
        plt.show()
    
    def create_heatmap_comparison(self, save_path: str = None) -> None:
        """Create heatmap comparing methods across different metrics"""
        # Prepare data for heatmap
        heatmap_data = self.df.groupby(['embedding_method', 'chunking_method']).agg({
            'retrieval_accuracy': 'mean',
            'semantic_coherence': 'mean',
            'embedding_time': 'mean',
            'memory_usage': 'mean'
        })
        
        # Normalize metrics (0-1 scale) for better comparison
        normalized_data = heatmap_data.copy()
        for col in normalized_data.columns:
            if col in ['embedding_time', 'memory_usage']:
                # For time and memory, lower is better, so invert
                normalized_data[col] = 1 - (normalized_data[col] - normalized_data[col].min()) / (normalized_data[col].max() - normalized_data[col].min())
            else:
                # For accuracy and coherence, higher is better
                normalized_data[col] = (normalized_data[col] - normalized_data[col].min()) / (normalized_data[col].max() - normalized_data[col].min())
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Method Comparison Heatmaps', fontsize=16, fontweight='bold')
        
        metrics = ['retrieval_accuracy', 'semantic_coherence', 'embedding_time', 'memory_usage']
        titles = ['Retrieval Accuracy', 'Semantic Coherence', 'Speed (Normalized)', 'Memory Efficiency (Normalized)']
        
        for i, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[i // 2, i % 2]
            
            # Pivot data for heatmap
            pivot_data = normalized_data[metric].unstack(level=1)
            
            sns.heatmap(
                pivot_data, 
                annot=True, 
                fmt='.3f', 
                cmap='RdYlGn', 
                ax=ax,
                cbar_kws={'label': 'Normalized Score'}
            )
            ax.set_title(title)
            ax.set_xlabel('Chunking Method')
            ax.set_ylabel('Embedding Method')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Heatmap comparison saved to {save_path}")
        
        plt.show()
    
    def create_detailed_analysis(self, save_path: str = None) -> None:
        """Create detailed analysis charts"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle('Detailed Performance Analysis', fontsize=16, fontweight='bold')
        
        # 1. Box plot of embedding times by method
        self.df.boxplot(column='embedding_time', by='embedding_method', ax=axes[0, 0])
        axes[0, 0].set_title('Embedding Time Distribution')
        axes[0, 0].set_xlabel('Embedding Method')
        axes[0, 0].set_ylabel('Time (seconds)')
        
        # 2. Correlation between metrics
        corr_data = self.df[['embedding_time', 'memory_usage', 'retrieval_accuracy', 'semantic_coherence']].corr()
        sns.heatmap(corr_data, annot=True, cmap='coolwarm', center=0, ax=axes[0, 1])
        axes[0, 1].set_title('Metric Correlations')
        
        # 3. Performance by chunking method
        chunk_perf = self.df.groupby('chunking_method').agg({
            'retrieval_accuracy': 'mean',
            'semantic_coherence': 'mean'
        })
        chunk_perf.plot(kind='bar', ax=axes[1, 0])
        axes[1, 0].set_title('Performance by Chunking Method')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].legend()
        
        # 4. Efficiency frontier (Pareto analysis)
        efficiency_data = self.df.groupby('embedding_method').agg({
            'embedding_time': 'mean',
            'retrieval_accuracy': 'mean',
            'memory_usage': 'mean'
        })
        
        # Create efficiency score (higher accuracy, lower time and memory)
        efficiency_data['efficiency_score'] = (
            efficiency_data['retrieval_accuracy'] / 
            (efficiency_data['embedding_time'] * efficiency_data['memory_usage'] + 1e-6)
        )
        
        efficiency_data['efficiency_score'].plot(kind='bar', ax=axes[1, 1], color='purple')
        axes[1, 1].set_title('Overall Efficiency Score')
        axes[1, 1].set_ylabel('Efficiency (Accuracy / Time*Memory)')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Detailed analysis saved to {save_path}")
        
        plt.show()
    
    def generate_all_visualizations(self, output_dir: str = "visualizations") -> None:
        """Generate all visualizations and save them"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        print("Generating visualizations...")
        
        self.create_performance_overview(output_path / "performance_overview.png")
        self.create_heatmap_comparison(output_path / "heatmap_comparison.png")
        self.create_detailed_analysis(output_path / "detailed_analysis.png")
        
        print(f"All visualizations saved to {output_dir}/")

class BenchmarkAnalyzer:
    """Advanced analysis of benchmark results"""
    
    def __init__(self, results_df: pd.DataFrame):
        self.df = results_df
    
    def get_pareto_optimal_solutions(self) -> pd.DataFrame:
        """Find Pareto optimal solutions (trade-off between conflicting objectives)"""
        # Define objectives (minimize time and memory, maximize accuracy and coherence)
        objectives = self.df[['embedding_time', 'memory_usage', 'retrieval_accuracy', 'semantic_coherence']].copy()
        
        # Normalize objectives to [0, 1] scale
        for col in objectives.columns:
            if col in ['embedding_time', 'memory_usage']:
                # Lower is better - invert
                objectives[col] = 1 - (objectives[col] - objectives[col].min()) / (objectives[col].max() - objectives[col].min() + 1e-6)
            else:
                # Higher is better
                objectives[col] = (objectives[col] - objectives[col].min()) / (objectives[col].max() - objectives[col].min() + 1e-6)
        
        # Find Pareto optimal solutions
        pareto_mask = np.zeros(len(objectives), dtype=bool)
        
        for i in range(len(objectives)):
            dominated = False
            for j in range(len(objectives)):
                if i != j:
                    # Check if solution j dominates solution i
                    if all(objectives.iloc[j] >= objectives.iloc[i]) and any(objectives.iloc[j] > objectives.iloc[i]):
                        dominated = True
                        break
            if not dominated:
                pareto_mask[i] = True
        
        pareto_solutions = self.df[pareto_mask].copy()
        pareto_solutions['pareto_rank'] = range(1, len(pareto_solutions) + 1)
        
        return pareto_solutions
    
    def recommend_best_configuration(self, use_case: str = "general") -> Dict:
        """Recommend best configuration based on use case"""
        recommendations = {}
        
        if use_case == "speed":
            # Prioritize speed
            best = self.df.loc[self.df['embedding_time'].idxmin()]
            recommendations['criteria'] = "Fastest embedding generation"
            
        elif use_case == "accuracy":
            # Prioritize accuracy
            best = self.df.loc[self.df['retrieval_accuracy'].idxmax()]
            recommendations['criteria'] = "Highest retrieval accuracy"
            
        elif use_case == "memory":
            # Prioritize memory efficiency
            best = self.df.loc[self.df['memory_usage'].idxmin()]
            recommendations['criteria'] = "Most memory efficient"
            
        elif use_case == "balanced":
            # Balanced approach
            self.df['balanced_score'] = (
                (1 - (self.df['embedding_time'] - self.df['embedding_time'].min()) / (self.df['embedding_time'].max() - self.df['embedding_time'].min() + 1e-6)) * 0.25 +
                (1 - (self.df['memory_usage'] - self.df['memory_usage'].min()) / (self.df['memory_usage'].max() - self.df['memory_usage'].min() + 1e-6)) * 0.25 +
                ((self.df['retrieval_accuracy'] - self.df['retrieval_accuracy'].min()) / (self.df['retrieval_accuracy'].max() - self.df['retrieval_accuracy'].min() + 1e-6)) * 0.25 +
                ((self.df['semantic_coherence'] - self.df['semantic_coherence'].min()) / (self.df['semantic_coherence'].max() - self.df['semantic_coherence'].min() + 1e-6)) * 0.25
            )
            best = self.df.loc[self.df['balanced_score'].idxmax()]
            recommendations['criteria'] = "Best balanced performance"
            
        else:  # general
            # Use composite score from main script
            if 'composite_score' not in self.df.columns:
                self.df['composite_score'] = (
                    self.df['retrieval_accuracy'] * 0.4 +
                    self.df['semantic_coherence'] * 0.3 +
                    (1 / (self.df['embedding_time'] + 1)) * 0.2 +
                    (1 / (self.df['memory_usage'] + 1)) * 0.1
                )
            best = self.df.loc[self.df['composite_score'].idxmax()]
            recommendations['criteria'] = "Best overall performance"
        
        recommendations.update({
            'embedding_method': best['embedding_method'],
            'chunking_method': best['chunking_method'],
            'chunk_size': int(best['chunk_size']),
            'expected_performance': {
                'embedding_time': f"{best['embedding_time']:.3f}s",
                'memory_usage': f"{best['memory_usage']:.2f}MB",
                'retrieval_accuracy': f"{best['retrieval_accuracy']:.3f}",
                'semantic_coherence': f"{best['semantic_coherence']:.3f}"
            }
        })
        
        return recommendations
    
    def generate_comprehensive_report(self, output_file: str = "benchmark_report.txt") -> None:
        """Generate a comprehensive text report"""
        with open(output_file, 'w') as f:
            f.write("EMBEDDING BENCHMARK COMPREHENSIVE REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            # Summary statistics
            f.write("SUMMARY STATISTICS\n")
            f.write("-" * 20 + "\n")
            f.write(f"Total configurations tested: {len(self.df)}\n")
            f.write(f"Embedding methods: {self.df['embedding_method'].nunique()}\n")
            f.write(f"Chunking methods: {self.df['chunking_method'].nunique()}\n")
            f.write(f"Chunk sizes tested: {sorted(self.df['chunk_size'].unique())}\n\n")
            
            # Best performers
            f.write("TOP PERFORMERS\n")
            f.write("-" * 15 + "\n")
            
            use_cases = ['speed', 'accuracy', 'memory', 'balanced']
            for use_case in use_cases:
                rec = self.recommend_best_configuration(use_case)
                f.write(f"\nBest for {use_case}:\n")
                f.write(f"  Method: {rec['embedding_method']}\n")
                f.write(f"  Chunking: {rec['chunking_method']}\n")
                f.write(f"  Chunk Size: {rec['chunk_size']}\n")
                f.write(f"  Performance: {rec['expected_performance']}\n")
            
            # Detailed statistics
            f.write("\n\nDETAILED STATISTICS BY METHOD\n")
            f.write("-" * 35 + "\n")
            
            method_stats = self.df.groupby('embedding_method').agg({
                'embedding_time': ['mean', 'std', 'min', 'max'],
                'memory_usage': ['mean', 'std', 'min', 'max'],
                'retrieval_accuracy': ['mean', 'std', 'min', 'max'],
                'semantic_coherence': ['mean', 'std', 'min', 'max']
            }).round(4)
            
            f.write(str(method_stats))
            f.write("\n\n")
            
            # Pareto optimal solutions
            pareto_solutions = self.get_pareto_optimal_solutions()
            f.write("PARETO OPTIMAL SOLUTIONS\n")
            f.write("-" * 25 + "\n")
            f.write("These represent the best trade-offs between conflicting objectives:\n\n")
            
            for _, solution in pareto_solutions.iterrows():
                f.write(f"Configuration {solution['pareto_rank']}:\n")
                f.write(f"  Method: {solution['embedding_method']}\n")
                f.write(f"  Chunking: {solution['chunking_method']}\n")
                f.write(f"  Chunk Size: {solution['chunk_size']}\n")
                f.write(f"  Performance: Time={solution['embedding_time']:.3f}s, "
                       f"Memory={solution['memory_usage']:.2f}MB, "
                       f"Accuracy={solution['retrieval_accuracy']:.3f}, "
                       f"Coherence={solution['semantic_coherence']:.3f}\n\n")
        
        print(f"Comprehensive report saved to {output_file}")

def analyze_existing_results(results_file: str) -> None:
    """Analyze existing benchmark results"""
    if not Path(results_file).exists():
        print(f"Results file {results_file} not found.")
        return
    
    # Load results
    if results_file.endswith('.csv'):
        df = pd.read_csv(results_file)
    elif results_file.endswith('.json'):
        with open(results_file, 'r') as f:
            data = json.load(f)
        df = pd.DataFrame(data)
    else:
        print("Unsupported file format. Use CSV or JSON.")
        return
    
    print(f"Loaded {len(df)} benchmark results from {results_file}")
    
    # Create analyzer and visualizer
    analyzer = BenchmarkAnalyzer(df)
    visualizer = BenchmarkVisualizer(df)
    
    # Generate comprehensive analysis
    print("\nGenerating comprehensive analysis...")
    analyzer.generate_comprehensive_report()
    
    # Generate visualizations
    visualizer.generate_all_visualizations()
    
    # Print recommendations
    print("\nRECOMMENDations FOR DIFFERENT USE CASES:")
    print("=" * 50)
    
    use_cases = {
        'speed': 'Speed-critical applications',
        'accuracy': 'Accuracy-critical applications', 
        'memory': 'Memory-constrained environments',
        'balanced': 'General purpose / balanced requirements'
    }
    
    for use_case, description in use_cases.items():
        rec = analyzer.recommend_best_configuration(use_case)
        print(f"\n{description}:")
        print(f"  Recommended: {rec['embedding_method']} with {rec['chunking_method']} chunking")
        print(f"  Chunk size: {rec['chunk_size']}")
        print(f"  Expected performance:")
        for metric, value in rec['expected_performance'].items():
            print(f"    {metric}: {value}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Analyze existing results
        results_file = sys.argv[1]
        analyze_existing_results(results_file)
    else:
        print("Usage: python benchmark_analysis.py <results_file.csv>")
        print("This script analyzes existing benchmark results and generates visualizations.")
