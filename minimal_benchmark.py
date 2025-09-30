#!/usr/bin/env python3
"""
Minimal benchmark system that works without external dependencies
"""

import json
import time
from pathlib import Path
from self_index import SelfIndex
from benchmark_system import DataLoader, IndexBenchmark

class MinimalBenchmark(IndexBenchmark):
    """
    Minimal benchmark that doesn't require matplotlib
    """
    
    def generate_text_report(self, results: dict, output_file: str = "benchmark_report.txt"):
        """
        Generate a text-based report instead of plots
        """
        # Filter out error results
        valid_results = {k: v for k, v in results.items() if 'error' not in v}
        
        if not valid_results:
            print("No valid results to report")
            return
        
        with open(output_file, 'w') as f:
            f.write("SelfIndex Benchmark Report\n")
            f.write("=" * 80 + "\n\n")
            
            # Overall summary
            f.write(f"Total configurations tested: {len(results)}\n")
            f.write(f"Successful configurations: {len(valid_results)}\n")
            
            if valid_results:
                avg_creation_time = sum(r['index_creation_time'] for r in valid_results.values()) / len(valid_results)
                avg_query_time = sum(r['avg_query_time'] for r in valid_results.values()) / len(valid_results)
                
                f.write(f"Average index creation time: {avg_creation_time:.4f} seconds\n")
                f.write(f"Average query time: {avg_query_time:.4f} seconds\n\n")
            
            # Detailed results by category
            self._write_information_comparison(valid_results, f)
            self._write_datastore_comparison(valid_results, f)
            self._write_compression_comparison(valid_results, f)
            self._write_query_processing_comparison(valid_results, f)
            self._write_optimization_comparison(valid_results, f)
            
            # Raw data table
            f.write("\nDetailed Results Table\n")
            f.write("-" * 80 + "\n")
            f.write(f"{'Configuration':<40} {'Creation Time':<15} {'Query Time':<12} {'Vocab Size':<10} {'Results':<8}\n")
            f.write("-" * 85 + "\n")
            
            for config_name, result in valid_results.items():
                f.write(f"{config_name[:38]:<40} {result['index_creation_time']:<15.4f} "
                       f"{result['avg_query_time']:<12.4f} {result['vocabulary_size']:<10} "
                       f"{result['avg_results_count']:<8.1f}\n")
        
        print(f"Text report generated: {output_file}")
    
    def _write_information_comparison(self, results: dict, f):
        """Write information indexing comparison to file"""
        f.write("Plot.C - Information Indexing Comparison\n")
        f.write("-" * 50 + "\n")
        
        info_types = ['BOOLEAN', 'WORDCOUNT', 'TFIDF']
        
        f.write(f"{'Index Type':<12} {'Creation Time':<15} {'Query Time':<12} {'Vocab Size':<10}\n")
        f.write("-" * 49 + "\n")
        
        for info_type in info_types:
            matching_results = [v for k, v in results.items() if info_type in k and 'CUSTOM' in k and 'NONE' in k and 'TERMatat' in k and 'Null' in k]
            if matching_results:
                result = matching_results[0]
                f.write(f"{info_type:<12} {result['index_creation_time']:<15.4f} "
                       f"{result['avg_query_time']:<12.4f} {result['vocabulary_size']:<10}\n")
        f.write("\n")
    
    def _write_datastore_comparison(self, results: dict, f):
        """Write datastore comparison to file"""
        f.write("Plot.A - Datastore Comparison\n")
        f.write("-" * 50 + "\n")
        
        datastores = ['CUSTOM', 'DB1']
        
        f.write(f"{'Datastore':<12} {'Creation Time':<15} {'Query Time':<12}\n")
        f.write("-" * 39 + "\n")
        
        for dstore in datastores:
            matching_results = [v for k, v in results.items() if dstore in k and 'TFIDF' in k and 'NONE' in k and 'TERMatat' in k and 'Null' in k]
            if matching_results:
                result = matching_results[0]
                f.write(f"{dstore:<12} {result['index_creation_time']:<15.4f} "
                       f"{result['avg_query_time']:<12.4f}\n")
        f.write("\n")
    
    def _write_compression_comparison(self, results: dict, f):
        """Write compression comparison to file"""
        f.write("Plot.AB - Compression Comparison\n")
        f.write("-" * 50 + "\n")
        
        compressions = ['NONE', 'CODE']
        
        f.write(f"{'Compression':<12} {'Creation Time':<15} {'Query Time':<12} {'Index Size Est':<15}\n")
        f.write("-" * 54 + "\n")
        
        for compr in compressions:
            matching_results = [v for k, v in results.items() if compr in k and 'TFIDF' in k and 'CUSTOM' in k and 'TERMatat' in k and 'Null' in k]
            if matching_results:
                result = matching_results[0]
                f.write(f"{compr:<12} {result['index_creation_time']:<15.4f} "
                       f"{result['avg_query_time']:<12.4f} {result['index_size_estimate']:<15.2f}\n")
        f.write("\n")
    
    def _write_query_processing_comparison(self, results: dict, f):
        """Write query processing comparison to file"""
        f.write("Plot.AC - Query Processing Comparison\n")
        f.write("-" * 50 + "\n")
        
        query_procs = ['TERMatat', 'DOCatat']
        
        f.write(f"{'Query Proc':<12} {'Query Time':<12} {'Avg Results':<12}\n")
        f.write("-" * 36 + "\n")
        
        for qproc in query_procs:
            matching_results = [v for k, v in results.items() if qproc in k and 'TFIDF' in k and 'CUSTOM' in k and 'NONE' in k and 'Null' in k]
            if matching_results:
                result = matching_results[0]
                f.write(f"{qproc:<12} {result['avg_query_time']:<12.4f} "
                       f"{result['avg_results_count']:<12.1f}\n")
        f.write("\n")
    
    def _write_optimization_comparison(self, results: dict, f):
        """Write optimization comparison to file"""
        f.write("Plot.A - Optimization Comparison\n")
        f.write("-" * 50 + "\n")
        
        optimizations = ['Null', 'Skipping', 'Thresholding', 'EarlyStopping']
        
        f.write(f"{'Optimization':<15} {'Query Time':<12} {'Creation Time':<15}\n")
        f.write("-" * 42 + "\n")
        
        for optim in optimizations:
            matching_results = [v for k, v in results.items() if optim in k and 'TFIDF' in k and 'CUSTOM' in k and 'NONE' in k and 'TERMatat' in k]
            if matching_results:
                result = matching_results[0]
                f.write(f"{optim:<15} {result['avg_query_time']:<12.4f} "
                       f"{result['index_creation_time']:<15.4f}\n")
        f.write("\n")

def main():
    """
    Main function for minimal benchmarking
    """
    print("Starting Minimal SelfIndex Benchmarking System")
    print("(This version works without matplotlib and other optional dependencies)")
    
    # Initialize data loader
    try:
        data_loader = DataLoader("data_2")
    except FileNotFoundError:
        print("data_2 directory not found. Creating sample data for demo...")
        # Create minimal sample data
        sample_docs = []
        for i in range(50):
            doc = {
                'id': str(i),
                'title': f'Sample Document {i}',
                'text': f'This is sample document {i} with some text about various topics like politics, technology, science, and society. It contains multiple sentences to provide reasonable content for indexing.',
                'url': f'http://example.com/doc{i}'
            }
            doc_content = json.dumps(doc)
            sample_docs.append((doc['id'], doc_content))
        
        # Create a mock data loader
        class MockDataLoader:
            def load_batch_files(self, max_batches=None):
                return iter(sample_docs)
            
            def get_sample_queries(self):
                return [
                    "sample document text",
                    "politics technology science",
                    "society topics various",
                    "content indexing multiple",
                    "sentences provide reasonable"
                ]
        
        data_loader = MockDataLoader()
    
    # Initialize benchmark
    benchmark = MinimalBenchmark(data_loader)
    
    # Run benchmarks with fewer documents for faster testing
    print("Running benchmarks...")
    results = benchmark.run_benchmarks(max_docs=100)
    
    # Save results
    results_path = Path("minimal_benchmark_results.json")
    with open(results_path, 'w') as f:
        # Convert results to JSON-serializable format
        json_results = {}
        for k, v in results.items():
            if 'error' not in v:
                json_results[k] = {
                    'index_creation_time': v['index_creation_time'],
                    'avg_query_time': v['avg_query_time'],
                    'avg_results_count': v['avg_results_count'],
                    'total_documents': v['total_documents'],
                    'vocabulary_size': v['vocabulary_size'],
                    'config_description': v['config']['description']
                }
            else:
                json_results[k] = {'error': v['error']}
        
        json.dump(json_results, f, indent=2)
    
    print(f"Results saved to {results_path}")
    
    # Generate text report instead of plots
    print("Generating text report...")
    benchmark.generate_text_report(results)
    
    # Print summary
    print("\n=== BENCHMARK SUMMARY ===")
    valid_results = [v for v in results.values() if 'error' not in v]
    error_results = [v for v in results.values() if 'error' in v]
    
    if valid_results:
        avg_creation_time = sum(r['index_creation_time'] for r in valid_results) / len(valid_results)
        avg_query_time = sum(r['avg_query_time'] for r in valid_results) / len(valid_results)
        
        print(f"Total configurations tested: {len(results)}")
        print(f"Successful configurations: {len(valid_results)}")
        print(f"Failed configurations: {len(error_results)}")
        print(f"Average index creation time: {avg_creation_time:.4f} seconds")
        print(f"Average query time: {avg_query_time:.4f} seconds")
        
        # Find best performing configurations
        best_creation = min(valid_results, key=lambda x: x['index_creation_time'])
        best_query = min(valid_results, key=lambda x: x['avg_query_time'])
        
        print(f"\nBest index creation time: {best_creation['config']['description']} ({best_creation['index_creation_time']:.4f}s)")
        print(f"Best query time: {best_query['config']['description']} ({best_query['avg_query_time']:.4f}s)")
        
        # Show vocabulary size analysis
        vocab_sizes = [r['vocabulary_size'] for r in valid_results]
        avg_vocab = sum(vocab_sizes) / len(vocab_sizes)
        print(f"Average vocabulary size: {avg_vocab:.0f} terms")
    else:
        print("No successful configurations found!")
        if error_results:
            print("Errors encountered:")
            for error in error_results:
                print(f"  - {error['error']}")
    
    print("\nFiles generated:")
    print("- minimal_benchmark_results.json: Raw benchmark data")
    print("- benchmark_report.txt: Human-readable report")
    print("- indices/: Directory containing persisted index files")

if __name__ == "__main__":
    main()
