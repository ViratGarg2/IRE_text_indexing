import json
import os
from pathlib import Path
from typing import List, Tuple, Iterator
from self_index import SelfIndex
import time
import matplotlib.pyplot as plt
import pandas as pd
from collections import defaultdict

class DataLoader:
    """
    Data loader for Wikipedia data in data_2 directory
    """
    
    def __init__(self, data_dir: str = "data_2"):
        self.data_dir = Path(data_dir)
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory {data_dir} not found")
    
    def load_batch_files(self, max_batches: int = None) -> Iterator[Tuple[str, str]]:
        """
        Load data from batch files in data_2 directory
        
        Args:
            max_batches: Maximum number of batch files to process (None for all)
            
        Yields:
            Tuple of (document_id, document_content)
        """
        batch_files = sorted([f for f in self.data_dir.glob("batch_*.json")])
        
        if max_batches:
            batch_files = batch_files[:max_batches]
        
        doc_count = 0
        for batch_file in batch_files:
            print(f"Loading {batch_file.name}...")
            
            with open(batch_file, 'r', encoding='utf-8') as f:
                try:
                    batch_data = json.load(f)
                    
                    if 'rows' in batch_data:
                        for row_data in batch_data['rows']:
                            if 'row' in row_data:
                                row = row_data['row']
                                doc_id = row.get('id', f"doc_{doc_count}")
                                
                                # Combine title and text for indexing
                                title = row.get('title', '')
                                text = row.get('text', '')
                                url = row.get('url', '')
                                
                                # Create document content as JSON
                                doc_content = json.dumps({
                                    'id': doc_id,
                                    'title': title,
                                    'text': text,
                                    'url': url
                                })
                                
                                yield (doc_id, doc_content)
                                doc_count += 1
                
                except json.JSONDecodeError as e:
                    print(f"Error reading {batch_file}: {e}")
                    continue
        
        print(f"Loaded {doc_count} documents total")
    
    def get_sample_queries(self) -> List[str]:
        """
        Generate sample queries for testing
        """
        return [
            "anarchism political philosophy",
            "government authority state",
            "revolution social change",
            "capitalism economics system",
            "freedom liberty individual",
            "democracy political system",
            "socialism collectivism",
            "violence protest direct action",
            "education school learning",
            "art culture society"
        ]

class IndexBenchmark:
    """
    Benchmark different indexing configurations
    """
    
    def __init__(self, data_loader: DataLoader):
        self.data_loader = data_loader
        self.results = defaultdict(dict)
    
    def create_index_configurations(self) -> List[dict]:
        """
        Create different index configurations to test
        """
        configs = []
        
        # Plot.C - Different information indexed (x=1,2,3)
        info_types = ['BOOLEAN', 'WORDCOUNT', 'TFIDF']
        
        # Plot.A - Different datastore choices (y=1,2)
        datastores = ['CUSTOM', 'DB1']  # DB2 requires external dependencies
        
        # Plot.AB - Compression methods (z=1,2)
        compressions = ['NONE', 'CODE']  # CLIB requires zlib
        
        # Query processing methods
        query_procs = ['TERMatat', 'DOCatat']
        
        # Optimizations
        optimizations = ['Null', 'Skipping', 'Thresholding', 'EarlyStopping']
        
        # Generate basic configurations for Plot.C
        for info in info_types:
            config = {
                'core': 'SelfIndex',
                'info': info,
                'dstore': 'CUSTOM',
                'qproc': 'TERMatat',
                'compr': 'NONE',
                'optim': 'Null',
                'description': f'Plot.C x={info_types.index(info)+1} - {info} indexing'
            }
            configs.append(config)
        
        # Generate configurations for Plot.A (datastore comparison)
        for dstore in datastores:
            config = {
                'core': 'SelfIndex',
                'info': 'TFIDF',
                'dstore': dstore,
                'qproc': 'TERMatat',
                'compr': 'NONE',
                'optim': 'Null',
                'description': f'Plot.A y={datastores.index(dstore)+1} - {dstore} datastore'
            }
            configs.append(config)
        
        # Generate configurations for Plot.AB (compression)
        for compr in compressions:
            config = {
                'core': 'SelfIndex',
                'info': 'TFIDF',
                'dstore': 'CUSTOM',
                'qproc': 'TERMatat',
                'compr': compr,
                'optim': 'Null',
                'description': f'Plot.AB z={compressions.index(compr)+1} - {compr} compression'
            }
            configs.append(config)
        
        # Generate configurations for query processing
        for qproc in query_procs:
            config = {
                'core': 'SelfIndex',
                'info': 'TFIDF',
                'dstore': 'CUSTOM',
                'qproc': qproc,
                'compr': 'NONE',
                'optim': 'Null',
                'description': f'Plot.AC q={qproc} - {qproc} query processing'
            }
            configs.append(config)
        
        # Generate configurations for optimizations
        for optim in optimizations[1:]:  # Skip 'Null' as it's the baseline
            config = {
                'core': 'SelfIndex',
                'info': 'TFIDF',
                'dstore': 'CUSTOM',
                'qproc': 'TERMatat',
                'compr': 'NONE',
                'optim': optim,
                'description': f'Plot.A i={optim} optimization'
            }
            configs.append(config)
        
        return configs
    
    def benchmark_configuration(self, config: dict, max_docs: int = 1000) -> dict:
        """
        Benchmark a single index configuration
        """
        print(f"\nBenchmarking: {config['description']}")
        
        # Create index
        try:
            index = SelfIndex(**{k: v for k, v in config.items() if k != 'description'})
        except Exception as e:
            print(f"Error creating index: {e}")
            return {'error': str(e)}
        
        # Load data
        documents = list(self.data_loader.load_batch_files(max_batches=3))[:max_docs]
        
        # Measure index creation time
        start_time = time.time()
        try:
            index_id = f"test_{config['info']}_{config['dstore']}_{config['compr']}"
            index.create_index(index_id, documents)
            index_creation_time = time.time() - start_time
        except Exception as e:
            print(f"Error creating index: {e}")
            return {'error': str(e)}
        
        # Get index statistics
        try:
            stats = index.get_index_stats()
        except Exception as e:
            print(f"Error getting stats: {e}")
            stats = {}
        
        # Measure query performance
        queries = self.data_loader.get_sample_queries()
        query_times = []
        results_counts = []
        
        for query in queries:
            start_time = time.time()
            try:
                results = index.query(query)
                query_time = time.time() - start_time
                
                # Parse results to count
                result_data = json.loads(results)
                result_count = result_data.get('total_results', 0)
                
                query_times.append(query_time)
                results_counts.append(result_count)
            except Exception as e:
                print(f"Error processing query '{query}': {e}")
                query_times.append(float('inf'))
                results_counts.append(0)
        
        # Calculate metrics
        avg_query_time = sum(query_times) / len(query_times) if query_times else 0
        avg_results = sum(results_counts) / len(results_counts) if results_counts else 0
        
        # Cleanup
        try:
            index.delete_index(index_id)
        except:
            pass
        
        benchmark_result = {
            'config': config,
            'index_creation_time': index_creation_time,
            'avg_query_time': avg_query_time,
            'avg_results_count': avg_results,
            'total_documents': len(documents),
            'vocabulary_size': stats.get('vocabulary_size', 0),
            'index_size_estimate': stats.get('vocabulary_size', 0) * len(documents) * 0.1,  # Rough estimate
            'stats': stats
        }
        
        return benchmark_result
    
    def run_benchmarks(self, max_docs: int = 1000) -> dict:
        """
        Run benchmarks on all configurations
        """
        configs = self.create_index_configurations()
        results = {}
        
        print(f"Running benchmarks on {len(configs)} configurations with {max_docs} documents")
        
        for i, config in enumerate(configs):
            print(f"\nProgress: {i+1}/{len(configs)}")
            config_key = f"{config['info']}_{config['dstore']}_{config['compr']}_{config['qproc']}_{config['optim']}"
            results[config_key] = self.benchmark_configuration(config, max_docs)
        
        return results
    
    def generate_plots(self, results: dict, output_dir: str = "plots"):
        """
        Generate comparison plots
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Filter out error results
        valid_results = {k: v for k, v in results.items() if 'error' not in v}
        
        if not valid_results:
            print("No valid results to plot")
            return
        
        # Plot.C - Information indexing comparison
        self._plot_information_comparison(valid_results, output_path)
        
        # Plot.A - Datastore comparison
        self._plot_datastore_comparison(valid_results, output_path)
        
        # Plot.AB - Compression comparison
        self._plot_compression_comparison(valid_results, output_path)
        
        # Query processing comparison
        self._plot_query_processing_comparison(valid_results, output_path)
    
    def _plot_information_comparison(self, results: dict, output_path: Path):
        """Plot comparison of different information indexing methods"""
        info_types = ['BOOLEAN', 'WORDCOUNT', 'TFIDF']
        metrics = []
        
        for info_type in info_types:
            matching_results = [v for k, v in results.items() if info_type in k and 'CUSTOM' in k and 'NONE' in k]
            if matching_results:
                result = matching_results[0]
                metrics.append({
                    'type': info_type,
                    'creation_time': result['index_creation_time'],
                    'query_time': result['avg_query_time'],
                    'vocabulary_size': result['vocabulary_size']
                })
        
        if not metrics:
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Index creation time
        types = [m['type'] for m in metrics]
        creation_times = [m['creation_time'] for m in metrics]
        axes[0].bar(types, creation_times)
        axes[0].set_title('Index Creation Time')
        axes[0].set_ylabel('Time (seconds)')
        
        # Query time
        query_times = [m['query_time'] for m in metrics]
        axes[1].bar(types, query_times)
        axes[1].set_title('Average Query Time')
        axes[1].set_ylabel('Time (seconds)')
        
        # Vocabulary size
        vocab_sizes = [m['vocabulary_size'] for m in metrics]
        axes[2].bar(types, vocab_sizes)
        axes[2].set_title('Vocabulary Size')
        axes[2].set_ylabel('Number of terms')
        
        plt.tight_layout()
        plt.savefig(output_path / 'plot_c_information_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_datastore_comparison(self, results: dict, output_path: Path):
        """Plot comparison of different datastores"""
        datastores = ['CUSTOM', 'DB1']
        metrics = []
        
        for dstore in datastores:
            matching_results = [v for k, v in results.items() if dstore in k and 'TFIDF' in k and 'NONE' in k]
            if matching_results:
                result = matching_results[0]
                metrics.append({
                    'datastore': dstore,
                    'creation_time': result['index_creation_time'],
                    'query_time': result['avg_query_time']
                })
        
        if not metrics:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        
        # Index creation time
        datastores_list = [m['datastore'] for m in metrics]
        creation_times = [m['creation_time'] for m in metrics]
        axes[0].bar(datastores_list, creation_times)
        axes[0].set_title('Index Creation Time by Datastore')
        axes[0].set_ylabel('Time (seconds)')
        
        # Query time
        query_times = [m['query_time'] for m in metrics]
        axes[1].bar(datastores_list, query_times)
        axes[1].set_title('Average Query Time by Datastore')
        axes[1].set_ylabel('Time (seconds)')
        
        plt.tight_layout()
        plt.savefig(output_path / 'plot_a_datastore_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_compression_comparison(self, results: dict, output_path: Path):
        """Plot comparison of compression methods"""
        compressions = ['NONE', 'CODE']
        metrics = []
        
        for compr in compressions:
            matching_results = [v for k, v in results.items() if compr in k and 'TFIDF' in k and 'CUSTOM' in k]
            if matching_results:
                result = matching_results[0]
                metrics.append({
                    'compression': compr,
                    'creation_time': result['index_creation_time'],
                    'query_time': result['avg_query_time'],
                    'index_size': result['index_size_estimate']
                })
        
        if not metrics:
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Index creation time
        compressions_list = [m['compression'] for m in metrics]
        creation_times = [m['creation_time'] for m in metrics]
        axes[0].bar(compressions_list, creation_times)
        axes[0].set_title('Index Creation Time by Compression')
        axes[0].set_ylabel('Time (seconds)')
        
        # Query time
        query_times = [m['query_time'] for m in metrics]
        axes[1].bar(compressions_list, query_times)
        axes[1].set_title('Average Query Time by Compression')
        axes[1].set_ylabel('Time (seconds)')
        
        # Index size
        index_sizes = [m['index_size'] for m in metrics]
        axes[2].bar(compressions_list, index_sizes)
        axes[2].set_title('Estimated Index Size by Compression')
        axes[2].set_ylabel('Size estimate')
        
        plt.tight_layout()
        plt.savefig(output_path / 'plot_ab_compression_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_query_processing_comparison(self, results: dict, output_path: Path):
        """Plot comparison of query processing methods"""
        query_procs = ['TERMatat', 'DOCatat']
        metrics = []
        
        for qproc in query_procs:
            matching_results = [v for k, v in results.items() if qproc in k and 'TFIDF' in k and 'CUSTOM' in k]
            if matching_results:
                result = matching_results[0]
                metrics.append({
                    'query_proc': qproc,
                    'query_time': result['avg_query_time'],
                    'results_count': result['avg_results_count']
                })
        
        if not metrics:
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        
        # Query time
        query_procs_list = [m['query_proc'] for m in metrics]
        query_times = [m['query_time'] for m in metrics]
        axes[0].bar(query_procs_list, query_times)
        axes[0].set_title('Average Query Time by Processing Method')
        axes[0].set_ylabel('Time (seconds)')
        
        # Results count
        results_counts = [m['results_count'] for m in metrics]
        axes[1].bar(query_procs_list, results_counts)
        axes[1].set_title('Average Results Count by Processing Method')
        axes[1].set_ylabel('Number of results')
        
        plt.tight_layout()
        plt.savefig(output_path / 'plot_ac_query_processing_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()

def main():
    """
    Main function to run the benchmarking
    """
    print("Starting SelfIndex Benchmarking System")
    
    # Initialize data loader
    data_loader = DataLoader("data_2")
    
    # Initialize benchmark
    benchmark = IndexBenchmark(data_loader)
    
    # Run benchmarks with a subset of documents for testing
    print("Running benchmarks...")
    results = benchmark.run_benchmarks(max_docs=500)  # Use 500 docs for faster testing
    
    # Save results
    results_path = Path("benchmark_results.json")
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
    
    # Generate plots
    print("Generating plots...")
    benchmark.generate_plots(results)
    print("Plots saved to 'plots' directory")
    
    # Print summary
    print("\n=== BENCHMARK SUMMARY ===")
    valid_results = [v for v in results.values() if 'error' not in v]
    if valid_results:
        avg_creation_time = sum(r['index_creation_time'] for r in valid_results) / len(valid_results)
        avg_query_time = sum(r['avg_query_time'] for r in valid_results) / len(valid_results)
        
        print(f"Total configurations tested: {len(results)}")
        print(f"Successful configurations: {len(valid_results)}")
        print(f"Average index creation time: {avg_creation_time:.4f} seconds")
        print(f"Average query time: {avg_query_time:.4f} seconds")
        
        # Find best performing configurations
        best_creation = min(valid_results, key=lambda x: x['index_creation_time'])
        best_query = min(valid_results, key=lambda x: x['avg_query_time'])
        
        print(f"\nBest index creation time: {best_creation['config']['description']} ({best_creation['index_creation_time']:.4f}s)")
        print(f"Best query time: {best_query['config']['description']} ({best_query['avg_query_time']:.4f}s)")

if __name__ == "__main__":
    main()
