#!/usr/bin/env python3
"""
Simple demo script to test the SelfIndex system without external dependencies
"""

import json
import time
from pathlib import Path
from self_index import SelfIndex
from benchmark_system import DataLoader

def demo_basic_functionality():
    """
    Demonstrate basic indexing functionality
    """
    print("=== SelfIndex Demo ===\n")
    
    # Test different configurations
    configs = [
        {
            'core': 'SelfIndex',
            'info': 'WORDCOUNT',
            'dstore': 'CUSTOM',
            'qproc': 'TERMatat',
            'compr': 'NONE',
            'optim': 'Null',
            'description': 'Boolean Index with Custom Storage'
        },
        {
            'core': 'SelfIndex',
            'info': 'WORDCOUNT',
            'dstore': 'CUSTOM',
            'qproc': 'TERMatat',
            'compr': 'NONE',
            'optim': 'Null',
            'description': 'Word Count Index with Custom Storage'
        },
        {
            'core': 'SelfIndex',
            'info': 'TFIDF',
            'dstore': 'CUSTOM',
            'qproc': 'TERMatat',
            'compr': 'NONE',
            'optim': 'Null',
            'description': 'TF-IDF Index with Custom Storage'
        },
        {
            'core': 'SelfIndex',
            'info': 'TFIDF',
            'dstore': 'DB1',
            'qproc': 'TERMatat',
            'compr': 'NONE',
            'optim': 'Null',
            'description': 'TF-IDF Index with SQLite Storage'
        },
        {
            'core': 'SelfIndex',
            'info': 'TFIDF',
            'dstore': 'CUSTOM',
            'qproc': 'DOCatat',
            'compr': 'NONE',
            'optim': 'Null',
            'description': 'TF-IDF Index with Document-at-a-time Query Processing'
        },
        {
            'core': 'SelfIndex',
            'info': 'TFIDF',
            'dstore': 'CUSTOM',
            'qproc': 'TERMatat',
            'compr': 'CODE',
            'optim': 'Null',
            'description': 'TF-IDF Index with Delta Compression'
        },
        {
            'core': 'SelfIndex',
            'info': 'TFIDF',
            'dstore': 'CUSTOM',
            'qproc': 'TERMatat',
            'compr': 'NONE',
            'optim': 'Skipping',
            'description': 'TF-IDF Index with Skip List Optimization'
        }
    ]
    
    # Load sample data
    try:
        data_loader = DataLoader("data_2")
        # Load first 100 documents for demo
        documents = list(data_loader.load_batch_files(max_batches=100000))[:100000]
        print(f"Loaded {len(documents)} documents for demo\n")
    except FileNotFoundError:
        print("data_2 directory not found. Using sample documents.")
        documents = create_sample_documents()
    
    # Test queries
    test_queries = [
        "Abortion",
        "revolution social change",
        "freedom liberty rights",
        "education system learning",
        "technology innovation"
    ]
    
    results_summary = []
    
    for i, config in enumerate(configs):
        print(f"Testing Configuration {i+1}/{len(configs)}: {config['description']}")
        print("-" * 60)
        
        try:
            # Create index
            index = SelfIndex(**{k: v for k, v in config.items() if k != 'description'})
            print(f"Index identifier: {index.identifier_short}")
            
            # Measure index creation time
            start_time = time.time()
            index_id = f"demo_{i}"
            index.create_index(index_id, documents)
            creation_time = time.time() - start_time
            
            # Get index statistics
            stats = index.get_index_stats()
            print(f"Index created in {creation_time:.4f} seconds")
            print(f"Total documents: {stats['total_documents']}")
            print(f"Vocabulary size: {stats['vocabulary_size']}")
            print(f"Average document length: {stats['average_doc_length']:.2f}")
            
            # Test queries
            print("\nQuery Results:")
            query_times = []
            
            for query in test_queries[:3]:  # Test first 3 queries
                start_time = time.time()
                results = index.query(query)
                query_time = time.time() - start_time
                query_times.append(query_time)
                
                # Parse results
                result_data = json.loads(results)
                result_count = result_data['total_results']
                
                print(f"  Query: '{query}' -> {result_count} results in {query_time:.4f}s")
                
                # Show top 3 results
                if result_data['results']:
                    for j, result in enumerate(result_data['results'][:3]):
                        title = result.get('title', 'No title')[:50]
                        score = result.get('score', 0)
                        print(f"    {j+1}. {title}... (score: {score:.4f})")
            
            avg_query_time = sum(query_times) / len(query_times)
            print(f"Average query time: {avg_query_time:.4f} seconds")
            
            # Store results for summary
            results_summary.append({
                'config': config['description'],
                'creation_time': creation_time,
                'avg_query_time': avg_query_time,
                'vocabulary_size': stats['vocabulary_size'],
                'total_docs': stats['total_documents']
            })
            
            # Cleanup
            index.delete_index(index_id)
            print("Index cleaned up successfully")
            
        except Exception as e:
            print(f"Error testing configuration: {e}")
            results_summary.append({
                'config': config['description'],
                'error': str(e)
            })
        
        print("\n" + "="*80 + "\n")
    
    # Print summary
    print("DEMO SUMMARY")
    print("="*80)
    print(f"{'Configuration':<50} {'Creation Time':<15} {'Query Time':<12} {'Vocab Size':<10}")
    print("-" * 87)
    
    for result in results_summary:
        if 'error' not in result:
            print(f"{result['config'][:48]:<50} {result['creation_time']:<15.4f} {result['avg_query_time']:<12.4f} {result['vocabulary_size']:<10}")
        else:
            print(f"{result['config'][:48]:<50} {'ERROR':<15} {'ERROR':<12} {'ERROR':<10}")
    
    # Find best performers
    valid_results = [r for r in results_summary if 'error' not in r]
    if valid_results:
        best_creation = min(valid_results, key=lambda x: x['creation_time'])
        best_query = min(valid_results, key=lambda x: x['avg_query_time'])
        
        print(f"\nBest index creation time: {best_creation['config']} ({best_creation['creation_time']:.4f}s)")
        print(f"Best query time: {best_query['config']} ({best_query['avg_query_time']:.4f}s)")

def create_sample_documents():
    """
    Create sample documents if data_2 is not available
    """
    print("Creating sample documents...")
    
    sample_docs = [
        {
            'id': '1',
            'title': 'Introduction to Political Philosophy',
            'text': 'Political philosophy is the study of government, addressing questions about the nature, scope, and legitimacy of public agents and policies. It explores concepts like justice, democracy, freedom, and authority.',
            'url': 'http://example.com/political-philosophy'
        },
        {
            'id': '2',
            'title': 'Revolution and Social Change',
            'text': 'Revolutions represent fundamental changes in political power and social structures. They often arise from widespread dissatisfaction with existing systems and can lead to dramatic transformations in society.',
            'url': 'http://example.com/revolution'
        },
        {
            'id': '3',
            'title': 'Freedom and Liberty',
            'text': 'Freedom and liberty are central concepts in political thought. They involve the absence of constraints and the ability to act according to one\'s will, within the bounds of law and social norms.',
            'url': 'http://example.com/freedom'
        },
        {
            'id': '4',
            'title': 'Education Systems',
            'text': 'Education systems vary widely across cultures and nations. They serve to transmit knowledge, skills, and values from one generation to the next, playing a crucial role in social development.',
            'url': 'http://example.com/education'
        },
        {
            'id': '5',
            'title': 'Technology and Innovation',
            'text': 'Technology and innovation drive economic growth and social progress. They involve the application of scientific knowledge to create new tools, processes, and solutions to human problems.',
            'url': 'http://example.com/technology'
        }
    ]
    
    documents = []
    for doc in sample_docs:
        doc_content = json.dumps(doc)
        documents.append((doc['id'], doc_content))
    
    return documents

def demo_persistence():
    """
    Demonstrate index persistence across program runs
    """
    print("\n=== Testing Index Persistence ===\n")
    
    # Create a simple document set
    documents = create_sample_documents()
    
    # Create and save index
    print("1. Creating and saving index...")
    index = SelfIndex('SelfIndex', 'TFIDF', 'CUSTOM', 'TERMatat', 'NONE', 'Null')
    index_id = "persistence_test"
    index.create_index(index_id, documents)
    
    # Query the index
    print("2. Querying original index...")
    results1 = index.query("political philosophy")
    result_data1 = json.loads(results1)
    print(f"   Found {result_data1['total_results']} results")
    
    # Save index location
    index_path = index.base_path / f"{index_id}_{index.identifier_short}_inverted.pkl"
    print(f"3. Index saved to: {index_path}")
    
    # Create new index instance and load
    print("4. Creating new index instance and loading saved index...")
    new_index = SelfIndex('SelfIndex', 'TFIDF', 'CUSTOM', 'TERMatat', 'NONE', 'Null')
    new_index.load_index(str(index_path))
    
    # Query the loaded index
    print("5. Querying loaded index...")
    results2 = new_index.query("political philosophy")
    result_data2 = json.loads(results2)
    print(f"   Found {result_data2['total_results']} results")
    
    # Compare results
    if result_data1['total_results'] == result_data2['total_results']:
        print("✓ Persistence test PASSED: Results match!")
    else:
        print("✗ Persistence test FAILED: Results don't match!")
    
    # Cleanup
    new_index.delete_index(index_id)
    print("6. Cleanup completed")

if __name__ == "__main__":
    # Run basic functionality demo
    demo_basic_functionality()
    
    # Test persistence
    demo_persistence()
    
    print("\nDemo completed successfully!")
    print("\nNext steps:")
    print("1. Install optional dependencies from requirements.txt for full benchmarking")
    print("2. Run 'python benchmark_system.py' for comprehensive benchmarks with plots")
    print("3. Examine the 'indices' directory to see persisted index files")
    print("4. Check 'plots' directory for performance comparison charts")
