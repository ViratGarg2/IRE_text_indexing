# SelfIndex: A Comprehensive Indexing System

A sophisticated information retrieval indexing system implemented from scratch with multiple configuration options for research and benchmarking purposes.

## Overview

SelfIndex is a flexible indexing system that implements various information retrieval techniques with configurable components:

- **Index Types**: Boolean, Word Count, TF-IDF
- **Storage Options**: Custom (pickle/JSON), SQLite, Redis, RocksDB
- **Compression**: None, Delta Encoding, Library-based (zlib)
- **Query Processing**: Term-at-a-time, Document-at-a-time
- **Optimizations**: Skip lists, Thresholding, Early stopping

## Features

✅ **Multiple Index Types**
- Boolean indexing with document IDs and position IDs
- Word count-based ranking
- TF-IDF scoring for relevance ranking

✅ **Flexible Storage Backends**
- Custom storage using Python's pickle and JSON
- SQLite database with optimized schema
- Redis for in-memory caching (optional)
- RocksDB for high-performance disk storage (optional)

✅ **Compression Support**
- No compression (baseline)
- Delta encoding for postings lists
- Zlib compression for space efficiency

✅ **Query Processing Engines**
- Term-at-a-time processing
- Document-at-a-time processing

✅ **Performance Optimizations**
- Skip list structures for faster intersection
- Query result thresholding
- Early stopping for large result sets

✅ **Persistent Storage**
- All indices are stored on disk and survive program termination
- Efficient loading and saving mechanisms
- Index update and deletion capabilities

## Project Structure

```
├── index_base.py           # Abstract base class with enums
├── self_index.py          # Main SelfIndex implementation
├── demo.py               # Simple demonstration script
├── benchmark_system.py   # Full benchmarking with plots
├── minimal_benchmark.py  # Benchmarking without dependencies
├── requirements.txt      # Optional dependencies
├── data_2/              # Your Wikipedia data files
├── indices/             # Generated index files (created automatically)
└── plots/               # Benchmark plots (created by benchmark_system.py)
```

## Quick Start

### 1. Basic Demo (No Dependencies Required)

```bash
python demo.py
```

This runs a comprehensive demo showing:
- Different index configurations
- Index creation and querying
- Performance comparisons
- Persistence testing

### 2. Minimal Benchmarking

```bash
python minimal_benchmark.py
```

Runs benchmarks without requiring matplotlib or other optional dependencies. Generates:
- `minimal_benchmark_results.json`: Raw benchmark data
- `benchmark_report.txt`: Human-readable analysis

### 3. Full Benchmarking (With Plots)

Install optional dependencies:
```bash
pip install matplotlib pandas
```

Then run:
```bash
python benchmark_system.py
```

Generates comprehensive performance plots in the `plots/` directory.

## Configuration Options

The system uses a versioning scheme: `SelfIndex-v1.xyziq` where:

- **x**: Information type (1=Boolean, 2=WordCount, 3=TF-IDF)
- **y**: Datastore (1=Custom, 2=DB1/SQLite, 3=DB2/Redis/RocksDB)
- **z**: Compression (0=None, 1=Code, 2=CLib)
- **i**: Optimization (0=None, sp=Skipping, th=Thresholding, es=EarlyStopping)
- **q**: Query processing (T=Term-at-a-time, D=Document-at-a-time)

### Example Configurations

```python
from self_index import SelfIndex

# Boolean index with custom storage
index1 = SelfIndex('SelfIndex', 'BOOLEAN', 'CUSTOM', 'TERMatat', 'NONE', 'Null')

# TF-IDF index with SQLite and skip list optimization
index2 = SelfIndex('SelfIndex', 'TFIDF', 'DB1', 'TERMatat', 'NONE', 'Skipping')

# Word count index with compression and document-at-a-time processing
index3 = SelfIndex('SelfIndex', 'WORDCOUNT', 'CUSTOM', 'DOCatat', 'CODE', 'Null')
```

## Data Format

The system expects data in the `data_2/` directory with JSON files containing:

```json
{
  "rows": [
    {
      "row": {
        "id": "document_id",
        "title": "Document Title",
        "text": "Document content...",
        "url": "http://example.com"
      }
    }
  ]
}
```

## API Usage

### Creating an Index

```python
from self_index import SelfIndex

# Create index instance
index = SelfIndex('SelfIndex', 'TFIDF', 'CUSTOM', 'TERMatat', 'NONE', 'Null')

# Prepare documents (list of tuples: document_id, content)
documents = [
    ("doc1", '{"title": "Sample", "text": "Sample document text"}'),
    ("doc2", '{"title": "Another", "text": "Another document"}')
]

# Create index
index.create_index("my_index", documents)

# Query the index
results = index.query("sample document")
print(results)  # JSON string with results
```

### Loading a Saved Index

```python
# Create new index instance
index = SelfIndex('SelfIndex', 'TFIDF', 'CUSTOM', 'TERMatat', 'NONE', 'Null')

# Load previously saved index
index.load_index("indices/my_index_SelfIndex_i3d1c0qTo0_inverted.pkl")

# Query loaded index
results = index.query("your query here")
```

### Index Management

```python
# List all indices
indices = index.list_indices()

# List files in an index
files = index.list_indexed_files("my_index")

# Update index (remove and add documents)
index.update_index("my_index", remove_files=[], add_files=new_documents)

# Delete index
index.delete_index("my_index")

# Get index statistics
stats = index.get_index_stats()
print(f"Total documents: {stats['total_documents']}")
print(f"Vocabulary size: {stats['vocabulary_size']}")
```

## Benchmark Results

The benchmarking system generates performance comparisons across different configurations:

### Plot.C - Information Indexing Comparison
- Boolean vs Word Count vs TF-IDF indexing
- Measures: Index creation time, query time, vocabulary size

### Plot.A - Datastore Comparison  
- Custom storage vs SQLite performance
- Measures: Index creation and query performance

### Plot.AB - Compression Comparison
- No compression vs Delta encoding
- Measures: Index size, creation time, query performance

### Plot.AC - Query Processing Comparison
- Term-at-a-time vs Document-at-a-time processing
- Measures: Query performance and result quality

## Performance Characteristics

**Index Creation:**
- Boolean: Fastest creation, largest index size
- Word Count: Moderate creation time and size
- TF-IDF: Slower creation, best query performance

**Query Processing:**
- Term-at-a-time: Better for conjunctive queries
- Document-at-a-time: Better for disjunctive queries

**Storage Backends:**
- Custom: Fastest for small indices
- SQLite: Better for large indices with complex queries
- Redis: Best for high-frequency querying (if available)
- RocksDB: Best for very large indices (if available)

## Dependencies

**Core (Required):**
- Python 3.7+
- Standard library only (json, pickle, sqlite3, pathlib, collections, re, math, time, os)

**Optional (for enhanced features):**
- `matplotlib>=3.5.0` - For benchmark plotting
- `redis>=4.0.0` - For Redis datastore
- `rocksdb>=0.8.0` - For RocksDB datastore  
- `pandas>=1.3.0` - For data analysis in benchmarks

## Architecture

### Class Hierarchy
```
IndexBase (Abstract)
    ├── Configuration enums (IndexInfo, DataStore, etc.)
    └── SelfIndex (Concrete implementation)
        ├── Storage backends (Custom, SQLite, Redis, RocksDB)
        ├── Compression methods (None, Delta, Zlib)
        ├── Query processors (Term-at-a-time, Document-at-a-time)
        └── Optimizations (Skip lists, Thresholding, Early stopping)
```

### Data Structures
- Inverted index: `term -> [(doc_id, positions, tf, tf_idf)]`
- Document metadata: `doc_id -> {title, url, length}`
- Skip lists: `term -> {position -> {doc_id, next_skip}}`

## Extending the System

### Adding New Index Types
1. Add new enum value to `IndexInfo` in `index_base.py`
2. Implement scoring logic in `_compute_tf_idf()` method
3. Update query processing methods

### Adding New Storage Backends
1. Add new enum value to `DataStore` in `index_base.py`
2. Implement storage methods in `SelfIndex` class:
   - `_save_to_new_backend()`
   - `_load_from_new_backend()`

### Adding New Optimizations
1. Add new enum value to `Optimizations` in `index_base.py`
2. Implement optimization logic in query processing methods

## Troubleshooting

**Error: "data_2 directory not found"**
- Ensure your Wikipedia data is in the `data_2/` directory
- Or run `demo.py` which creates sample data automatically

**Error: "Redis/RocksDB not available"**
- Install optional dependencies: `pip install redis rocksdb`
- Or use `DataStore.CUSTOM` or `DataStore.DB1` instead

**Poor query performance:**
- Try TF-IDF indexing instead of Boolean
- Enable skip list optimization
- Use appropriate query processing method for your query types

**Large index files:**
- Enable compression (`Compression.CODE` or `Compression.CLIB`)
- Consider using SQLite storage for better space efficiency

## License

This project is created for educational and research purposes. Feel free to use and modify as needed.

## Contributing

This is a research implementation. Suggestions for improvements:
- Additional compression algorithms
- More sophisticated query processing
- Advanced optimization techniques
- Support for additional storage backends
- Improved benchmarking metrics
