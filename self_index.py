import json
import pickle
import os
import math
import sqlite3
import re
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Set, Any, Iterable
from pathlib import Path
import heapq
import time
try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

try:
    import rocksdb
    ROCKSDB_AVAILABLE = True
except ImportError:
    ROCKSDB_AVAILABLE = False

from index_base import IndexBase, IndexInfo, DataStore, Compression, QueryProc, Optimizations

class SelfIndex(IndexBase):
    """
    Self-implemented indexing system with various configurations
    """
    
    def __init__(self, core, info, dstore, qproc, compr, optim):
        super().__init__(core, info, dstore, qproc, compr, optim)
        self.index_info = IndexInfo[info]
        self.datastore = DataStore[dstore]
        self.compression = Compression[compr]
        self.query_proc = QueryProc[qproc]
        self.optimization = Optimizations[optim]
        
        # Index storage paths
        self.base_path = Path("indices")
        self.base_path.mkdir(exist_ok=True)
        
        # Index data structures
        self.inverted_index = defaultdict(list)  # term -> [(doc_id, positions, tf, tf_idf)]
        self.doc_frequencies = defaultdict(int)  # term -> df
        self.doc_lengths = {}  # doc_id -> length
        self.doc_metadata = {}  # doc_id -> {title, url, length}
        self.total_docs = 0
        self.vocabulary = set()
        
        # Skip list structures for optimization
        self.skip_lists = {}  # term -> skip list structure
        
        # Database connections for external datastores
        self.db_connection = None
        self.redis_client = None
        self.rocksdb_handle = None
        
        self._initialize_datastore()
    
    def _initialize_datastore(self):
        """Initialize the chosen datastore"""
        if self.datastore == DataStore.DB1:  # PostgreSQL/SQLite
            db_path = self.base_path / f"{self.identifier_short}.db"
            self.db_connection = sqlite3.connect(str(db_path))
            self._create_db_schema()
        elif self.datastore == DataStore.DB2:  # Redis/RocksDB
            if REDIS_AVAILABLE:
                try:
                    # Try Redis first
                    self.redis_client = redis.Redis(host='localhost', port=6379, db=0, decode_responses=True)
                    self.redis_client.ping()
                except:
                    self.redis_client = None
            
            if not self.redis_client and ROCKSDB_AVAILABLE:
                # Fallback to RocksDB
                rocksdb_path = str(self.base_path / f"{self.identifier_short}_rocksdb")
                opts = rocksdb.Options()
                opts.create_if_missing = True
                self.rocksdb_handle = rocksdb.DB(rocksdb_path, opts)
            elif not self.redis_client and not ROCKSDB_AVAILABLE:
                print(f"Warning: Neither Redis nor RocksDB available. Falling back to custom storage.")
                self.datastore = DataStore.CUSTOM
    
    def _create_db_schema(self):
        """Create database schema for SQLite storage"""
        cursor = self.db_connection.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS inverted_index (
                term TEXT,
                doc_id TEXT,
                positions TEXT,
                tf INTEGER,
                tf_idf REAL
            )
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS doc_metadata (
                doc_id TEXT PRIMARY KEY,
                title TEXT,
                url TEXT,
                length INTEGER
            )
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS doc_frequencies (
                term TEXT PRIMARY KEY,
                df INTEGER
            )
        ''')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_term ON inverted_index(term)')
        self.db_connection.commit()
    
    def _preprocess_text(self, text: str) -> List[str]:
        """Preprocess text into tokens"""
        # Simple tokenization and normalization
        text = text.lower()
        # Remove punctuation and split
        tokens = re.findall(r'\b[a-zA-Z]+\b', text)
        return tokens
    
    def _compute_tf_idf(self, tf: int, df: int, doc_length: int) -> float:
        """Compute TF-IDF score"""
        if self.index_info == IndexInfo.TFIDF:
            # TF-IDF calculation
            tf_normalized = tf / doc_length if doc_length > 0 else 0
            idf = math.log(self.total_docs / df) if df > 0 else 0
            return tf_normalized * idf
        elif self.index_info == IndexInfo.WORDCOUNT:
            return float(tf)
        else:  # BOOLEAN
            return 1.0 if tf > 0 else 0.0
    
    def _compress_postings(self, postings: List[int]) -> bytes:
        """Compress postings list based on compression method"""
        if self.compression == Compression.NONE:
            return pickle.dumps(postings)
        elif self.compression == Compression.CODE:
            # Simple delta encoding
            if not postings:
                return b''
            compressed = [postings[0]]
            for i in range(1, len(postings)):
                compressed.append(postings[i] - postings[i-1])
            return pickle.dumps(compressed)
        elif self.compression == Compression.CLIB:
            # Use zlib compression
            import zlib
            return zlib.compress(pickle.dumps(postings))
        return pickle.dumps(postings)
    
    def _decompress_postings(self, compressed_data: bytes) -> List[int]:
        """Decompress postings list"""
        if not compressed_data:
            return []
            
        if self.compression == Compression.NONE:
            return pickle.loads(compressed_data)
        elif self.compression == Compression.CODE:
            # Delta decoding
            compressed = pickle.loads(compressed_data)
            if not compressed:
                return []
            postings = [compressed[0]]
            for i in range(1, len(compressed)):
                postings.append(postings[-1] + compressed[i])
            return postings
        elif self.compression == Compression.CLIB:
            import zlib
            return pickle.loads(zlib.decompress(compressed_data))
        return pickle.loads(compressed_data)
    
    def _build_skip_list(self, postings: List[Tuple]) -> Dict:
        """Build skip list for faster intersection"""
        if self.optimization != Optimizations.Skipping:
            return {}
        
        skip_list = {}
        skip_distance = int(math.sqrt(len(postings))) if len(postings) > 0 else 1
        
        for i in range(0, len(postings), skip_distance):
            skip_list[i] = {
                'doc_id': postings[i][0],
                'next_skip': min(i + skip_distance, len(postings) - 1)
            }
        
        return skip_list
    
    def create_index(self, index_id: str, files: Iterable[Tuple[str, str]]) -> None:
        """Create index from files"""
        print(f"Creating index {index_id} with configuration: {self.identifier_long}")
        
        # Reset index structures
        self.inverted_index.clear()
        self.doc_frequencies.clear()
        self.doc_lengths.clear()
        self.doc_metadata.clear()
        self.total_docs = 0
        self.vocabulary.clear()
        
        # Process each file
        for file_id, content in files:
            self._process_document(file_id, content)
        
        # Compute final TF-IDF scores
        self._finalize_index()
        
        # Build skip lists if optimization is enabled
        if self.optimization == Optimizations.Skipping:
            self._build_skip_lists()
        
        # Save index to storage
        self._save_index_to_storage(index_id)
        
        print(f"Index created successfully. Total documents: {self.total_docs}, Vocabulary size: {len(self.vocabulary)}")
    
    def _process_document(self, doc_id: str, content: str):
        """Process a single document"""
        # Parse JSON content if it's a JSON string
        if isinstance(content, str):
            try:
                doc_data = json.loads(content)
                if 'text' in doc_data:
                    text = doc_data['text']
                    title = doc_data.get('title', '')
                    url = doc_data.get('url', '')
                else:
                    text = content
                    title = ''
                    url = ''
            except json.JSONDecodeError:
                text = content
                title = ''
                url = ''
        else:
            text = str(content)
            title = ''
            url = ''
        
        # Tokenize text
        tokens = self._preprocess_text(text)
        doc_length = len(tokens)
        
        # Store document metadata
        self.doc_metadata[doc_id] = {
            'title': title,
            'url': url,
            'length': doc_length
        }
        self.doc_lengths[doc_id] = doc_length
        self.total_docs += 1
        
        # Build term frequencies and positions
        term_positions = defaultdict(list)
        term_frequencies = Counter()
        
        for pos, token in enumerate(tokens):
            term_positions[token].append(pos)
            term_frequencies[token] += 1
            self.vocabulary.add(token)
        
        # Update inverted index
        for term, tf in term_frequencies.items():
            positions = term_positions[term]
            self.inverted_index[term].append((doc_id, positions, tf, 0.0))  # TF-IDF will be computed later
            self.doc_frequencies[term] += 1
    
    def _finalize_index(self):
        """Compute final TF-IDF scores and sort postings"""
        for term in self.inverted_index:
            df = self.doc_frequencies[term]
            postings = []
            
            for doc_id, positions, tf, _ in self.inverted_index[term]:
                doc_length = self.doc_lengths[doc_id]
                tf_idf = self._compute_tf_idf(tf, df, doc_length)
                postings.append((doc_id, positions, tf, tf_idf))
            
            # Sort by document ID for efficient intersection
            postings.sort(key=lambda x: x[0])
            self.inverted_index[term] = postings
    
    def _build_skip_lists(self):
        """Build skip lists for all terms"""
        for term in self.inverted_index:
            self.skip_lists[term] = self._build_skip_list(self.inverted_index[term])
    
    def _save_index_to_storage(self, index_id: str):
        """Save index to chosen datastore"""
        if self.datastore == DataStore.CUSTOM:
            self._save_to_custom_storage(index_id)
        elif self.datastore == DataStore.DB1:
            self._save_to_sqlite(index_id)
        elif self.datastore == DataStore.DB2:
            self._save_to_nosql(index_id)
    
    def _save_to_custom_storage(self, index_id: str):
        """Save index using custom storage (pickle/JSON)"""
        index_path = self.base_path / f"{index_id}_{self.identifier_short}"
        
        # Save inverted index
        with open(f"{index_path}_inverted.pkl", 'wb') as f:
            pickle.dump(dict(self.inverted_index), f)
        
        # Save metadata
        metadata = {
            'doc_frequencies': dict(self.doc_frequencies),
            'doc_lengths': self.doc_lengths,
            'doc_metadata': self.doc_metadata,
            'total_docs': self.total_docs,
            'vocabulary': list(self.vocabulary),
            'skip_lists': self.skip_lists
        }
        
        with open(f"{index_path}_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def _save_to_sqlite(self, index_id: str):
        """Save index to SQLite database"""
        cursor = self.db_connection.cursor()
        
        # Clear existing data
        cursor.execute("DELETE FROM inverted_index")
        cursor.execute("DELETE FROM doc_metadata")
        cursor.execute("DELETE FROM doc_frequencies")
        
        # Insert inverted index
        for term, postings in self.inverted_index.items():
            for doc_id, positions, tf, tf_idf in postings:
                cursor.execute(
                    "INSERT INTO inverted_index VALUES (?, ?, ?, ?, ?)",
                    (term, doc_id, json.dumps(positions), tf, tf_idf)
                )
        
        # Insert document metadata
        for doc_id, metadata in self.doc_metadata.items():
            cursor.execute(
                "INSERT INTO doc_metadata VALUES (?, ?, ?, ?)",
                (doc_id, metadata['title'], metadata['url'], metadata['length'])
            )
        
        # Insert document frequencies
        for term, df in self.doc_frequencies.items():
            cursor.execute(
                "INSERT INTO doc_frequencies VALUES (?, ?)",
                (term, df)
            )
        
        self.db_connection.commit()
    
    def _save_to_nosql(self, index_id: str):
        """Save index to Redis or RocksDB"""
        if self.redis_client:
            # Save to Redis
            for term, postings in self.inverted_index.items():
                key = f"{index_id}:term:{term}"
                self.redis_client.set(key, pickle.dumps(postings))
            
            # Save metadata
            self.redis_client.set(f"{index_id}:metadata", pickle.dumps({
                'doc_frequencies': dict(self.doc_frequencies),
                'doc_lengths': self.doc_lengths,
                'doc_metadata': self.doc_metadata,
                'total_docs': self.total_docs,
                'vocabulary': list(self.vocabulary)
            }))
        
        elif self.rocksdb_handle:
            # Save to RocksDB
            for term, postings in self.inverted_index.items():
                key = f"{index_id}:term:{term}".encode()
                self.rocksdb_handle.put(key, pickle.dumps(postings))
            
            # Save metadata
            metadata_key = f"{index_id}:metadata".encode()
            self.rocksdb_handle.put(metadata_key, pickle.dumps({
                'doc_frequencies': dict(self.doc_frequencies),
                'doc_lengths': self.doc_lengths,
                'doc_metadata': self.doc_metadata,
                'total_docs': self.total_docs,
                'vocabulary': list(self.vocabulary)
            }))
    
    def load_index(self, serialized_index_dump: str) -> None:
        """Load index from storage"""
        index_id = Path(serialized_index_dump).stem
        
        if self.datastore == DataStore.CUSTOM:
            self._load_from_custom_storage(serialized_index_dump)
        elif self.datastore == DataStore.DB1:
            self._load_from_sqlite()
        elif self.datastore == DataStore.DB2:
            self._load_from_nosql(index_id)
    
    def _load_from_custom_storage(self, index_path: str):
        """Load index from custom storage"""
        base_path = index_path.replace('_inverted.pkl', '').replace('_metadata.json', '')
        
        # Load inverted index
        with open(f"{base_path}_inverted.pkl", 'rb') as f:
            self.inverted_index = defaultdict(list, pickle.load(f))
        
        # Load metadata
        with open(f"{base_path}_metadata.json", 'r') as f:
            metadata = json.load(f)
            self.doc_frequencies = defaultdict(int, metadata['doc_frequencies'])
            self.doc_lengths = metadata['doc_lengths']
            self.doc_metadata = metadata['doc_metadata']
            self.total_docs = metadata['total_docs']
            self.vocabulary = set(metadata['vocabulary'])
            self.skip_lists = metadata.get('skip_lists', {})
    
    def _load_from_sqlite(self):
        """Load index from SQLite database"""
        cursor = self.db_connection.cursor()
        
        # Load inverted index
        cursor.execute("SELECT term, doc_id, positions, tf, tf_idf FROM inverted_index")
        for term, doc_id, positions_json, tf, tf_idf in cursor.fetchall():
            positions = json.loads(positions_json)
            self.inverted_index[term].append((doc_id, positions, tf, tf_idf))
        
        # Load document metadata
        cursor.execute("SELECT doc_id, title, url, length FROM doc_metadata")
        for doc_id, title, url, length in cursor.fetchall():
            self.doc_metadata[doc_id] = {'title': title, 'url': url, 'length': length}
            self.doc_lengths[doc_id] = length
        
        # Load document frequencies
        cursor.execute("SELECT term, df FROM doc_frequencies")
        for term, df in cursor.fetchall():
            self.doc_frequencies[term] = df
        
        self.total_docs = len(self.doc_metadata)
        self.vocabulary = set(self.inverted_index.keys())
    
    def _load_from_nosql(self, index_id: str):
        """Load index from Redis or RocksDB"""
        if self.redis_client:
            # Load from Redis
            metadata = pickle.loads(self.redis_client.get(f"{index_id}:metadata"))
            self.doc_frequencies = defaultdict(int, metadata['doc_frequencies'])
            self.doc_lengths = metadata['doc_lengths']
            self.doc_metadata = metadata['doc_metadata']
            self.total_docs = metadata['total_docs']
            self.vocabulary = set(metadata['vocabulary'])
            
            # Load inverted index
            for term in self.vocabulary:
                key = f"{index_id}:term:{term}"
                postings_data = self.redis_client.get(key)
                if postings_data:
                    self.inverted_index[term] = pickle.loads(postings_data)
        
        elif self.rocksdb_handle:
            # Load from RocksDB
            metadata_key = f"{index_id}:metadata".encode()
            metadata_data = self.rocksdb_handle.get(metadata_key)
            if metadata_data:
                metadata = pickle.loads(metadata_data)
                self.doc_frequencies = defaultdict(int, metadata['doc_frequencies'])
                self.doc_lengths = metadata['doc_lengths']
                self.doc_metadata = metadata['doc_metadata']
                self.total_docs = metadata['total_docs']
                self.vocabulary = set(metadata['vocabulary'])
                
                # Load inverted index
                for term in self.vocabulary:
                    key = f"{index_id}:term:{term}".encode()
                    postings_data = self.rocksdb_handle.get(key)
                    if postings_data:
                        self.inverted_index[term] = pickle.loads(postings_data)
    
    def query(self, query: str) -> str:
        """Process query and return results"""
        query_terms = self._preprocess_text(query)
        
        if self.query_proc == QueryProc.TERMatat:
            results = self._term_at_a_time_query(query_terms)
        else:  # DOCatat
            results = self._document_at_a_time_query(query_terms)
        
        # Format results as JSON
        result_list = []
        for doc_id, score in results:
            metadata = self.doc_metadata.get(doc_id, {})
            result_list.append({
                'doc_id': doc_id,
                'score': score,
                'title': metadata.get('title', ''),
                'url': metadata.get('url', '')
            })
        
        return json.dumps({
            'query': query,
            'results': result_list,
            'total_results': len(result_list)
        }, indent=2)
    
    def _term_at_a_time_query(self, query_terms: List[str]) -> List[Tuple[str, float]]:
        """Term-at-a-time query processing"""
        doc_scores = defaultdict(float)
        
        for term in query_terms:
            if term in self.inverted_index:
                postings = self.inverted_index[term]
                
                for doc_id, positions, tf, tf_idf in postings:
                    if self.index_info == IndexInfo.BOOLEAN:
                        doc_scores[doc_id] += 1.0
                    elif self.index_info == IndexInfo.WORDCOUNT:
                        doc_scores[doc_id] += tf
                    else:  # TFIDF
                        doc_scores[doc_id] += tf_idf
                    
                    # Early stopping optimization
                    if self.optimization == Optimizations.EarlyStopping and len(doc_scores) > 1000:
                        break
        
        # Sort by score and return top results
        sorted_results = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Thresholding optimization
        if self.optimization == Optimizations.Thresholding and sorted_results:
            threshold = sorted_results[0][1] * 0.1  # Top 10% threshold
            sorted_results = [(doc_id, score) for doc_id, score in sorted_results if score >= threshold]
        
        return sorted_results[:100]  # Return top 100 results
    
    def _document_at_a_time_query(self, query_terms: List[str]) -> List[Tuple[str, float]]:
        """Document-at-a-time query processing"""
        # Get all documents that contain at least one query term
        candidate_docs = set()
        term_postings = {}
        
        for term in query_terms:
            if term in self.inverted_index:
                postings = self.inverted_index[term]
                term_postings[term] = {doc_id: (tf, tf_idf) for doc_id, _, tf, tf_idf in postings}
                candidate_docs.update(term_postings[term].keys())
        
        # Score each candidate document
        doc_scores = []
        for doc_id in candidate_docs:
            score = 0.0
            
            for term in query_terms:
                if term in term_postings and doc_id in term_postings[term]:
                    tf, tf_idf = term_postings[term][doc_id]
                    
                    if self.index_info == IndexInfo.BOOLEAN:
                        score += 1.0
                    elif self.index_info == IndexInfo.WORDCOUNT:
                        score += tf
                    else:  # TFIDF
                        score += tf_idf
            
            doc_scores.append((doc_id, score))
        
        # Sort by score
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        
        return doc_scores[:100]  # Return top 100 results
    
    def update_index(self, index_id: str, remove_files: Iterable[Tuple[str, str]], 
                     add_files: Iterable[Tuple[str, str]]) -> None:
        """Update index by removing and adding files"""
        # Remove files
        for file_id, _ in remove_files:
            self._remove_document(file_id)
        
        # Add files
        for file_id, content in add_files:
            self._process_document(file_id, content)
        
        # Recompute TF-IDF scores
        self._finalize_index()
        
        # Save updated index
        self._save_index_to_storage(index_id)
    
    def _remove_document(self, doc_id: str):
        """Remove a document from the index"""
        if doc_id in self.doc_metadata:
            # Remove from document metadata
            del self.doc_metadata[doc_id]
            del self.doc_lengths[doc_id]
            self.total_docs -= 1
            
            # Remove from inverted index
            for term in list(self.inverted_index.keys()):
                self.inverted_index[term] = [
                    (d_id, pos, tf, tf_idf) for d_id, pos, tf, tf_idf in self.inverted_index[term]
                    if d_id != doc_id
                ]
                
                # Update document frequency
                if not self.inverted_index[term]:
                    del self.inverted_index[term]
                    if term in self.doc_frequencies:
                        del self.doc_frequencies[term]
                    self.vocabulary.discard(term)
                else:
                    self.doc_frequencies[term] = len(self.inverted_index[term])
    
    def delete_index(self, index_id: str) -> None:
        """Delete the index files"""
        if self.datastore == DataStore.CUSTOM:
            index_path = self.base_path / f"{index_id}_{self.identifier_short}"
            for suffix in ['_inverted.pkl', '_metadata.json']:
                file_path = Path(f"{index_path}{suffix}")
                if file_path.exists():
                    file_path.unlink()
        
        elif self.datastore == DataStore.DB1:
            if self.db_connection:
                cursor = self.db_connection.cursor()
                cursor.execute("DELETE FROM inverted_index")
                cursor.execute("DELETE FROM doc_metadata")
                cursor.execute("DELETE FROM doc_frequencies")
                self.db_connection.commit()
        
        elif self.datastore == DataStore.DB2:
            if self.redis_client:
                # Delete from Redis
                keys = self.redis_client.keys(f"{index_id}:*")
                if keys:
                    self.redis_client.delete(*keys)
            
            elif self.rocksdb_handle:
                # Delete from RocksDB (delete all keys with prefix)
                it = self.rocksdb_handle.iterkeys()
                it.seek(f"{index_id}:".encode())
                keys_to_delete = []
                for key in it:
                    if key.decode().startswith(f"{index_id}:"):
                        keys_to_delete.append(key)
                    else:
                        break
                
                for key in keys_to_delete:
                    self.rocksdb_handle.delete(key)
    
    def list_indices(self) -> Iterable[str]:
        """List all available indices"""
        indices = []
        
        if self.datastore == DataStore.CUSTOM:
            for file_path in self.base_path.glob("*_metadata.json"):
                index_name = file_path.stem.replace('_metadata', '')
                if self.identifier_short in index_name:
                    indices.append(index_name.replace(f'_{self.identifier_short}', ''))
        
        elif self.datastore == DataStore.DB1:
            if self.db_connection:
                cursor = self.db_connection.cursor()
                cursor.execute("SELECT COUNT(*) FROM inverted_index")
                if cursor.fetchone()[0] > 0:
                    indices.append("current_index")
        
        elif self.datastore == DataStore.DB2:
            if self.redis_client:
                keys = self.redis_client.keys("*:metadata")
                indices = [key.replace(':metadata', '') for key in keys]
            elif self.rocksdb_handle:
                it = self.rocksdb_handle.iterkeys()
                for key in it:
                    key_str = key.decode()
                    if key_str.endswith(':metadata'):
                        indices.append(key_str.replace(':metadata', ''))
        
        return indices
    
    def list_indexed_files(self, index_id: str) -> Iterable[str]:
        """List all files in the given index"""
        return list(self.doc_metadata.keys())
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the current index"""
        return {
            'total_documents': self.total_docs,
            'vocabulary_size': len(self.vocabulary),
            'average_doc_length': sum(self.doc_lengths.values()) / len(self.doc_lengths) if self.doc_lengths else 0,
            'index_type': self.index_info.name,
            'datastore': self.datastore.name,
            'compression': self.compression.name,
            'query_processing': self.query_proc.value,
            'optimization': self.optimization.value
        }
    
    def __del__(self):
        """Cleanup database connections"""
        if self.db_connection:
            self.db_connection.close()
        if self.redis_client:
            self.redis_client.close()
        if self.rocksdb_handle:
            del self.rocksdb_handle
