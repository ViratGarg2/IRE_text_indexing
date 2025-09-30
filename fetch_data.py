from datasets import load_dataset

# Load metadata only (does not load full dataset into RAM)
ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train")

# Number of shards (dataset is already split internally, ~41)
num_shards = 41  

for i in range(num_shards):
    print(f"Processing shard {i+1}/{num_shards} ...")

    # Take one shard only
    shard = ds.shard(num_shards=num_shards, index=i)

    # Save shard separately
    shard_dir = f"data/wikipedia_20231101_en_shard_{i}"
    shard.save_to_disk(shard_dir)

    # (Optional) also export to JSONL for easy text access
    shard.to_json(f"data/wikipedia_20231101_en_shard_{i}.jsonl")

    # Free memory
    del shard
    print(f"✅ Saved shard {i} to {shard_dir}")
