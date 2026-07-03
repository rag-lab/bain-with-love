import os
import json
import time
import chromadb
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Initialize clients
openai_client = OpenAI()  # Automatically uses OPENAI_API_KEY from .env
chroma_client = chromadb.PersistentClient(path="./chroma_db")  # Saves data locally on disk

# Create or fetch a unique collection inside ChromaDB
collection = chroma_client.get_or_create_collection(name="arxiv_abstracts")

def process_batch(batch, db_collection, ai_client):
    """
    Sends a batch of text to OpenAI for embeddings, 
    then inserts vectors and metadata into ChromaDB.
    """
    # Extract data arrays from the batch of documents
    texts = [doc["text"] for doc in batch]
    ids = [doc["id"] for doc in batch]
    
    # Isolate metadata to attach to the vectors
    metadatas = [
        {
            "title": doc["title"],
            "authors": doc["authors"],
            "published_date": doc["published_date"]
        }
        for doc in batch
    ]

    try:
        # Generate embeddings for the entire batch in a single API call
        response = ai_client.embeddings.create(
            input=texts,
            model="text-embedding-3-small"  # Cost-effective, high-performing 1536-dim model
        )
        
        # Extract embeddings out of the response object
        embeddings = [item.embedding for item in response.data]
        
        # Upsert (insert/update) into ChromaDB
        db_collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        print(f"Indexed a batch of {len(batch)} papers successfully.")
        
    except Exception as e:
        print(f"Error processing batch: {e}")

def index_corpus(filename="corpus.jsonl", batch_size=32):
    """
    Reads the JSONL file line-by-line to protect RAM allocation.
    Accumulates documents into batches before processing.
    """
    if not os.path.exists(filename):
        print(f"Error: {filename} not found. Please run Step 1 first.")
        return

    print("Starting vector indexing process...")
    start_time = time.time()
    
    current_batch = []
    
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            
            doc = json.loads(line.strip())
            current_batch.append(doc)
            
            # When the batch is full, process it and reset
            if len(current_batch) == batch_size:
                process_batch(current_batch, collection, openai_client)
                current_batch = []
                
        # Process any remaining documents left over at the end of the file
        if current_batch:
            process_batch(current_batch, collection, openai_client)

    end_time = time.time()
    print(f"\nIndexing complete! Total time: {end_time - start_time:.2f} seconds.")
    print(f"Total documents currently in vector database: {collection.count()}")

if __name__ == "__main__":
    index_corpus()