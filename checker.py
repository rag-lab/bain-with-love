import os
import sys
import argparse
import json
import time
import arxiv
import chromadb
from openai import OpenAI
from dotenv import load_dotenv

# Load API credentials
load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    print("Error: OPENAI_API_KEY not found in environment or .env file.")
    sys.exit(1)

# Initialize global clients
openai_client = OpenAI()
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="arxiv_abstracts")

# Complete list of 50 arXiv IDs from your requirements
ARXIV_IDS = [
    "2309.01431v2", "2401.15884v3", "2504.19754v1", "2412.15246v1", "2508.15253v2", 
    "2601.11863v1", "2407.01102v1", "2501.00332v1", "2406.13692v2", "2411.09213v1", 
    "2402.13178v2", "2602.18734v2", "2406.05804v6", "2401.07324v3", "2602.20867v1", 
    "2603.22386v1", "2603.13404v1", "2602.20426v1", "2509.25370v1", "2601.06112v1", 
    "2406.12276v1", "2603.19896v1", "2305.01937v1", "2308.01862v1", "2404.13076v1", 
    "2310.05657v1", "2406.00936v1", "2412.00543v1", "2406.04244v1", "2502.07445v2", 
    "2403.01432v5", "2312.05934v3", "2604.23801v1", "2407.04528v4", "2501.04652v2", 
    "2510.01600v2", "2402.11035v3", "2408.02152v3", "2307.03172v3", "2406.16008v2", 
    "2310.03025v2", "2411.03538v1", "2310.01427v1", "2401.18058v1", "2406.02818v1", 
    "2503.17407v2", "2412.16926v3", "2601.22548v3", "2307.03172v1", "2403.01432v1"
]


# COMMAND 1: INGESTION & INDEXING PIPELINE
def handle_ingest():
    print(f"Starting ingestion for {len(ARXIV_IDS)} papers...")
    arxiv_client = arxiv.Client()
    batch_size = 10
    
    for i in range(0, len(ARXIV_IDS), batch_size):
        batch_ids = ARXIV_IDS[i : i + batch_size]
        print(f"Fetching and embedding batch {i//batch_size + 1}...")
        
        search = arxiv.Search(id_list=batch_ids)
        texts, ids, metadatas = [], [], []
        
        try:
            for result in arxiv_client.results(search):
                clean_abstract = result.summary.replace("\n", " ").strip()
                authors = ", ".join([a.name for a in result.authors])
                
                texts.append(clean_abstract)
                ids.append(result.entry_id.split("/")[-1])
                metadatas.append({
                    "title": result.title,
                    "authors": authors,
                    "published_date": result.published.strftime("%Y-%m-%d")
                })
            
            if texts:
                # Get vector embeddings from OpenAI
                emb_res = openai_client.embeddings.create(
                    input=texts,
                    model="text-embedding-3-small"
                )
                embeddings = [item.embedding for item in emb_res.data]
                
                # Commit strictly to local persistent disk storage
                collection.upsert(
                    ids=ids,
                    embeddings=embeddings,
                    documents=texts,
                    metadatas=metadatas
                )
        except Exception as e:
            print(f"Error processing batch: {e}")
        
        time.sleep(1) # Rate limit cushion
        
    print(f"\nIngestion complete! Total documents indexed: {collection.count()}")


# COMMAND 2: SEMANTIC RETRIEVAL & VERIFICATION
def handle_verify(claim: str):
    if collection.count() == 0:
        print("Error: The vector store is empty. Run 'python checker.py ingest' first.")
        return

    # 1. Semantic Retrieval Step
    response = openai_client.embeddings.create(
        input=claim,
        model="text-embedding-3-small"
    )
    claim_embedding = response.data[0].embedding
    
    # Extract top 3 most mathematically relevant context candidates
    results = collection.query(query_embeddings=[claim_embedding], n_results=3)
    
    context_block = ""
    for i in range(len(results['documents'][0])):
        meta = results['metadatas'][0][i]
        text = results['documents'][0][i]
        context_block += f"Source Paper: {meta['title']} (Authors: {meta['authors']})\nAbstract: {text}\n\n"

    # 2. Enforced Strict Response Schema (JSON Schema Guardrail)
    strict_schema = {
        "name": "fact_check_response",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "verdict": {
                    "type": "string",
                    "enum": ["supported", "contradicted", "unknown"] # Absolute enforcement
                },
                "evidence": {
                    "type": "string",
                    "description": "Exact textual phrase or citation details from the context validating the choice."
                }
            },
            "required": ["verdict", "evidence"],
            "additionalProperties": False
        }
    }

    system_prompt = (
        "You are an automated academic fact-checking agent.\n"
        "Evaluate the target CLAIM strictly against the provided EVIDENCE context block.\n"
        "You may use deductive reasoning to determine if the evidence logically supports the claim, even if the exact terminology differs.\n"
        "If the context does not logically relate to the claim at all, choose 'unknown'.\n"
        "Do not use external real-world knowledge outside of the supplied text."
    )

    # 3. Call execution layer
    completion = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.0,
        response_format={"type": "json_schema", "json_schema": strict_schema},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"CLAIM:\n{claim}\n\nEVIDENCE:\n{context_block}"}
        ]
    )

    # Output result to console
    print(completion.choices[0].message.content)


# CLI ENTRYPOINT
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scalable Abstract Fact-Checking System")
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    # Ingest command setup
    subparsers.add_parser("ingest", help="Fetch, process, and vector-index the paper corpus.")
    
    # Verify command setup
    verify_parser = subparsers.add_parser("verify", help="Verify a specific claim against the corpus.")
    verify_parser.add_argument("claim", type=str, help="The target text claim to evaluate.")
    
    args = parser.parse_args()
    
    if args.command == "ingest":
        handle_ingest()
    elif args.command == "verify":
        handle_verify(args.claim)