import arxiv
import json
import time

# 1. The complete list of your 50 arXiv IDs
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

def fetch_arxiv_papers(id_list, batch_size=10):
    """
    Fetches papers from arXiv in batches to ensure we don't hit URL length limits
    when scaling to thousands of documents.
    """
    client = arxiv.Client()
    all_documents = []

    print(f"Total IDs to fetch: {len(id_list)}")

    for i in range(0, len(id_list), batch_size):
        batch_ids = id_list[i : i + batch_size]
        print(f"Fetching batch {i//batch_size + 1}... ({len(batch_ids)} papers)")
        
        search = arxiv.Search(id_list=batch_ids)
        
        try:
            for result in client.results(search):
                # Clean the abstract: arXiv returns abstracts with hard line breaks.
                # We replace newlines with spaces so the LLM doesn't get confused by weird formatting.
                clean_abstract = result.summary.replace("\n", " ").strip()
                
                # Format authors as a simple comma-separated string
                authors = ", ".join([author.name for author in result.authors])

                # Build the document dictionary
                doc = {
                    "id": result.entry_id.split("/")[-1], # Gets just the ID part of the URL
                    "title": result.title,
                    "authors": authors,
                    "published_date": result.published.strftime("%Y-%m-%d"),
                    "text": clean_abstract
                }
                all_documents.append(doc)
                
        except Exception as e:
            print(f"Error fetching batch: {e}")
            
        # Polite delay to respect arXiv API rate limits
        time.sleep(1) 

    return all_documents

def save_to_jsonl(documents, filename="corpus.jsonl"):
    """
    Saves documents to a JSON Lines file. 
    This is highly scalable because you can read it line-by-line later 
    without loading a massive JSON array into RAM.
    """
    with open(filename, 'w', encoding='utf-8') as f:
        for doc in documents:
            f.write(json.dumps(doc) + "\n")
    print(f"\nSuccessfully saved {len(documents)} documents to {filename}")

if __name__ == "__main__":
    docs = fetch_arxiv_papers(ARXIV_IDS)
    save_to_jsonl(docs)