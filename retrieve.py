import chromadb
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
openai_client = OpenAI()
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(name="arxiv_abstracts")

def retrieve_evidence(claim: str, k: int = 3):
    try:
        response = openai_client.embeddings.create(
            input=claim,
            model="text-embedding-3-small"
        )
        claim_embedding = response.data[0].embedding

        # Query the database
        results = collection.query(
            query_embeddings=[claim_embedding],
            n_results=k
        )

        documents = results['documents'][0]
        metadatas = results['metadatas'][0]
        distances = results['distances'][0]  # <--- Extract the distance scores!
        
        if not documents:
            return "No relevant documents found.", []

        context_block = ""
        retrieved_data = []

        for i in range(len(documents)):
            meta = metadatas[i]
            text = documents[i]
            dist = distances[i]
            
            # Record the distance for debugging
            retrieved_data.append({"title": meta['title'], "distance": dist})
            
            context_block += f"--- Document {i+1} (Distance Score: {dist:.4f}) ---\n"
            context_block += f"Title: {meta['title']}\n"
            context_block += f"Abstract: {text}\n\n"

        return context_block.strip(), retrieved_data

    except Exception as e:
        return f"Error during retrieval: {e}", []

if __name__ == "__main__":
    # Test a real claim vs a wild off-topic claim
    for claim in ["RAG systems eliminate hallucinations.", "The Earth is flat"]:
        _, stats = retrieve_evidence(claim, k=1)
        print(f"Claim: '{claim}' -> Closest Match Distance: {stats[0]['distance']:.4f}")