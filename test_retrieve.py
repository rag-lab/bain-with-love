from retrieve import retrieve_evidence

def run_tests():
    # Three different claims tailored to the specific papers in your corpus
    test_claims = [
        "Retrieval-Augmented Generation (RAG) helps mitigate hallucination in large language models by evaluating noise robustness.",
        "Corrective Retrieval Augmented Generation (CRAG) uses a lightweight evaluator to assess the overall quality of retrieved documents.",
        "The SynCheck system leverages decoding dynamics to detect unfaithful sentences in retrieval-augmented models.",
        "Earth is flat",
    ]

    print("=== Testing Semantic Retrieval ===\n")
    
    for i, claim in enumerate(test_claims, 1):
        print(f"Test {i} Claim: '{claim}'")
        print("-" * 50)
        
        # We retrieve the top 2 documents for easier reading in the console
        context = retrieve_evidence(claim, k=2)
        
        print(context)
        print("=" * 80, "\n")

if __name__ == "__main__":
    run_tests()