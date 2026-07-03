import json
from openai import OpenAI
from dotenv import load_dotenv
from retrieve import retrieve_evidence

load_dotenv()
openai_client = OpenAI()

def verify_claim(claim: str):
    # 1. Get the closest context blocks from our vector DB
    context, _ = retrieve_evidence(claim, k=3)
    
    # 2. Craft a highly restrictive system prompt
    system_prompt = (
        "You are an expert, unbiased fact-checking system.\n"
        "You will be given a target CLAIM and a block of reference documents acting as EVIDENCE.\n"
        "Your sole task is to evaluate whether the evidence supports or contradicts the claim.\n\n"
        "CRITICAL RULES:\n"
        "1. Your verdict must be exactly one of these three strings: 'supported', 'contradicted', or 'unknown'.\n"
        "2. If the reference documents do not mention or relate to the claim at all, you MUST return 'unknown'.\n"
        "3. Do not use outside knowledge. If a claim is a known fact in the real world but NOT supported by the text below, the verdict is 'unknown'.\n"
        "4. Provide a direct quote from the documents as supporting evidence if the verdict is 'supported' or 'contradicted'."
    )

    user_content = f"CLAIM:\n{claim}\n\nEVIDENCE:\n{context}"

    try:
        # 3. Call OpenAI using Structured Outputs to enforce a strict JSON format
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.0,  # Zero out creativity for deterministic fact-checking
            response_format={
                "type": "json_object"
            },
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ]
        )
        
        # Parse and return the JSON response
        result_json = json.loads(response.choices[0].message.content)
        return result_json

    except Exception as e:
        return {"verdict": "error", "reason": str(e), "evidence": ""}

# --- Run the Final Pipeline Test ---
if __name__ == "__main__":
    print("=== Testing System with On-Topic vs Off-Topic Claims ===\n")
    
    claims_to_test = [
        "Corrective Retrieval Augmented Generation introduces a lightweight retrieval evaluator.",
        "The Earth is completely flat and resting on turtles."
    ]
    
    for claim in claims_to_test:
        print(f"Evaluating Claim: '{claim}'")
        analysis = verify_claim(claim)
        print(json.dumps(analysis, indent=2))
        print("-" * 60)