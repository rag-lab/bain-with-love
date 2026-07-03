# new verify with a strict JSON schema to guarantee exact programmatic output format
#just for testing not used.
import json
from openai import OpenAI
from dotenv import load_dotenv
from retrieve import retrieve_evidence

# Initialize environment variables and the OpenAI client
load_dotenv()
openai_client = OpenAI()

def verify_claim_with_strict_schema(claim: str) -> dict:
    """
    Retrieves evidence from the local vector DB and uses OpenAI's 
    Strict JSON Schema feature to guarantee an exact programmatic output format.
    """
    # 1. Fetch top 3 relevant text blocks from ChromaDB
    context, _ = retrieve_evidence(claim, k=3)
    
    # 2. Construct the Strict JSON Schema object
    # The 'enum' property acts as a hard filter on valid token options.
    # 'additionalProperties': False is required by OpenAI when 'strict': True is used.
    strict_response_schema = {
        "name": "fact_check_result",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "verdict": {
                    "type": "string",
                    "enum": ["supported", "contradicted", "unknown"]
                },
                "evidence": {
                    "type": "string",
                    "description": "The exact sentence, quotation, or textual proof extracted from the reference documents."
                }
            },
            "required": ["verdict", "evidence"],
            "additionalProperties": False
        }
    }

    # 3. Define the bounding rules for the evaluation
    system_prompt = (
        "You are a rigid, deterministic academic fact-checking agent.\n"
        "Your sole task is to cross-examine the given CLAIM against the provided EVIDENCE.\n"
        "If the evidence does not clearly support or contradict the claim, you MUST pick 'unknown'.\n"
        "Do not extrapolate, assume, or bring in any external real-world knowledge."
    )

    user_payload = f"CLAIM:\n{claim}\n\nEVIDENCE:\n{context}"

    try:
        # 4. Make the API Call using response_format type: "json_schema"
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.0,  # 0.0 eliminates creative variations
            response_format={
                "type": "json_schema",
                "json_schema": strict_response_schema
            },
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_payload}
            ]
        )
        
        # Because 'strict' is True, we can safely decode the JSON directly
        # without wrapping it in defensive try/except parse blocks.
        structured_output = json.loads(response.choices[0].message.content)
        return structured_output

    except Exception as e:
        return {
            "verdict": "unknown",
            "evidence": f"An execution exception occurred: {str(e)}"
        }

# --- Execution Test Block ---
if __name__ == "__main__":
    print("=== Testing Strict Schema Enforcement ===\n")
    
    # Test an on-topic claim matching the CRAG paper
    claim_1 = "Corrective Retrieval Augmented Generation utilizes a lightweight retrieval evaluator."
    print(f"Claim: {claim_1}")
    print(json.dumps(verify_claim_with_strict_schema(claim_1), indent=2))
    print("-" * 50)
    
    # Test a completely ungrounded claim
    claim_2 = "Artificial intelligence models consume more water than automotive manufacturing plants."
    print(f"Claim: {claim_2}")
    print(json.dumps(verify_claim_with_strict_schema(claim_2), indent=2))