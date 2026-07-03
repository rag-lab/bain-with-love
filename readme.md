# Retrieval Pipeline Overview

This project uses a lightweight retrieval and verification pipeline for academic papers. The design is intentionally simple, scalable, and easy to reason about.

## 1. Document Fetching and Processing

### Why this approach scales well
- Batch size of 10 for arXiv IDs: the arXiv API can reject very long URL requests, so chunking prevents failures.
- Newline cleaning: abstracts often contain hard line breaks inside sentences. Replacing newline characters with spaces keeps the text semantically consistent for embedding.
- JSONL output: storing documents as JSON Lines makes the dataset easy to stream and process incrementally, even as the corpus grows.

## 2. Retrieval Engine Design

### Key implementation choices
- Persistent storage in the Chroma database folder avoids keeping embeddings in volatile memory.
- Reading the corpus line by line prevents memory issues that would occur with very large JSON arrays.
- Batching embeddings in groups of 32 reduces network overhead while staying within practical payload limits.

## 3. Query and Retrieval Step

### How retrieval is handled
- The system uses $K=3$ by default, which keeps the prompt small and cost-efficient.
- Only the most relevant abstracts are passed to the LLM, reducing noise and improving focus.
- Documents are formatted with clear section markers such as "Document 1", "Document 2", and "Document 3" to help the model reason more reliably.
- The retrieval logic is isolated in a dedicated function so the verification step stays modular and easy to test.

## 4. LLM Claim Verification

### Reliability and grounding
- The model is constrained to exactly three output options: supported, contradicted, or unknown.
- Using strict JSON schema helps enforce this structure and reduces formatting drift.
- Even when retrieval returns weak or unrelated evidence, the verification step can still identify the lack of support and return unknown.

## 5. CLI Execution

- JSON Validation Compliance: By specifying "enum": ["supported", "contradicted", "unknown"] directly inside OpenAI’s native JSON schema parsing engine, the API endpoint will physically throw an error before returning strings containing uppercase variations or alternative vocabulary.

- Architecture Scale Ready: No document caching is handled natively in volatile Python environment runtime RAM arrays. Everything queries locally against disk-optimized persistent indexing storage blocks.


### How to execute and test your system

#### Step A: Run ingestion once
This triggers the multi-batch execution loop and creates a local Chroma index in the ./chroma_db directory.

```bash
python checker.py ingest
```

#### Step B: Query an on-topic claim

```bash
python checker.py verify "Corrective Retrieval Augmented Generation uses a self-correction mechanism."
```

Expected strict response output:

```json
{
  "verdict": "supported",
  "evidence": "Corrective Retrieval Augmented Generation (CRAG) is introduced to improve the robustness of generation. A lightweight retrieval evaluator is designed to assess the quality of retrieved documents."
}
```

#### Step C: Query an off-topic claim

```bash
python checker.py verify "The Earth is flat."
```

Expected strict response output:

```json
{
  "verdict": "unknown",
  "evidence": "The provided documents contain zero information regarding planetary shapes or the Earth."
}
```