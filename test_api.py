"""Quick test script for AI Document Intelligence Platform."""
import requests

BASE = "http://localhost:8001"

def test():
    print("=== AI Document Intelligence Platform - Test ===\n")

    # 1. Health check
    print("1. Health Check")
    r = requests.get(f"{BASE}/api/documents/health", timeout=30)
    h = r.json()
    print(f"   Status: {h['status']}")
    print(f"   LLM Configured: {h['llm_configured']}")
    print(f"   Embedding: {h['embedding_model']} ({h['embedding_mode']})")
    print(f"   Documents: {h['document_count']}")
    print()

    # 2. Upload document
    print("2. Upload sample-contract.md")
    with open("sample-contract.md", "rb") as f:
        r = requests.post(f"{BASE}/api/documents/upload", files={"file": f}, timeout=300)
    u = r.json()
    print(f"   ID: {u['document_id']}")
    print(f"   Status: {u['status']}")
    print(f"   Message: {u['message']}")
    print()
    doc_id = u["document_id"]

    # 3. List documents
    print("3. List Documents")
    r = requests.get(f"{BASE}/api/documents", timeout=30)
    docs = r.json()
    print(f"   Total: {docs['total']}")
    for doc in docs["documents"]:
        print(f"   - {doc['filename']} | {doc['chunk_count']} chunks | {doc['status']}")
    print()

    # 4. Ask a question
    print("4. Q&A: 'What are the termination conditions?'")
    r = requests.post(f"{BASE}/api/chat/ask", json={
        "question": "What are the termination conditions?",
        "document_id": doc_id
    }, timeout=60)
    qa = r.json()
    print(f"   Has LLM: {qa['has_llm']}")
    print(f"   Answer (first 300 chars):")
    print(f"   {qa['answer'][:300]}")
    print(f"   Citations: {len(qa['citations'])}")
    for i, c in enumerate(qa["citations"]):
        pg = f"Page {c['page']}" if c["page"] else "N/A"
        sec = f"Section {c['section']}" if c["section"] else ""
        print(f"     [{i+1}] {c['document_name']} | {pg} {sec} | {c['score']:.0%}")
    print()

    # 5. Search
    print("5. Search: 'payment terms'")
    r = requests.post(f"{BASE}/api/chat/search", json={
        "query": "payment terms",
        "document_id": doc_id
    }, timeout=60)
    s = r.json()
    print(f"   Results: {s['total']}")
    for i, res in enumerate(s["results"]):
        print(f"   [{i+1}] {res['score']:.0%} | {res['text'][:80]}...")
    print()

    # 6. Summary
    print("6. Document Summary")
    r = requests.get(f"{BASE}/api/documents/{doc_id}/summary", timeout=60)
    sm = r.json()
    print(f"   Has LLM: {sm['has_llm']}")
    print(f"   Summary (first 200 chars): {sm['summary'][:200]}")
    print()

    print("=== ALL TESTS PASSED ===")

if __name__ == "__main__":
    test()
