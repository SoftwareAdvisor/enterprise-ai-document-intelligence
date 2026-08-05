import requests, json

BASE = "http://localhost:8001"

def show_snippet(s):
    return s.replace("\u0001", "【").replace("\u0002", "】")

# 1. Health
print("=== 1. HEALTH ===")
h = requests.get(f"{BASE}/api/documents/health").json()
print(f"  docs={h['document_count']} embedding_mode={h['embedding_mode']}")

# 2. Keyword search - exact location across PDFs
print("\n=== 2. KEYWORD SEARCH: '数字化' ===")
r = requests.post(f"{BASE}/api/chat/keyword", json={"query": "数字化", "limit": 20}).json()
print(f"  total_matches={r['total_matches']} docs_searched={r['documents_searched']} hits_returned={len(r['hits'])}")
for hit in r["hits"][:6]:
    pg = f"Page {hit['page']}" if hit['page'] else "N/A"
    print(f"   [{hit['document_name'][:20]}] {pg} #{hit['occurrence']}: {show_snippet(hit['snippet'])[:70]}")

# 3. Keyword search - another term
print("\n=== 3. KEYWORD SEARCH: '智慧公路' ===")
r = requests.post(f"{BASE}/api/chat/keyword", json={"query": "智慧公路", "limit": 20}).json()
print(f"  total_matches={r['total_matches']} docs_searched={r['documents_searched']} hits_returned={len(r['hits'])}")
for hit in r["hits"][:6]:
    pg = f"Page {hit['page']}" if hit['page'] else "N/A"
    print(f"   [{hit['document_name'][:20]}] {pg} #{hit['occurrence']}: {show_snippet(hit['snippet'])[:70]}")

# 4. Hybrid search (semantic + lexical)
print("\n=== 4. HYBRID SEARCH: '智慧公路 总体设计' ===")
r = requests.post(f"{BASE}/api/chat/search", json={"query": "智慧公路 总体设计", "top_k": 5}).json()
print(f"  results={r['total']}")
for c in r["results"]:
    pg = f"Page {c['page']}" if c['page'] else "N/A"
    print(f"   {pg} | {c['document_name'][:20]} | {c['score']:.0%} | {c['text'][:50]}...")

# 5. Ask (fallback mode, no LLM) - should retrieve relevant chunks
print("\n=== 5. ASK (fallback): '项目的总体设计包含哪些内容？' ===")
r = requests.post(f"{BASE}/api/chat/ask", json={"question": "项目的总体设计包含哪些内容？", "top_k": 3}).json()
print(f"  has_llm={r['has_llm']} citations={len(r['citations'])}")
for c in r["citations"]:
    pg = f"Page {c['page']}" if c['page'] else "N/A"
    print(f"   {pg} | {c['document_name'][:20]} | {c['score']:.0%}")

print("\n=== DONE ===")
