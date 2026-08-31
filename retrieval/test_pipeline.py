from retrieval.documents import process_documents
from retrieval.index import build_index, retrieve

resume = "I have 3 years experience in Python and machine learning. I built REST APIs using FastAPI and worked with PyTorch."
jd = "We are looking for a backend developer skilled in Python, FastAPI, and machine learning frameworks."

chunks = process_documents(resume, jd)
print(f"Created {len(chunks)} chunks")

build_index(chunks)
print("Index built successfully")

results = retrieve("machine learning experience", k=2)
print("Top matches:")
for r in results:
    print("-", r)