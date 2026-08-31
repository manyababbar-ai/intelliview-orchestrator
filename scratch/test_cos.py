import sys; sys.path.insert(0, '.')
from retrieval.embeddings import embed_texts
import numpy as np

resume = 'I am a backend engineer with 4 years of experience building REST APIs using Python (FastAPI, Flask) and PostgreSQL.'
jd = 'We are looking for a Senior Backend Engineer skilled in Python, REST API design, SQL databases, and cloud infrastructure.'
query = resume + ' ' + jd

q1 = "Explain the difference between a list and a tuple in Python."
q2 = "Walk me through how you would design a RESTful API for a high-traffic e-commerce platform."

embs = embed_texts([query, q1, q2])
query_emb, q1_emb, q2_emb = embs[0], embs[1], embs[2]

def cos(a, b): return np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b))

print('Q1 cos sim:', cos(query_emb, q1_emb))
print('Q2 cos sim:', cos(query_emb, q2_emb))
