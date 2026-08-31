import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from retrieval.embeddings import get_cross_encoder

ce = get_cross_encoder()

resume_backend = "I am a backend engineer with 4 years of experience building REST APIs using Python (FastAPI, Flask) and PostgreSQL."
resume_chef = "Head chef with 10 years of experience in fine dining restaurants. Expert in French cuisine, sous vide techniques."
jd_software = "We are looking for a Senior Software Engineer with expertise in distributed systems, Python, REST APIs, SQL databases, and cloud architecture."

q_rest = "Walk me through how you'd design a RESTful API for a high-traffic e-commerce platform."
q_list = "Explain the difference between a list and a tuple in Python and when you'd prefer each."
q_sit = "A junior team member is consistently missing deadlines. You are their peer, not their manager. What do you do?"

pairs = [
    (resume_backend, q_rest, "Backend vs REST API"),
    (resume_backend, q_list, "Backend vs Python List"),
    (resume_backend, q_sit, "Backend vs Situational"),
    (resume_chef, q_rest, "Chef vs REST API"),
    (resume_chef, q_sit, "Chef vs Situational"),
    (jd_software, q_rest, "JD vs REST API"),
    (jd_software, q_list, "JD vs Python List"),
    (jd_software, q_sit, "JD vs Situational"),
]

for doc, q, label in pairs:
    score = ce.predict([doc, q])
    print(f"{label:30} : {float(score):.4f}")
