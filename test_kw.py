import sys
import os
sys.path.append('D:/intelliview-orchestrator')
from retrieval.documents import extract_keywords
jd_text = 'We are looking for a Senior Software Engineer with expertise in distributed systems, Python, REST APIs, SQL databases, and cloud infrastructure (AWS/GCP). The ideal candidate should have experience dealing with high-throughput systems, latency optimization, and microservices architecture.'
print('JD:', extract_keywords(jd_text))
