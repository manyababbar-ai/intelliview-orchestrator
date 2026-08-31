"""
Data Scientist Resumes vs Data Science Questions Diagnostic
"""
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.db import Base, engine
from orchestrator.question_bank import QuestionBank

DS_QUESTIONS = [
    # Data Science / ML questions from the bank
    dict(text="What is the bias-variance tradeoff and how does it affect model selection?",
         category="technical", difficulty="medium", tags=["machine-learning", "statistics", "data-science"]),
    dict(text="How would you handle a heavily imbalanced dataset when building a classifier?",
         category="technical", difficulty="medium", tags=["machine-learning", "data-science", "classification"]),
    dict(text="What is cross-validation and why is it important in model evaluation?",
         category="technical", difficulty="easy", tags=["data-science", "statistics", "model-evaluation"]),
]

DS_JD = (
    "Seeking a Data Scientist to build predictive models, conduct statistical analysis, "
    "and collaborate with engineering teams. Experience with ML frameworks and model evaluation required."
)

RESUMES = [
    {
        "label": "Variation 1: The original (Baseline)",
        "resume": (
            "Data scientist with 3 years of experience in machine learning, statistical modelling, "
            "and Python (scikit-learn, PyTorch). Published research on imbalanced classification. "
            "Strong background in cross-validation, bias-variance analysis, and gradient descent optimisation."
        )
    },
    {
        "label": "Variation 2: Terse, bullet-point style",
        "resume": (
            "- 3 yrs Data Science experience\n"
            "- Tools: Python, pandas, scikit-learn\n"
            "- Built classification models with handling for imbalanced data\n"
            "- Used k-fold cross-val for robust model evaluation\n"
            "- Solid grasp of bias/variance tradeoffs"
        )
    },
    {
        "label": "Variation 3: Heavily worded, less exact keyword matches",
        "resume": (
            "I'm a predictive modelling expert focused on finding the right sweet spot between underfitting "
            "and overfitting. I've worked extensively with datasets where one class vastly outnumbers the others. "
            "My workflow always involves partitioning data carefully to ensure my metrics are reliable and generalizable."
        )
    },
    {
        "label": "Variation 4: Missing some concepts completely",
        "resume": (
            "Data Scientist. I primarily build deep learning models in PyTorch. I have extensive experience "
            "with computer vision and NLP. Strong coding skills."
        )
    }
]

def main():
    print("Testing DS Variations...")
    qb = QuestionBank()
    Base.metadata.create_all(bind=engine)
    
    # We will temporarily mock the get_collection to test just these questions if needed.
    # Actually, we can just use the DB directly if we bypass vector search, 
    # but let's just use the CrossEncoder directly to get exact scores.
    
    from retrieval.embeddings import get_cross_encoder
    ce = get_cross_encoder()
    
    for r in RESUMES:
        print(f"\n======================================")
        print(f" {r['label']}")
        print(f"======================================")
        print(f" Resume: {r['resume']}")
        
        for q in DS_QUESTIONS:
            doc = f"{q['text']} [category: {q['category']}, tags: {', '.join(q['tags'])}]"
            r_score = ce.predict([r['resume'], doc])
            j_score = ce.predict([DS_JD, doc])
            
            print(f"\n  Q: {q['text']}")
            print(f"     => resume_score = {float(r_score):.4f}")
            print(f"     => jd_score     = {float(j_score):.4f}")
            
            passes = r_score > -9.1 and j_score > -9.1
            print(f"     => PASSES -9.1 CUTOFF: {'YES' if passes else 'NO'}")

if __name__ == "__main__":
    main()
