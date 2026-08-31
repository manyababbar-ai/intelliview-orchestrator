import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from orchestrator.question_bank import question_bank as qb
from database.db import SessionLocal
from database.models import Question

def cleanup():
    db = SessionLocal()
    try:
        db.query(Question).filter(Question.question_id.like("q_test_%")).delete(synchronize_session=False)
        db.commit()
    finally:
        db.close()

def main():
    cleanup()
    
    # 1. Insert sample questions
    questions = [
        ("q_test_1", "Explain the difference between a list and a tuple in Python.", "technical", "easy", ["python", "backend"]),
        ("q_test_2", "How does Python's GIL affect multithreaded programs?", "technical", "hard", ["python", "backend", "concurrency"]),
        ("q_test_3", "Walk me through how you'd design a RESTful API.", "technical", "hard", ["rest", "api", "backend", "system-design"]),
        ("q_test_4", "What is the difference between SQL INNER JOIN and LEFT JOIN?", "technical", "easy", ["sql", "database", "backend"]),
        ("q_test_5", "What is the bias-variance tradeoff?", "technical", "medium", ["machine-learning", "data-science", "statistics"]),
        ("q_test_6", "How would you handle a heavily imbalanced dataset?", "technical", "medium", ["machine-learning", "data-science"]),
        ("q_test_7", "Explain how gradient descent works.", "technical", "hard", ["machine-learning", "data-science", "optimization"]),
        ("q_test_8", "What is cross-validation and why is it important?", "technical", "easy", ["machine-learning", "data-science", "statistics"]),
        ("q_test_9", "How do you automate testing with Selenium?", "technical", "medium", ["qa", "testing", "selenium", "python"]),
        ("q_test_10", "Tell me about a time you disagreed with your manager.", "behavioral", "medium", ["conflict-resolution", "communication"]),
        ("q_test_11", "Describe a project where you collaborated closely with a cross-functional team.", "behavioral", "easy", ["teamwork", "collaboration", "communication"]),
        ("q_test_12", "If you discovered a critical bug 30 minutes before a major release, what would you do?", "situational", "hard", ["problem-solving", "pressure", "backend"]),
        ("q_test_13", "A junior team member is consistently missing deadlines. How do you handle it?", "situational", "medium", ["leadership", "teamwork", "mentorship"]),
    ]
    
    print("Inserting mock questions...")
    for q in questions:
        qb.add_question(text=q[1], category=q[2], difficulty=q[3], tags=q[4])
        # override id for cleanup
        db = SessionLocal()
        db_q = db.query(Question).order_by(Question.created_at.desc()).first()
        db_q.question_id = q[0]
        db.commit()
        db.close()
        
    scenarios = [
        {
            "name": "Scenario A — Backend Python Developer",
            "resume": "I am a backend engineer with 4 years of experience building REST APIs using Python (FastAPI, Flask) and PostgreSQL.",
            "jd": "We are looking for a Senior Software Engineer with expertise in distributed systems, Python, REST APIs, SQL databases, and cloud infrastructure."
        },
        {
            "name": "Scenario B1 — Data Scientist (Original)",
            "resume": "Data scientist with 3 years of experience in machine learning, statistical modelling, and Python (scikit-learn, pandas).",
            "jd": "Seeking a Data Scientist to build predictive models, conduct statistical analysis, and collaborate with engineering."
        },
        {
            "name": "Scenario C — Completely Unrelated (Chef vs Software JD)",
            "resume": "Head chef with 10 years of experience in fine dining restaurants. Expert in French cuisine, sous vide techniques, managing kitchen staff.",
            "jd": "We are looking for a Senior Software Engineer with expertise in distributed systems, Python, REST APIs, SQL databases, and cloud infrastructure."
        },
        {
            "name": "Scenario D — QA / Testing Engineer",
            "resume": "QA Automation Engineer with 5 years experience writing test scripts in Python. Expertise in Selenium, PyTest, CI/CD pipelines.",
            "jd": "We are looking for a QA Engineer with expertise in Selenium, test automation, Python, and CI/CD."
        },
        {
            "name": "Scenario E — Marketing Manager",
            "resume": "Marketing manager with 8 years of experience leading cross-functional teams, managing project deliverables, and increasing ROI.",
            "jd": "We are looking for a Senior Software Engineer with expertise in distributed systems, Python, REST APIs, SQL databases, and cloud infrastructure."
        },
        {
            "name": "Scenario F — Junior Python Developer",
            "resume": "Recent computer science graduate with 6 months internship experience building Python scripts. Familiar with lists, tuples, and basic scripting.",
            "jd": "We are looking for a Senior Software Engineer with expertise in distributed systems, Python, REST APIs, SQL databases, and cloud infrastructure."
        },
    ]

    print("\nEvaluating scenarios...")
    for s in scenarios:
        print(f"\n{'-'*60}\n  {s['name']}\n{'-'*60}")
        print(f"  Resume: {s['resume'][:120]}...")
        print(f"  JD    : {s['jd'][:120]}...\n")
        
        results = qb.get_personalized_questions(
            resume_text=s["resume"],
            jd_text=s["jd"],
            category=None,
            k=5
        )
        
        if not results:
            print("  (Empty results)")
        else:
            for i, res in enumerate(results, 1):
                print(f"  {i}. [{res.get('framing_mode', 'N/A').upper():6} | {res['category']} | {res['difficulty']}] {res['text']}")
                print(f"       tags: {', '.join(res['tags'])}")

    print("\nCleaning up...")
    cleanup()
    print("Done!")

if __name__ == "__main__":
    main()
