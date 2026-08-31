import logging
from itertools import combinations

import chromadb
import numpy as np

from retrieval.documents import bank_hash, extract_keywords, question_to_document
from retrieval.embeddings import embed_texts, get_cross_encoder

logger = logging.getLogger(__name__)

_client = chromadb.PersistentClient(path="./chroma_db")
_DEDUP_THRESHOLD = 0.92

# CE scores for separated Dual-Threshold: relevant matches > -9.1
_STAGE2_CUTOFF = -9.1


def get_collection():
    """Return (or create) the ChromaDB questions collection.

    Using ``hnsw:space: cosine`` so that ChromaDB returns cosine distances
    in the range [0, 2].  ``1 - distance`` then gives a cosine-similarity
    score in [-1, 1], which is what _SCORE_CUTOFF is calibrated against.
    Without this flag ChromaDB defaults to L2 (Euclidean) distance, whose
    values are >> 1 for un-normalised sentence-transformer vectors, making
    every candidate score negative and always fall below the cutoff.
    """
    return _client.get_or_create_collection(
        name="questions_v5",
        metadata={"hnsw:space": "cosine", "bank_hash": ""},
    )


def index_questions_if_changed(questions: list[dict]) -> None:
    if not questions:
        raise ValueError("No questions provided to index")
    collection = get_collection()
    current_hash = bank_hash(questions)
    stored_hash = (collection.metadata or {}).get("bank_hash", "")
    if stored_hash == current_hash:
        logger.info("Question bank unchanged, skipping re-index")
        return

    texts = [question_to_document(q) for q in questions]
    embeddings = embed_texts(texts)
    ids = [q["question_id"] for q in questions]
    metadatas = [
        {
            "category": q["category"],
            "difficulty": q.get("difficulty", "medium"),
            "keywords": " ".join(extract_keywords(q["text"])),
            "tags": " ".join(q.get("tags") or [])
        }
        for q in questions
    ]
    collection.upsert(documents=texts, embeddings=embeddings, ids=ids, metadatas=metadatas)
    collection.modify(metadata={"bank_hash": current_hash})
    logger.info(f"Indexed {len(questions)} questions")





def _cosine_sim(a: list[float], b: list[float]) -> float:
    a_arr, b_arr = np.array(a), np.array(b)
    denom = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
    return float(np.dot(a_arr, b_arr) / denom) if denom else 0.0


def _dedup(ranked_ids: list[str], embeddings_by_id: dict[str, list[float]], k: int) -> list[str]:
    selected: list[str] = []
    for qid in ranked_ids:
        if len(selected) >= k:
            break
        is_dup = any(
            _cosine_sim(embeddings_by_id[qid], embeddings_by_id[sid]) > _DEDUP_THRESHOLD
            for sid in selected
        )
        if not is_dup:
            selected.append(qid)
    return selected


def retrieve_question_ids(
    resume_text: str | None, jd_text: str | None, k: int = 5, category: str | None = None
) -> list[tuple[str, str]]:
    """Retrieve up to K relevant question IDs based on candidate resume and JD.
    Returns a list of tuples: (question_id, framing_mode) where framing_mode is 'verify' or 'probe'.
    """
    collection = get_collection()
    if collection.count() == 0:
        logger.warning("Question collection is empty")
        return []

    # -- PASS 1: JD defines the mandatory question pool --
    jd_words = set(extract_keywords(jd_text or ""))
    
    # We fetch all questions to filter them by tags
    results = collection.get(include=["metadatas", "embeddings", "documents"])
    
    ids = results["ids"]
    if not ids:
        return []

    documents = results["documents"]
    metadatas = results["metadatas"]
    embeddings = results["embeddings"]
    
    pass1_items = []
    
    for qid, doc, meta, emb in zip(ids, documents, metadatas, embeddings):
        # 1. Exact category match filter
        if category and meta.get("category") != category:
            continue
            
        doc_tags = set((meta.get("tags") or "").lower().replace("-", " ").split())
        doc_keywords = set((meta.get("keywords") or "").lower().split())
        doc_combined_keys = doc_tags | doc_keywords
        
        # 2. Hard overlap check
        if doc_combined_keys.intersection(jd_words):
            pass1_items.append((qid, doc, meta, emb))

    # If no questions pass the filter, trigger fallback immediately
    if not pass1_items:
        logger.info(f"Fallback triggered: Zero questions matched JD skills pool: {jd_words}")
        return []

    # -- PASS 2: Resume decides framing (verify vs probe) --
    resume_words = list(extract_keywords(resume_text or ""))
    word_embs = embed_texts(resume_words) if resume_words else []
    
    TAG_SIM_THRESHOLD = 0.55
    pass2_items = []
    
    for qid, doc, meta, emb in pass1_items:
        doc_tags = set((meta.get("tags") or "").lower().replace("-", " ").split())
        doc_keywords = set((meta.get("keywords") or "").lower().split())
        doc_combined_keys = list(doc_tags | doc_keywords)
        
        framing_mode = "probe"
        
        # Compare embedded resume words against embedded tags
        if doc_combined_keys and word_embs:
            tag_embs = embed_texts(doc_combined_keys)
            max_sim = 0.0
            
            for w_emb in word_embs:
                for t_emb in tag_embs:
                    sim = np.dot(w_emb, t_emb) / (np.linalg.norm(w_emb) * np.linalg.norm(t_emb))
                    if sim > max_sim:
                        max_sim = sim
                        
            if max_sim > TAG_SIM_THRESHOLD:
                framing_mode = "verify"
                
        pass2_items.append((qid, doc, framing_mode, emb))

    # -- PASS 3: Rank with CrossEncoder --
    ce = get_cross_encoder()
    
    full_query = (resume_text or "") + "\n" + (jd_text or "")
    ce_pairs = [[full_query, doc] for _, doc, _, _ in pass2_items]
    ce_scores = ce.predict(ce_pairs).tolist()

    ranked_candidates = sorted(
        zip([item[0] for item in pass2_items], [item[2] for item in pass2_items], ce_scores, [item[3] for item in pass2_items]),
        key=lambda x: x[2],
        reverse=True
    )
    
    print(f"\n  [RERANKER] Top scores for query:")
    for qid, framing, score, _ in ranked_candidates[:5]:
        print(f"    - {qid} [{framing.upper()}]: score={score:.4f}")

    # Deduplicate results using vector cosine similarity
    final_results = []
    
    for qid, framing, score, emb in ranked_candidates:
        if len(final_results) >= k:
            break
            
        emb_arr = np.array(emb)
        is_duplicate = False
        
        for sel_qid, _ in final_results:
            # Find the emb for sel_qid in pass1_items
            sel_emb = next(np.array(item[3]) for item in pass1_items if item[0] == sel_qid)
            sim = np.dot(emb_arr, sel_emb) / (np.linalg.norm(emb_arr) * np.linalg.norm(sel_emb))
            if sim > _DEDUP_THRESHOLD:
                is_duplicate = True
                break
                
        if not is_duplicate:
            final_results.append((qid, framing))

    return final_results