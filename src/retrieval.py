import json
import os
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Read settings from .env (threshold defaults to 0.1 if not set)
load_dotenv()
DEFAULT_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.20"))


def build_index(chunk_size):
    """Load the chunks for one chunk size and turn them into TF-IDF numbers."""
    with open(f"data/chunks_{chunk_size}.json", encoding="utf-8") as f:
        chunks = json.load(f)

    texts = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(texts)

    return {"chunks": chunks, "vectorizer": vectorizer, "matrix": matrix}


def retrieve(question, index, k=3):
    """Return the top k chunks with their scores (no threshold applied here)."""
    question_vector = index["vectorizer"].transform([question])
    scores = cosine_similarity(question_vector, index["matrix"])[0]

    pairs = list(zip(index["chunks"], scores))
    pairs.sort(key=lambda pair: pair[1], reverse=True)
    return pairs[:k]


def keep_above_threshold(results, threshold=DEFAULT_THRESHOLD):
    """Drop any result whose score is below the threshold."""
    kept = []
    for chunk, score in results:
        if score >= threshold:
            kept.append((chunk, score))
    return kept


# Demo: try a few questions on both chunk sizes
if __name__ == "__main__":
    questions = [
        "When is the last day of classes in fall 2026?",
        "How do I register for classes?",
        "When does spring registration start?",
        "What is the late fee for registering after the deadline?",
        "What is the cafeteria menu?",
    ]

    for size in [100, 200]:
        index = build_index(size)
        print("=" * 60)
        print(f"CHUNK SIZE {size}  (threshold {DEFAULT_THRESHOLD})")
        for question in questions:
            print()
            print("Q:", question)
            for chunk, score in retrieve(question, index):
                if score >= DEFAULT_THRESHOLD:
                    label = "PASS"
                else:
                    label = "low "
                print(f"   {label} {chunk['chunk_id']}  score={score:.3f}  {chunk['section']}")