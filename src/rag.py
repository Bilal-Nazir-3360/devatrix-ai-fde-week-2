import os
import re
import sys
from dotenv import load_dotenv
from google import genai
from retrieval import build_index, retrieve, DEFAULT_THRESHOLD

# Read the key, model name and chunk size from .env
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "200"))
TOP_K = 3

REFUSAL = "Sorry, I could not find this in my sources, so I can't answer it."
DISCLAIMER = "(Unofficial practice assistant. Check the MIT Registrar website for official information.)"

# Build the TF-IDF index once, when the script starts
index = build_index(CHUNK_SIZE)


def build_prompt(question, results):
    """Put the retrieved chunks and the rules into one prompt."""
    evidence = ""
    for chunk, score in results:
        evidence = evidence + "[" + chunk["chunk_id"] + "] (" + chunk["section"] + ")\n"
        evidence = evidence + chunk["text"] + "\n\n"

    prompt = (
        "You are an unofficial practice assistant for MIT Registrar information.\n"
        "Answer the question using ONLY the evidence below. Do not use outside knowledge.\n"
        "Rules:\n"
        "1. After each fact, add the chunk ID it came from, like [S2-C01].\n"
        "2. If the evidence does not contain the answer, reply with exactly: INSUFFICIENT_EVIDENCE\n"
        "3. If the question is too vague (for example it does not say which term or which deadline), "
        "ask a short clarifying question instead of guessing.\n"
        "4. If two pieces of evidence give different dates for the same thing, "
        "mention both and say they differ.\n"
        "5. Keep the answer short.\n\n"
        "Evidence:\n" + evidence +
        "Question: " + question
    )
    return prompt


def ask_gemini(prompt):
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model=model_name, contents=prompt)
    return response.text


def answer_question(question):
    """Retrieve, check the threshold, then (only if needed) ask Gemini."""
    top3 = retrieve(question, index, k=TOP_K)
    best_score = float(top3[0][1])

    result = {
        "question": question,
        "best_score": round(best_score, 3),
        "retrieved": [chunk["chunk_id"] for chunk, score in top3],
        "refused": False,
        "answer": "",
        "sources": [],
        "error": None,
    }

    # Step 1: refuse without calling Gemini if the best score is too low
    if best_score < DEFAULT_THRESHOLD:
        result["refused"] = True
        result["answer"] = REFUSAL
        return result

    # Step 2: ask Gemini, giving it only the retrieved chunks
    prompt = build_prompt(question, top3)
    try:
        text = ask_gemini(prompt)
    except Exception as error:
        result["error"] = str(error)
        result["answer"] = "The answer service had a problem. Please try again."
        return result

    # Step 3: if Gemini says the evidence is not enough, refuse
    if "INSUFFICIENT_EVIDENCE" in text:
        result["refused"] = True
        result["answer"] = REFUSAL
        return result

    result["answer"] = text.strip()

    # Step 4: find the chunk IDs Gemini cited, and keep only real ones
    cited_ids = re.findall(r"S\d-C\d+", text)
    for chunk, score in top3:
        if chunk["chunk_id"] in cited_ids:
            result["sources"].append({
                "chunk_id": chunk["chunk_id"],
                "section": chunk["section"],
                "url": chunk["url"],
                "access_date": chunk["access_date"],
            })
    return result


def show(result):
    print("=" * 70)
    print("Q:", result["question"])
    print("   best score:", result["best_score"], "| retrieved:", " ".join(result["retrieved"]))
    if result["refused"]:
        print("   (refused)")
    if result["error"]:
        print("   error:", result["error"])
    print("A:", result["answer"])
    if len(result["sources"]) > 0:
        print("Sources:")
        for s in result["sources"]:
            print("   ", s["chunk_id"], "|", s["section"], "|", s["url"], "| accessed", s["access_date"])
    print(DISCLAIMER)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        questions = [" ".join(sys.argv[1:])]
    else:
        questions = [
            "When is the last day of classes in fall 2026?",
            "When does spring registration start?",
            "What is the deadline to apply for on-campus housing?",
            "How much is undergraduate tuition?",
        ]
    for q in questions:
        show(answer_question(q))