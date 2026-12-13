import os
from dotenv import load_dotenv
from google import genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Read the key and model name from the .env file
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL")

# 1. Our five passages, each with an ID
passages = [
    {"id": "P1", "text": "The registrar's office helps students register for classes each term."},
    {"id": "P2", "text": "The academic calendar lists the first day of classes and the last day of exams."},
    {"id": "P3", "text": "Students can add or drop a course before the add/drop deadline without a penalty."},
    {"id": "P4", "text": "An official transcript is a record of all courses and grades and can be requested from the registrar."},
    {"id": "P5", "text": "To graduate, students must complete all degree requirements and submit a graduation application."},
]

# 2. Turn passages into TF-IDF numbers
texts = [p["text"] for p in passages]
vectorizer = TfidfVectorizer(stop_words="english")
passage_vectors = vectorizer.fit_transform(texts)


# 3. Find the best passages for a question
def retrieve(question, k=2, threshold=0.1):
    question_vector = vectorizer.transform([question])
    scores = cosine_similarity(question_vector, passage_vectors)[0]
    ranked = sorted(zip(passages, scores), key=lambda x: x[1], reverse=True)
    top = ranked[:k]
    return [(p, s) for p, s in top if s >= threshold]


# 4. Ask Gemini, giving it ONLY the passages we found
def ask_gemini(question, results):
    # Put the passages into one block of text
    evidence = ""
    for passage, score in results:
        evidence = evidence + passage["id"] + ": " + passage["text"] + "\n"

    prompt = (
        "Answer the question using ONLY the passages below.\n"
        "If the passages do not contain the answer, say: I don't know.\n"
        "At the end, write the source IDs you used, like: Sources: P4\n\n"
        "Passages:\n" + evidence + "\n"
        "Question: " + question
    )

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model=model_name, contents=prompt)
    return response.text


# 5. Put it all together
question = "How do I get a copy of my transcript?"
# question = "What is the cafeteria menu?"

print("Question:", question)
results = retrieve(question)

if not results:
    # Nothing relevant found, so we refuse without calling Gemini
    print("Sorry, I could not find this in my documents.")
else:
    try:
        answer = ask_gemini(question, results)
        print("Answer:", answer)
    except Exception as error:
        print("Gemini call failed:", error)