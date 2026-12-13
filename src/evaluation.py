import json
import os
import sys
from retrieval import build_index, retrieve

# Which question file to use. Default is the development set.
which = sys.argv[1] if len(sys.argv) > 1 else "dev"

with open(f"tests/{which}_questions.json", encoding="utf-8") as f:
    questions = json.load(f)

thresholds_to_try = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
all_records = []

for size in [100, 200]:
    index = build_index(size)
    print("=" * 70)
    print(f"CHUNK SIZE {size}")

    hits = 0
    checked = 0
    answerable_scores = []
    unsupported_scores = []

    for q in questions:
        results = retrieve(q["question"], index, k=3)
        best_score = results[0][1]

        # Write the top 3 chunks as one line of text
        top3_text = ""
        for chunk, score in results:
            top3_text = top3_text + f"{chunk['chunk_id']}({score:.3f}) "

        # Find the rank (1, 2 or 3) of the first chunk from an expected source
        first_rank = None
        rank = 1
        for chunk, score in results:
            if chunk["source_id"] in q["expected_sources"] and first_rank is None:
                first_rank = rank
            rank = rank + 1

        print()
        print(f"{q['id']} [{q['type']}] {q['question']}")
        print("   top 3:", top3_text)

        hit = None
        if len(q["expected_sources"]) > 0:
            checked = checked + 1
            if first_rank is not None:
                hits = hits + 1
                hit = True
                print(f"   expected source in top 3: YES (rank {first_rank})")
            else:
                hit = False
                print("   expected source in top 3: NO   <-- miss")
        else:
            print(f"   no source expected. best score = {best_score:.3f}")

        if q["type"] == "answerable":
            answerable_scores.append(best_score)
        if q["type"] == "unsupported":
            unsupported_scores.append(best_score)

        # Save a record so we can put the results in the README later
        top3_list = []
        for chunk, score in results:
            top3_list.append({
                "chunk_id": chunk["chunk_id"],
                "source_id": chunk["source_id"],
                "score": round(float(score), 3),
            })
        all_records.append({
            "question_id": q["id"],
            "chunk_size": size,
            "expected_sources": q["expected_sources"],
            "top3": top3_list,
            "hit": hit,
        })

    print()
    print(f"SUMMARY for chunk size {size}")
    print(f"   expected source in top 3: {hits}/{checked}")
    print(f"   lowest best-score among answerable questions:   {min(answerable_scores):.3f}")
    print(f"   highest best-score among unsupported questions: {max(unsupported_scores):.3f}")
    print()
    print("   threshold | answerable wrongly refused | unsupported wrongly answered")
    for t in thresholds_to_try:
        wrongly_refused = 0
        for s in answerable_scores:
            if s < t:
                wrongly_refused = wrongly_refused + 1
        wrongly_answered = 0
        for s in unsupported_scores:
            if s >= t:
                wrongly_answered = wrongly_answered + 1
        print(f"   {t:<9} | {wrongly_refused}/{len(answerable_scores)}"
              f"                        | {wrongly_answered}/{len(unsupported_scores)}")

os.makedirs("results", exist_ok=True)
with open(f"results/{which}_retrieval_results.json", "w", encoding="utf-8") as f:
    json.dump(all_records, f, indent=2)
print()
print(f"Saved results/{which}_retrieval_results.json")