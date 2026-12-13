import json
import os
import re
import sys
import time
from rag import answer_question

# Default is the development set. Do NOT pass "heldout" until you are ready.
which = sys.argv[1] if len(sys.argv) > 1 else "dev"

with open(f"tests/{which}_questions.json", encoding="utf-8") as f:
    questions = json.load(f)

records = []
counts = {"refuse_ok": 0, "refuse_total": 0, "answer_ok": 0, "answer_total": 0,
          "any_hit": 0, "all_hit": 0, "source_total": 0,
          "cites_valid": 0, "cites_total": 0, "errors": 0}

for q in questions:
    r = answer_question(q["question"])

    # Which sources were in the top 3?
    retrieved_sources = []
    for chunk_id in r["retrieved"]:
        source_id = chunk_id.split("-")[0]
        if source_id not in retrieved_sources:
            retrieved_sources.append(source_id)

    # Source checks (only for questions that expect a source)
    any_hit = None
    all_hit = None
    if len(q["expected_sources"]) > 0:
        counts["source_total"] += 1
        any_hit = False
        all_hit = True
        for s in q["expected_sources"]:
            if s in retrieved_sources:
                any_hit = True
            else:
                all_hit = False
        if any_hit:
            counts["any_hit"] += 1
        if all_hit:
            counts["all_hit"] += 1

    # Did the system behave as expected? (answer / refuse / clarify)
    expected = q["expected_behavior"]
    behavior_ok = None
    if expected == "answer":
        counts["answer_total"] += 1
        behavior_ok = (not r["refused"]) and r["error"] is None
        if behavior_ok:
            counts["answer_ok"] += 1
    elif expected == "refuse":
        counts["refuse_total"] += 1
        behavior_ok = r["refused"]
        if behavior_ok:
            counts["refuse_ok"] += 1
    # "clarify" questions are checked by hand, so behavior_ok stays None

    # Are all cited chunk IDs real (were they in the top 3)?
    cited = re.findall(r"S\d-C\d+", r["answer"])
    cites_valid = None
    if len(cited) > 0:
        counts["cites_total"] += 1
        cites_valid = True
        for c in cited:
            if c not in r["retrieved"]:
                cites_valid = False
        if cites_valid:
            counts["cites_valid"] += 1

    if r["error"]:
        counts["errors"] += 1

    print("=" * 70)
    print(f"{q['id']} [{q['type']}] {q['question']}")
    print("   expected behavior:", expected, "| expected sources:", q["expected_sources"])
    print("   note:", q["note"])
    print("   best score:", r["best_score"], "| retrieved:", " ".join(r["retrieved"]))
    print("   refused:", r["refused"], "| behavior ok:", behavior_ok,
          "| any source hit:", any_hit, "| all sources hit:", all_hit, "| citations valid:", cites_valid)
    print("   ANSWER:", r["answer"])

    records.append({
        "question_id": q["id"],
        "type": q["type"],
        "question": q["question"],
        "expected_behavior": expected,
        "expected_sources": q["expected_sources"],
        "note": q["note"],
        "best_score": r["best_score"],
        "retrieved": r["retrieved"],
        "refused": r["refused"],
        "answer": r["answer"],
        "error": r["error"],
        "behavior_ok": behavior_ok,
        "any_source_hit": any_hit,
        "all_sources_hit": all_hit,
        "citations_valid": cites_valid,
        "supported": None,
    })

    # Wait a few seconds after a Gemini call to respect free-tier limits
    if not r["refused"]:
        time.sleep(6)

print()
print("=" * 70)
print(f"SUMMARY ({which} set)")
print(f"   correctly refused (unsupported):   {counts['refuse_ok']}/{counts['refuse_total']}")
print(f"   correctly answered (answerable):   {counts['answer_ok']}/{counts['answer_total']}")
print(f"   any expected source in top 3:      {counts['any_hit']}/{counts['source_total']}")
print(f"   ALL expected sources in top 3:     {counts['all_hit']}/{counts['source_total']}")
print(f"   answers with valid citations:      {counts['cites_valid']}/{counts['cites_total']}")
print(f"   Gemini errors:                     {counts['errors']}")
print("   'supported' still needs to be labeled by hand.")

os.makedirs("results", exist_ok=True)
with open(f"results/{which}_answers.json", "w", encoding="utf-8") as f:
    json.dump(records, f, indent=2)
print(f"Saved results/{which}_answers.json")