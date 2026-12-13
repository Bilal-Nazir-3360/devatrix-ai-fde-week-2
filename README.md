# University Information Assistant (Week 2: RAG)

> **Unofficial practice assistant.** This is a learning project, not an official MIT service. Always check the [MIT Registrar](https://registrar.mit.edu/) for official information.

A small question-answering tool that answers MIT Registrar questions **only from three fixed web pages**, not from the language model's memory. It uses CPU-only TF-IDF retrieval, cites the chunks it used, and refuses clearly when the evidence is not enough.

Built for the Devatrix Engineering Fellowship, Week 2 (Document search and grounded answers).

## How it works

1. **Prepare**: short summaries of three MIT Registrar pages are stored in `data/excerpts.json` and split into word chunks with stable IDs like `S2-C01` (`src/chunking.py`).
2. **Retrieve**: a TF-IDF index (scikit-learn) finds the top 3 chunks by cosine similarity (`src/retrieval.py`).
3. **Refuse early**: if the best score is below the threshold (0.20), the assistant refuses and Gemini is never called (`src/rag.py`).
4. **Answer**: otherwise only the top 3 chunks are sent to Gemini with rules: answer from evidence only, cite chunk IDs, reply `INSUFFICIENT_EVIDENCE` if the answer is not there, ask for clarification if the question is vague, and mention both dates if sources disagree.
5. **Check**: cited chunk IDs are compared with the retrieved ones, and only real ones are shown in the Sources list with section, URL and access date.

No hosted vector database and no paid embeddings are used.

## Sources

Original pages are linked, not copied. `data/excerpts.json` holds short factual summaries written in my own words, each with source ID, section, URL and access date.

| ID | Page | URL | Accessed |
|---|---|---|---|
| S1 | Registration information | https://registrar.mit.edu/registration-academics/registration-information | 2026-12-13 |
| S2 | Academic calendar | https://registrar.mit.edu/calendar | 2026-12-13 |
| S3 | Key dates | https://registrar.mit.edu/calendar/current-key-dates | 2026-12-13 |

See `data/source_manifest.json`. To recreate the data, open each page and summarize the sections listed in `data/excerpts.json`.

## Setup

Python 3.10 or newer is needed. Everything runs on CPU with a free-tier Gemini key.

~~~powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
~~~

Copy `.env.example` to `.env` and fill in your own free-tier Gemini key. Never commit `.env`.

~~~
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
SIMILARITY_THRESHOLD=0.20
CHUNK_SIZE=200
~~~

## Run

~~~powershell
python src/chunking.py                    # builds data/chunks_100.json and data/chunks_200.json
python src/retrieval.py                   # demo: top 3 chunks and scores
python src/evaluation.py                  # retrieval-only comparison on the dev questions
python src/rag.py "When is the last day of classes in fall 2026?"
python src/evaluate_answers.py            # full pipeline on dev questions (add "heldout" for the held-out set)
python src/apply_labels.py dev            # writes the hand labels into results/dev_answers.json
~~~

Note: `evaluate_answers.py` overwrites the answers file, so run `apply_labels.py` again after it. Gemini answers can vary slightly between runs.

## Sample output

~~~
Q: When is the last day of classes in fall 2026?
   best score: 0.37 | retrieved: S3-C01 S2-C01 S2-C02
A: The last day of classes for Fall 2026 is Thursday, December 10 [S3-C01, S2-C01].
Sources:
    S3-C01 | Fall 2026 key dates / ... | https://registrar.mit.edu/calendar/current-key-dates | accessed 2026-12-13
    (S2-C01 is also listed in the real output, omitted here for brevity)

Q: What is the deadline to apply for on-campus housing?
   best score: 0.171 | retrieved: S2-C02 S2-C01 S1-C01
   (refused)
A: Sorry, I could not find this in my sources, so I can't answer it.
~~~

## Chunk size comparison (development questions only)

| | 100 words (8 chunks) | 200 words (4 chunks) |
|---|---|---|
| Expected source in top 3 | 7/7, all at rank 1 | 7/7, one at rank 2 |
| Lowest score among answerable questions | 0.247 | 0.228 |
| Highest score among unsupported questions | 0.318 | 0.171 |
| Threshold that separates them | none | any value from 0.18 to 0.22 |

Smaller chunks ranked slightly better, but the housing question (unsupported, 0.318) scored higher than three answerable questions, so no threshold could separate them. At 200 words there is a clear gap, so **chunk size 200 with threshold 0.20** was chosen. Settings were frozen before the held-out run (`results/frozen_settings.json`).

## Results

Results were generated with `gemini-3.5-flash-lite` on the free tier on 2026-12-13.

| | Development (10) | Held-out (10) |
|---|---|---|
| Answerable questions answered | 7/7 | 6/6 |
| Unsupported questions refused | 2/2 | 2/2 |
| Expected source in top 3 (any) | 7/7 | 7/7 |
| All expected sources in top 3 | 6/7 | 6/7 |
| Answers with valid citations | 7/7 | 6/6 |
| Answers fully supported (hand-labeled) | 6/7 (1 partial) | 6/6 |
| Gemini errors | 0 | 0 |

Question mix: development = 6 answerable (D01-D06) plus 1 conflicting-source ambiguous question scored as answerable (D09), 2 unsupported (D07, D08), 1 underspecified ambiguous (D10). Held-out = 6 answerable, 2 unsupported, 2 ambiguous (H09, H10). The ambiguous questions are not counted in the table above, so the held-out table does not show that H10 was refused (see Failures).

"Supported" means every fact in the answer appears in the cited chunks. I checked each answer by hand (`results/*_labels.json`). Ambiguous questions are judged by reading: D10 and H09 asked for clarification or refused (acceptable), H10 failed (below).

Question files: `tests/dev_questions.json`, `tests/heldout_questions.json`. Raw outputs: `results/`.

## Failures

- **D09 (dev), "When does spring registration start?"**: answered with January 19 (supported), but S3 lists Registration Week as January 25 to 29. The S3 chunk was not retrieved, so the conflict was not mentioned. Partial answer.
- **H10 (held-out), "When do classes start?"**: the question names no term (fall or spring), so the expected behavior was to give both dates or ask which term. The right chunks were retrieved, but the best score (0.109) was below the threshold, so the assistant refused. TF-IDF cannot link "start" with "first day of classes". Counted as a failure. I did not fix it after seeing the held-out result, because the settings were frozen.

## Known limits

- Only 3 pages, 9 summarized sections, and 10 + 10 questions. The numbers are small-sample evidence, not proof.
- At 200 words the corpus has only 4 chunks, so the top 3 holds most of it and "expected source in top 3" is an easy test at that size (at 100 words it is 3 of 8). The rank of the expected source and the refusal behavior are the more informative signals.
- TF-IDF matches words, not meaning, so synonyms are missed ("start" vs "begins").
- The threshold gap at 200 words is narrow (0.171 vs 0.228). Unsupported questions that share common words (like "deadline") score above zero, so Gemini's `INSUFFICIENT_EVIDENCE` rule is a second safety layer.
- Questions below the threshold are refused rather than answered with a clarifying question.
- Dates reflect the pages on 2026-12-13 and may change. Summaries were not checked after that date.
- Two unsupported questions (D08, H08) were swapped for harder ones before the held-out set was ever run, because the first versions scored exactly 0 and did not test the threshold. No settings were changed because of this swap.
- No temperature is set, so Gemini answers can vary a little between runs.
- The free Gemini tier can return temporary "high demand" (503) errors and has rate limits.

## Future work

Synonym handling or query expansion, a re-ranking step, more unsupported questions that share vocabulary with the sources, and automatic clarifying questions below the threshold.

## Repository layout

~~~
README.md, requirements.txt, .env.example, .gitignore
src/        chunking.py, retrieval.py, rag.py, evaluation.py, evaluate_answers.py, apply_labels.py, practice.py
data/       source_manifest.json, excerpts.json, chunks_100.json, chunks_200.json
tests/      dev_questions.json, heldout_questions.json
results/    retrieval and answer results, hand labels, frozen_settings.json
~~~

## Credits and AI assistance

Source pages: MIT Registrar (links above), used as a learning corpus. Libraries: scikit-learn, google-genai, python-dotenv.

I used AI assistants for guidance and help drafting code. I ran every script, reviewed the outputs, and checked the answer labels against the source chunks myself.