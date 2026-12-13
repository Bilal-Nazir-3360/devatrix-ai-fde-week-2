import json

# Read the excerpts we saved earlier
with open("data/excerpts.json", encoding="utf-8") as f:
    excerpts = json.load(f)


def make_chunks(chunk_size):
    """Split each source into chunks of about chunk_size words."""
    chunks = []

    # Find the source IDs in order: S1, S2, S3
    source_ids = []
    for e in excerpts:
        if e["source_id"] not in source_ids:
            source_ids.append(e["source_id"])

    for source_id in source_ids:
        # Put all words of this source in one list.
        # Keep a second list that remembers which section each word came from.
        words = []
        word_sections = []
        url = ""
        access_date = ""
        for e in excerpts:
            if e["source_id"] == source_id:
                url = e["url"]
                access_date = e["access_date"]
                for word in e["text"].split():
                    words.append(word)
                    word_sections.append(e["section"])

        # Work out where each chunk starts and ends
        ranges = []
        for start in range(0, len(words), chunk_size):
            end = min(start + chunk_size, len(words))
            ranges.append([start, end])

        # If the last chunk is very short, join it to the one before it
        if len(ranges) > 1 and (ranges[-1][1] - ranges[-1][0]) < chunk_size // 2:
            last = ranges.pop()
            ranges[-1][1] = last[1]

        # Build the chunk records with stable IDs like S2-C01
        number = 1
        for start, end in ranges:
            sections = []
            for s in word_sections[start:end]:
                if s not in sections:
                    sections.append(s)

            chunks.append({
                "chunk_id": f"{source_id}-C{number:02d}",
                "source_id": source_id,
                "section": " / ".join(sections),
                "url": url,
                "access_date": access_date,
                "text": " ".join(words[start:end]),
            })
            number += 1

    return chunks


# Make chunks for both sizes and save each one to its own file
for size in [100, 200]:
    chunks = make_chunks(size)
    with open(f"data/chunks_{size}.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)

    print(f"Chunk size {size}: {len(chunks)} chunks")
    for c in chunks:
        print("  ", c["chunk_id"], len(c["text"].split()), "words |", c["section"])