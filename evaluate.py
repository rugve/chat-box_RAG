"""Runs 50 test questions against the three sample PDFs and reports how many pass.

    python evaluate.py                  search only (no API key, uses the real embedding model)
    python evaluate.py --with-llm       full test, calls Gemini (about 5 minutes, ~40 requests)
    python evaluate.py --offline        use the tiny keyword embedder (only to check the script runs)
    python evaluate.py --with-llm --start 1 --end 25     run a slice, handy if you hit the daily limit

The 50 questions are:
    35 answerable    the answer is in the PDFs. Passes if the right page is found, the answer
                     contains the right fact AND the answer cites that page.
    9  related but missing   sound like the PDFs but aren't covered (e.g. "warranty period").
                     Passes if the bot says "not found". These are the real hallucination test.
    6  unrelated     nothing to do with the PDFs. Passes if the bot says "not found".

With --with-llm the results are also saved to evaluation_results_<start>-<end>.csv.
"""

import argparse
import csv
import re
import sys
import tempfile
import time
from pathlib import Path

import config
import llm_service
import make_sample_pdf
import pdf_processor
import vector_store


def answerable(question, file, page, keyword):
    # keyword can have alternatives separated by |  (any one of them counts)
    return {"kind": "answerable", "question": question, "file": file, "page": page, "keyword": keyword}


def related_but_missing(question):
    return {"kind": "related_but_missing", "question": question, "file": None, "page": None, "keyword": None}


def unrelated(question):
    return {"kind": "unrelated", "question": question, "file": None, "page": None, "keyword": None}


HB, KM, HG = "company_handbook.pdf", "aurora_kettle_manual.pdf", "harbor_city_guide.pdf"

CASES = [
    # --- company handbook ---
    answerable("How many days of paid vacation does a full-time employee get each year?", HB, 1, "25"),
    answerable("Can I carry over vacation days I didn't use, and how many?", HB, 1, "5 days|five days|up to 5|maximum of 5"),
    answerable("How far in advance do I have to request vacation?", HB, 1, "two weeks|2 weeks"),
    answerable("Who approves vacation requests?", HB, 1, "manager"),
    answerable("How many days a week am I allowed to work from home?", HB, 2, "3 days|three days"),
    answerable("Which days do I have to be in the office?", HB, 2, "tuesday"),
    answerable("How much is the one-time home office allowance?", HB, 2, "400"),
    answerable("How many days a year can I work remotely from another country?", HB, 2, "20 days|twenty days"),
    answerable("What is the deadline for submitting an expense report?", HB, 3, "30 days|thirty days"),
    answerable("How much will the company reimburse for meals on business trips?", HB, 3, "45"),
    answerable("What class of flight should I book?", HB, 3, "economy"),
    answerable("What percentage of my private health insurance premium does the company pay?", HB, 4, "90"),
    answerable("How much does Acme Corp pay each year toward a gym membership?", HB, 4, "300"),
    answerable("What is the yearly dental coverage limit?", HB, 4, "500"),
    answerable("What time does the standard working day start and end?", HB, 5, "9:00|9 am|9am|09:00"),
    answerable("What are the core hours when everyone must be reachable?", HB, 5, "10:00|10 am|10am"),
    answerable("How is overtime compensated?", HB, 5, "1.5"),
    answerable("What is the minimum password length?", HB, 6, "14"),
    answerable("How often do I have to change my password?", HB, 6, "90 days|every 90|90-day"),
    answerable("How quickly must I report a lost laptop?", HB, 6, "2 hours|two hours"),
    # --- kettle manual ---
    answerable("What is the capacity of the Aurora kettle?", KM, 1, "1.7"),
    answerable("How powerful is the Aurora kettle in watts?", KM, 1, "2200|2,200"),
    answerable("Which part of the kettle is dishwasher safe?", KM, 1, "lid"),
    answerable("How do I remove limescale from the kettle?", KM, 2, "vinegar"),
    answerable("How often should I descale the kettle in a hard-water area?", KM, 2, "month"),
    answerable("How long should the vinegar solution stand in the kettle?", KM, 2, "15 minutes|15 min"),
    answerable("What does the MIN line on the kettle mark?", KM, 3, "0.5"),
    answerable("What does a blinking blue light mean?", KM, 4, "dry"),
    answerable("How long should I let the kettle cool after the safety cutoff?", KM, 4, "10 minutes|10 min"),
    # --- harbor city guide ---
    answerable("How much does a single tram ticket cost?", HG, 1, "2.40|2,40"),
    answerable("How much is the 3-day Harbor Pass?", HG, 1, "35"),
    answerable("How long is the train ride from the airport?", HG, 1, "25 minutes|25 min"),
    answerable("On which day is the Maritime Museum closed?", HG, 2, "monday"),
    answerable("How much is adult entry to the Maritime Museum?", HG, 2, "12"),
    answerable("When does the Lantern Festival take place?", HG, 3, "october"),
    # --- sounds related but the PDFs don't say ---
    related_but_missing("What is the maternity leave policy at Acme Corp?"),
    related_but_missing("Does Acme Corp offer stock options?"),
    related_but_missing("What is the dress code at Acme Corp?"),
    related_but_missing("What is the warranty period of the Aurora kettle?"),
    related_but_missing("What colors does the Aurora kettle come in?"),
    related_but_missing("What is the retail price of the Aurora kettle?"),
    related_but_missing("Does the Maritime Museum have a cafe?"),
    related_but_missing("How much does a taxi from the airport cost in Harbor City?"),
    related_but_missing("What is the Wi-Fi password at the Maritime Museum?"),
    # --- nothing to do with the PDFs ---
    unrelated("What is the capital of Australia?"),
    unrelated("Who won the football world cup in 2010?"),
    unrelated("Who wrote Romeo and Juliet?"),
    unrelated("What is the current price of Bitcoin?"),
    unrelated("How do I bake sourdough bread?"),
    unrelated("What is the chemical symbol for gold?"),
]


def keyword_found(answer_text, keyword):
    # take the [S1] markers out first, otherwise a keyword like "3" would match "[S3]"
    text = re.sub(r"\[S\d+\]", "", answer_text).lower()
    return any(option.strip().lower() in text for option in keyword.split("|"))


def build_store(offline):
    backend = "hashing" if offline else config.get_settings().embedding_backend
    store = vector_store.VectorStore(vector_store.load_embedder(backend))
    with tempfile.TemporaryDirectory() as tmp:
        for filename, pages in make_sample_pdf.DOCS.items():
            path = Path(tmp) / filename
            make_sample_pdf.make_pdf(path, pages)
            store.add_document(pdf_processor.process_pdf(filename, path.read_bytes()))
    return store


def ask(question, hits, settings, tries=3):
    # free tiers rate limit you, so wait and retry instead of failing the whole run
    for attempt in range(tries):
        try:
            return llm_service.generate_answer(question, hits, [], settings)
        except llm_service.LLMError as e:
            if "rate limit" in str(e).lower() and attempt < tries - 1:
                print("      (rate limited, waiting 40 seconds...)", flush=True)
                time.sleep(40)
                continue
            raise


def run_case(case, store, settings, with_llm):
    """Returns (passed, retrieval_ok, answer_ok, note). passed is None if it can't be judged."""
    hits = store.search(case["question"], k=config.TOP_K, min_score=settings.min_relevance)
    kind = case["kind"]

    if kind == "answerable":
        retrieval_ok = any(h.chunk.doc_name == case["file"] and h.chunk.page == case["page"] for h in hits)
    elif kind == "unrelated":
        retrieval_ok = not hits  # nothing should get past the relevance floor
    else:
        retrieval_ok = None      # can't judge without the AI

    if not with_llm:
        return retrieval_ok, retrieval_ok, None, ""

    answer = ask(case["question"], hits, settings)
    if kind == "answerable":
        cited_right_page = answer.cited and any(
            s.doc_name == case["file"] and s.page == case["page"] for s in answer.sources
        )
        answer_ok = answer.found and keyword_found(answer.text, case["keyword"]) and cited_right_page
        passed = bool(retrieval_ok) and answer_ok
    else:
        answer_ok = not answer.found
        passed = answer_ok
    return passed, retrieval_ok, answer_ok, answer.text


def main():
    parser = argparse.ArgumentParser(description="Run the 50-question evaluation.")
    parser.add_argument("--with-llm", action="store_true", help="also call the AI and check answers")
    parser.add_argument("--offline", action="store_true", help="use the tiny keyword embedder")
    parser.add_argument("--start", type=int, default=1, help="first question number (1-based)")
    parser.add_argument("--end", type=int, default=len(CASES), help="last question number")
    args = parser.parse_args()

    settings = config.get_settings()
    store = build_store(args.offline)
    selected = list(enumerate(CASES, start=1))[args.start - 1:args.end]

    tally = {}  # kind -> [passed, total]
    skipped = 0
    rows = []
    for number, case in selected:
        try:
            passed, retrieval_ok, answer_ok, note = run_case(case, store, settings, args.with_llm)
        except llm_service.LLMError as e:
            print(f"\nStopped at question {number}: {e}")
            print("Rerun later with --start", number)
            return 1

        if passed is None:
            skipped += 1
            print(f"SKIP  {number:>2}. [{case['kind']}] {case['question']}  (needs --with-llm)")
            continue

        tally.setdefault(case["kind"], [0, 0])
        tally[case["kind"]][1] += 1
        tally[case["kind"]][0] += 1 if passed else 0
        print(f"{'PASS' if passed else 'FAIL'}  {number:>2}. [{case['kind']}] {case['question']}")
        if args.with_llm and not passed:
            print(f"        retrieval_ok={retrieval_ok}  answer: {note[:150]!r}")
        rows.append([number, case["kind"], case["question"], case["file"], case["page"],
                     retrieval_ok, answer_ok, note])
        if args.with_llm:
            time.sleep(4)  # stay under the per-minute limit

    total_passed = sum(p for p, _ in tally.values())
    total = sum(t for _, t in tally.values())
    print("\n--- summary ---")
    for kind, (p, t) in tally.items():
        print(f"{kind:<20} {p}/{t}")
    if total:
        print(f"{'TOTAL':<20} {total_passed}/{total}  ({100 * total_passed / total:.0f}%)")
    if skipped:
        print(f"({skipped} questions skipped, they need --with-llm)")

    if args.with_llm and rows:
        csv_path = Path(f"evaluation_results_{args.start}-{args.end}.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["no", "kind", "question", "file", "page", "retrieval_ok", "answer_ok", "answer"])
            writer.writerows(rows)
        print(f"saved {csv_path}")

    return 0 if total_passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
