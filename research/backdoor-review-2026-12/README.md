# Backdoor detection review, December 2026: search record

Everything needed to rerun or audit the search behind `docs/research/backdoor-detection-review.md`.

| File | What it is |
| --- | --- |
| `search_arxiv.py` | The 21 arXiv API queries (step 2) |
| `arxiv_search_log.json` | Each query, its total hit count and the time it ran |
| `arxiv_candidates.json` | The 451 unique candidates with abstracts |
| `arxiv_foundational_verified.json` | The 23 papers looked up by ID (step 4) |
| `raw/` | Every API response as received, written once with a UTC timestamp: arXiv Atom XML, Hugging Face and Kaggle JSON, and the Reddit 403 responses |

Rerun the arXiv step with `python3 -I research/backdoor-review-2026-12/search_arxiv.py`. Results will differ as new papers appear; the files here are the record of 21 December 2026.
