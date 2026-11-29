# AGENTS.md

Project: HIT (Shenzhen) probability course learning agent focused on error diagnosis and unhinted variant retests.

Read `docs/DESIGN.md` before any work. It is the spec. Update it when facts or decisions change.

## Rules

- Source materials in the repo root (PDFs, zip) are read-only. Never modify or commit them. Extract into `data/raw/` (git-ignored).
- Zip entry names are UTF-8 without the UTF-8 flag: decode with `name.encode('cp437').decode('utf-8')`; skip `__MACOSX/`.
- The textbook PDF is scanned (no text layer). Printed page != PDF page; known example: printed P.34 = PDF page 46. Verify offsets per chapter.
- Text extracted from PDFs garbles formulas. Read formulas from rendered page images.
- Every numeric answer must come from code (SymPy/SciPy). The LLM never supplies final numbers.
- Only show textbook references marked `verified: true`.
- LLM config lives in `.env` (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`). Never log or commit the key.
- Generated exam-style questions must be solvable by hand (no calculator in the real exam).
- Keep it simple: no extra agent frameworks, no speculative abstractions or config.
- Automate everything code or the model can do. Send to the user only the items listed in `docs/DESIGN.md` section 15, via `docs/REVIEW.md`, phrased as specific questions.
- Work one phase at a time. At the end of each phase, run the checks, report what was verified, and update progress in `docs/DESIGN.md`.
