# AGENTS.md

Embeddings and vector database practice. Two corpora in two Supabase tables
with `pgvector`; the browser app is a RAG chat that routes, condenses,
retrieves, gates for relevance, and answers from retrieved rows only.

Part of [ai_engineering](https://github.com/alexisinwork/ai_engineering).

## Setup

```bash
npm install
cp .env.example .env   # fill in both keys
npm run ingest         # embed + store seed documents (Node, one time)
npm start              # browser app at localhost:5173
```

## Commands

| | |
| --- | --- |
| `npm start` | Vite dev server |
| `npm run ingest` | embed and store the corpora; chains into `eval` via `postingest` |
| `npm run eval` | calibration + routing + condenser + grounding assertions |
| `npm run build` / `npm run preview` | production bundle |

## Layout

`rag.js` is the pipeline order and holds no DOM. `index.js` owns the transcript
and makes no API calls. Every stage -- `router.js`, `condense.js`,
`relevance.js` -- is a separate file so `eval.js` can call the real thing.

Each stage takes its OpenAI client as an argument. It must not import
`config.js` or `supabaseClient.js`, which read `import.meta.env` and load only
under Vite -- a stage that does becomes unreachable from Node and therefore
untestable.

## Conventions

- **`corpora.js` is the single description of a corpus** -- source file, table,
  match function, chunk size, threshold, prompt nouns. Everything downstream is
  generic over that entry. Adding a corpus means adding an entry, not a branch.
- **Thresholds are measured, never chosen.** `eval.js` reports floor, ceiling
  and gap per corpus and fails with the number to paste back. A corpus with
  `threshold: null` is expected to fail the eval until calibrated.
- **Adding documents requires adding eval queries.** An uncovered document
  biases the threshold upward and silently starts dropping real matches.
- **Changing `MODEL` in `embeddingModel.js` invalidates every threshold.**
  Re-run `npm run ingest`; scores are not comparable across models.
- **Match functions order by `embedding <=> query asc`.** The `1 - distance desc`
  form is not the indexable operator and falls back to a sequential scan.
- `MODEL` (what gets found) and `CHAT_MODEL` (what gets said) live in separate
  files on purpose. Swapping one has no bearing on the other.

## Non-negotiables

- **Complexity and development time are not factors.** Never scope work down,
  pick a simpler approach, or skip a step because it is hard or would take
  longer. When there is a right way and a quick way, take the right way. Do not
  offer the quick way as an alternative, and do not cite effort, complexity or
  time as a reason for any decision.
- **Measure, do not guess.** Thresholds, chunk sizes, limits and model choices
  are derived from the data and the number is recorded. A guessed value that
  appears to work is the specific failure this codebase is built to prevent.
- **Evals call the real function.** Never test a copy of a code path. If a stage
  cannot be reached from Node because it reads `import.meta.env`, restructure it
  -- pass the client in as an argument -- rather than writing a second copy.
- **A prompt rule is a tendency; code is a guarantee.** Anything that must hold
  goes in code. Keep the prompt rule as well where it also shapes what the model
  *adds*, which code cannot do.
- **Failures must be visible.** Prefer a loud failure to a plausible one. An
  invented answer and a real one read identically, so silence is the dangerous
  outcome, not an error.
- **Document the failure, not just the fix.** READMEs and `THEORY.md` record
  what was tried, what it cost, and why it did not work. Do not delete that
  history when editing.

## Keys

`.env` is gitignored. Never commit it, never print a key.

Vite inlines every `VITE_`-prefixed variable into the browser bundle, where
anyone can read it. A secret must never carry that prefix. `SUPABASE_SERVICE_ROLE_KEY`
in particular is RLS-bypassing and is Node-only.

## Documentation

Every project here carries a `THEORY.md` explaining the concepts it implements,
cross-referenced with its siblings. When behaviour changes, update `THEORY.md`
and the README in the same commit as the code. Both are written to be read --
prose and tables, not bullet dumps.
