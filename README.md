# embeds-vectors

Embeddings and vector database practice.

Part of [ai_engineering](https://github.com/alexisinwork/ai_engineering).

Text is embedded with OpenAI `text-embedding-3-small` (1536 dims) and stored in
Supabase Postgres via `pgvector`. Search embeds the query and hands the
nearest-neighbour work to Postgres through the `match_documents` function.

## Setup

```bash
npm install
cp .env.example .env   # then fill in the two keys
npm run ingest         # embed + store the seed documents (Node, one time)
npm start              # browser app at localhost:5173
```

`npm run ingest` chains into `npm run eval` automatically. Run it on its own
with `npm run eval`.

## How it splits

| | Runs in | Key used | Can write? |
|---|---|---|---|
| `ingest.js` | Node | `service_role` | yes — bypasses RLS |
| `eval.js` | Node | publishable | no — read-only |
| `index.js` + `config.js` + `supabaseClient.js` | Browser | publishable | no — read-only |
| `embeddingModel.js` | both | — | — |

`eval.js` deliberately uses the publishable key rather than `service_role`, so
it goes through the same RLS policies and grants the browser does. An eval
running as `service_role` could pass while the app returned nothing.

`documents` has RLS enabled with a SELECT policy for `anon` and no write
policy, so the browser can search but cannot insert. That is why seeding is a
separate Node script rather than something the page does on load.

## Database

Created by the `create_documents_embeddings_store` migration:

- `public.documents` — `content`, `metadata`, `embedding vector(1536)`
- HNSW index on `embedding` using `vector_cosine_ops`
- `match_documents(query_embedding, match_threshold, match_count)` —
  returns `(id, content, similarity)`, not whole rows, so the 1536-float
  embedding never travels to the browser. `SECURITY INVOKER`, so it respects
  RLS. `EXECUTE` granted to `anon`/`authenticated`/`service_role` only.

## Changing the embedding model

`MODEL` lives in `embeddingModel.js` and is imported by both the ingest script
and the browser app, so the corpus and the queries cannot drift onto different
models — a failure that produces no error, just meaningless results.

After changing it, run `npm run ingest`. Rows are stamped with the model that
embedded them, so the script finds anything from an older model and re-embeds
it. `MATCH_THRESHOLD` lives beside `MODEL` in the same file, because it is a
property of the model — similarity scores are not comparable across models, and
carrying `ada-002`'s `0.78` over to `text-embedding-3-small` would have returned
zero results for every query. See `THEORY.md` §9.9.

## Calibration

`eval.js` measures the two numbers a threshold is a claim about: the **floor**
(lowest score a query gets on the document it should find) and the **ceiling**
(highest score anything gets on a query that should match nothing). The
threshold has to sit between them.

It fails when either end comes within 0.05 of `MATCH_THRESHOLD`, and when any
stored document has no eval query aimed at it — so adding documents to
`ingest.js` without adding queries to `eval.js` is a build failure rather than a
green result that measured nothing.

This runs on `postingest` rather than on demand because corpus growth is what
erodes the number. The ceiling is a maximum over the corpus, so every document
added can only push it up. Nothing errors when the gap closes; results just
quietly get worse. Current state: floor 0.3543, ceiling 0.1687, threshold 0.26.
`THEORY.md` §9.10 has the full argument, including what the measurement still
does not prove.

## Keys

`.env` is gitignored — do not commit it.

- `VITE_SUPABASE_URL`, `VITE_SUPABASE_PUBLISHABLE_KEY` — public by design,
  meant to ship in the browser bundle.
- `SUPABASE_SERVICE_ROLE_KEY` — secret. Node only. Never give it a `VITE_`
  prefix, or Vite will inline it into the bundle and hand anyone full
  RLS-bypassing access to the database.
- `VITE_OPENAI_API_KEY` — **exposed to the browser.** Vite inlines it, so
  anyone loading the page can read it from devtools and spend against your
  OpenAI account. Acceptable for local practice; if this ever gets deployed,
  move the query-embedding call into a Supabase Edge Function and drop the key
  from the client.
