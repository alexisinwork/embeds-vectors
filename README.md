# embeds-vectors

Embeddings and vector database practice.

Part of [ai_engineering](https://github.com/alexisinwork/ai_engineering).

Text is embedded with OpenAI `text-embedding-3-small` (1536 dims) and stored in
Supabase Postgres via `pgvector`. Retrieval embeds the query and hands the
nearest-neighbour work to Postgres through a per-corpus `match_*` function.

There are two corpora — `podcasts.txt` and `movies.txt` — in two tables, with
their own indexes, their own match functions, and their own thresholds.

The browser app is a chat. Each turn is routed to one library, condensed to a
standalone search query, retrieved, and answered by `gpt-4o-mini` from those
rows only — never from the model's own knowledge. When a question fits either
library the router says so and the app asks which one, rather than guessing:

```
route → unclear ────────────────────────────────────────► "movies or podcasts?"
      → podcasts | movies → condense → retrieve → gate → answer
                                   │                │
                     nothing above threshold   nothing relevant
                                   └────────────────┴───────────► "not in this library"
```

Three of the four exits never reach the answerer. A model asked to respond with
no grounding writes something fluent and invented, and that output is
indistinguishable from a real answer.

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
| `ingest.js` + `chunk.js` | Node | `service_role` | yes — bypasses RLS |
| `eval.js` | Node | publishable | no — read-only |
| `rag.js` + `index.js` + `config.js` + `supabaseClient.js` | Browser | publishable | no — read-only |
| `corpora.js`, `embeddingModel.js`, `chatModel.js`, `router.js`, `condense.js`, `relevance.js` | both | — | — |

`rag.js` is the pipeline (route → condense → retrieve → gate → answer) and holds
no DOM; `index.js` owns the transcript and rendering and makes no API calls. The
chat added generation on top of retrieval without changing the read-only story:
the conversation lives in browser memory and nothing is written back.

Every stage — `router.js`, `condense.js`, `relevance.js` — is a separate file so
`eval.js` can call the real thing; `rag.js` is only the order they happen in.

That split is not tidiness. `rag.js` imports `config.js` and
`supabaseClient.js`, which read `import.meta.env` and load only under Vite, so a
stage living there is unreachable from Node and the only way to test it is a
second copy — one that passes its own tests while the real one drifts away from
it. Each stage takes its OpenAI client as an argument instead, so the browser
and the eval exercise the same function. The cost of not doing this is on
record: the condenser spent most of this project inside the retrieval path with
nothing measuring it, and produced three user-visible bugs in a row, every one
found by hand in the running app.

`eval.js` deliberately uses the publishable key rather than `service_role`, so
it goes through the same RLS policies and grants the browser does. An eval
running as `service_role` could pass while the app returned nothing.

Both tables have RLS enabled with a SELECT policy for `anon` and no write
policy, so the browser can search but cannot insert. That is why seeding is a
separate Node script rather than something the page does on load.

## Database

Two tables, one per corpus, created by `create_documents_embeddings_store` and
reshaped by `split_corpus_into_podcasts_and_movies`:

- `public.podcasts`, `public.movies` — `content`, `metadata`,
  `embedding vector(1536)`
- HNSW index on each `embedding` using `vector_cosine_ops`
- `match_podcasts(...)`, `match_movies(...)` — take
  `(query_embedding, match_threshold, match_count)` and return
  `(id, content, similarity)`, not whole rows, so the 1536-float embedding never
  travels to the browser. `SECURITY INVOKER`, so they respect RLS. `EXECUTE`
  granted to `anon`/`authenticated`/`service_role` only, with `PUBLIC` revoked.

Both functions `order by embedding <=> query asc` rather than by
`1 - distance desc`. Only the first form is one pgvector's HNSW index can serve;
the second is not recognised as the indexable operator and falls back to a
sequential scan and sort. `limit least(match_count, 200)` caps what an anonymous
caller can pull in a single request.

**Separate tables rather than one table with a `source` filter.** The corpora
are shaped differently enough to need separate thresholds anyway (see
Calibration), and filtering a vector index means the HNSW scan returns its top-k
by distance and *then* discards the rows from the wrong corpus — so a filtered
query can quietly return fewer results than asked for. Two tables sidestep that
entirely.

Table-level grants for `anon`/`authenticated` are `SELECT` only. Supabase's
default grants include `INSERT`/`UPDATE`/`DELETE`, which RLS was blocking on its
own; narrowing them means a future missing policy is not the only thing standing
between the browser and a write.

## Changing the embedding model

`MODEL` lives in `embeddingModel.js` and is imported by both the ingest script
and the browser app, so the corpus and the queries cannot drift onto different
models — a failure that produces no error, just meaningless results.

After changing it, run `npm run ingest`. Rows are stamped with the model that
embedded them, so the script finds anything from an older model and re-embeds
every corpus. Thresholds live per-corpus in `corpora.js` and are invalidated by
a model change — similarity scores are not comparable across models, and
carrying `ada-002`'s `0.78` over to `text-embedding-3-small` would have returned
zero results for every query. See `THEORY.md` §9.9.

## Adding a corpus

`corpora.js` is the one place a corpus is described: source file, table, match
function, chunk size, threshold, and the nouns its prompts use. Everything
downstream — chunking, ingest, eval, retrieval, all three prompts — is generic
over that entry.

1. Add the source file and an entry in `corpora.js` with `threshold: null`.
2. Create the table, HNSW index, RLS policy, and `match_*` function to match the
   existing pair.
3. Add positive and negative queries for it to `eval.js`, and routing cases.
4. `npm run ingest`. The eval fails with the measured threshold to paste back.

Step 4 failing is the design. A corpus with a guessed threshold looks like it
works.

## Chunking

Both corpora are blank-line-separated records — ten podcast episodes with title,
date, duration, host, guests, rating, description, highlight quote and review;
twelve films with a `title: year | rating | runtime | score` header and a prose
synopsis. `chunk.js` splits both with LangChain's `CharacterTextSplitter` on
`\n\n`.

**One record, one chunk.** Splitting finer would strand the content: a chunk
holding only the Highlights line is a quotation with no title attached, so
retrieving it tells you a memorable sentence exists but not which episode to
listen to. `chunkSize` is sized from the data rather than picked by feel — the
splitter *merges* adjacent splits while they fit, so it has to clear two bars at
once, and the windows do not overlap between corpora:

| | records | window | picked |
|---|---|---|---|
| podcasts | 734–883 | `[883, 1488)` | 1000 |
| movies | 324–678 | `[678, 753)` | 700 |

Reusing the podcast 1000 on movies merges the two shortest films (324 + 427 + 2
= 753) into a single chunk that retrieves as neither. No error, no warning. That
is why `chunkSize` is per-corpus in `corpora.js` rather than a shared constant.

Both picks sit low in their window on purpose. The two failures are not
symmetric: overshooting leaves a record whole and *warns*, while undershooting
the merge bar glues two records together silently.

`chunkOverlap` is 0, and on these files every other value gives identical output.
The ~10% rule of thumb earns its keep on continuous prose, where a boundary is
an arbitrary cut through a straddling idea and overlap heals the seam. Here the
boundaries are semantic, so nothing is severed — and mechanically the parameter
cannot bite anyway: overlap is carried forward one whole *split* at a time, and
every split here is a record that already fits `chunkSize`. Measured,
`chunkOverlap: 100` returns byte-identical chunks.

`CharacterTextSplitter` rather than `RecursiveCharacterTextSplitter`, which on
this file also produces identical output — recursion never fires because `\n\n`
already leaves every piece under `chunkSize`. The two diverge on one input: a
record longer than `chunkSize`. Recursive falls back to `\n` and emits a chunk
beginning `Highlights: ...`, a quotation with no title. `CharacterTextSplitter`
keeps the record whole and warns. Whole-and-oversized is the better failure,
because oversized costs nothing — 1291 chars is ~320 tokens against an 8191
limit. In this configuration `chunkSize` is a merge threshold, not a size cap.
Recursive remains the right default for prose, or any source whose structure
you do not already know.

> Note: the splitter lives in `@langchain/textsplitters`, not
> `langchain/text_splitter`. That path no longer resolves in langchain v1.

`npm run ingest` prints the resulting chunk count and size range, so adding a
much longer episode shows up rather than silently splitting.

## The chat layer

`chatModel.js` is the one place `CHAT_MODEL` and every system message lives —
the same discipline `embeddingModel.js` applies to the embedding model, and
deliberately a separate file, because `MODEL` decides what gets *found* and
`CHAT_MODEL` decides what gets *said*. Swapping one has no bearing on the other.

Three of the four prompts take a corpus and are built from its `corpora.js`
entry. The rules are identical across corpora and only the nouns change, so the
difference is data — two copies of a ten-rule prompt with "episode" swapped for
"film" is two things to keep in step, and the one that gets edited is never the
one you are reading.

**Routing.** A cheap classification decides which library a turn belongs to
before anything is embedded. It reads the last ten turns rather than storing a
mode, so answering "movies" once keeps holding on later turns while `"any
podcasts about that?"` still switches cleanly — and there is no state to get
stuck in and no way for the transcript to disagree with it.

Anything that is not a known corpus key becomes `unclear`. Every way the call
can misbehave — a refusal, an answer instead of a label, a truncated word, an
invented third library — therefore lands on the branch that asks the user rather
than the branch that silently searches the wrong corpus.

**Condensation.** A bare follow-up (`"which of those is shorter?"`) carries
almost no topical signal, so embedding it directly returns nothing above the
threshold and the conversation dies. Each turn after the first is first rewritten
into a standalone query, and that is what gets embedded. Turn one skips the call
— it is already standalone.

This also protects the calibration below. `eval.js` measures the floor and
ceiling with short standalone queries, and condensation keeps what actually
reaches the embedding model in that same shape. Concatenating raw turns instead
would embed a blend of topics and shift the score distribution out from under
the threshold, silently.

**A person can be a subject or a taste.** "An episode about Jeff Bezos" asks for
a record containing that name; "something Jeff Bezos would love" asks for space
and technology and mentions him only to describe a preference. Treating the
second like the first is a trap with a nasty shape — the condenser welds the
name into every later query, and the relevance gate then correctly refuses
everything, so once a person is named the conversation cannot get away from
them:

```
"podcasts"                              -> "Jeff Bezos interests"   0 kept
"AI?"                                   -> "Jeff Bezos AI"          0 kept
"No, it would like spaces-relate stuff" -> "Elon Musk space-related topics"  0 kept
```

Every one of those is a topic the collection actually covers. The condenser now
drops a name used as a taste proxy and searches the subjects instead, and
carries that framing forward so a later "what about Elon Musk?" also asks what
he would enjoy.

**Stop words are stripped in code, not just asked for.** Each corpus lists the
words that describe every one of its documents equally — `film`, `cinema` for
movies; `podcast`, `episode`, `host` for podcasts. Such a word cannot tell two
documents apart, so it lifts every score together and drags unrelated rows over
the threshold:

```
"competitive cheese rolling"              top score 0.1597  -> correctly refused
"a film about competitive cheese rolling"  top score 0.3745  -> four false hits
```

Three words of format vocabulary move scores by more than the entire measured
gap between floor and ceiling. The condenser prompt asks for their removal and
two separate wordings failed to get it, because the model reads such a message
as already standalone and returns it untouched. `stripStopWords` in
`chatModel.js` now does it deterministically — the same reasoning as
`MAX_QUERY_CHARS`: a prompt rule is a tendency, a transformation in code is a
guarantee. The prompt rule stays anyway, because it also stops the model
*adding* these words, which a regex cannot do.

**The relevance gate.** Clearing the threshold is not the same as being
relevant, and the difference is not something a threshold can be tuned to fix:

```
"what people buried 100 years ago"   0.2133   <- a real match, the podcast floor
"elon musk"                          0.2642
"SpaceX rocket launches"             0.3028
```

Nothing in the corpus concerns either of the last two, and both outscore the
worst true match — the gap is *inverted*, so no cutoff admits the first and
rejects the others. Embeddings encode aboutness, and "Elon Musk" really is about
space and technology; retrieval is not wrong about topic, it is blind to the
entity being absent.

So a cheap call filters the retrieved rows before the answerer sees them, and an
empty result short-circuits to `noMatchReply`. This is reranking (`THEORY.md`
§6) in its smallest useful form. It also sharpens ordinary answers — "whale
communication" retrieves five episodes and keeps one.

Doing this in the answerer's prompt instead was tried three times and failed
three times: it would refuse and then recommend anyway ("the collection has
nothing on Elon Musk. However, you might enjoy..."), because that prompt's whole
framing is to recommend from what it is handed, and a clause asking it not to
fights the frame and loses. Filtering first removes the choice rather than
arguing with it. The named-entity rule survives in `ANSWERER_SYSTEM` as a
backstop, because the gate fails open on an unparseable reply.

**Grounding.** The answerer may use only the retrieved rows. When nothing
clears the threshold the model is never called at all — a fixed reply goes back
instead, because asking a model to ground an answer in an empty context is
exactly the prompt that invents a plausible podcast. The same is true of the
clarifying question: it is a constant, not a generated sentence. The effect is
that a retrieval failure reads as a retrieval failure rather than as fluent
prose.

## Calibration

`eval.js` measures the two numbers a threshold is a claim about: the **floor**
(lowest score a query gets on the document it should find) and the **ceiling**
(highest score anything gets on a query that should match nothing). The
threshold has to sit between them.

Both corpora are measured separately, because a threshold is a property of the
documents as much as of the model. Podcast records run 734–883 characters and
movie records 324–678, and longer text scores lower against a short query, so
one number cannot describe both distributions:

| | floor | ceiling | gap | threshold | rank@1 |
|---|---|---|---|---|---|
| podcasts | 0.2133 | 0.1308 | 0.0825 | 0.17 | 22/23 |
| movies | 0.2448 | 0.1567 | 0.0881 | 0.20 | 24/24 |

It fails when a threshold sits closer than a quarter of the gap to either end,
when the gap itself falls under 0.05, when a corpus has no threshold set at all,
and when any stored document has no eval query aimed at it — so adding documents
without adding queries is a build failure rather than a green result that
measured nothing.

That last check is not bookkeeping. Dropping the two Asteroid City queries moves
the measured movies floor 0.2448 → 0.3022 and the recommended threshold 0.20 →
0.23, because the hardest document simply stops being measured. An uncovered
document does not just go untested; it biases the threshold upward and starts
dropping real matches.

**The negatives above are all far-field** — taxes, sourdough, javascript — and a
threshold measured against those does not bound near-field noise. A separate
**grounding** section covers that: queries naming things absent from the corpus
which nonetheless clear the threshold, asserting the relevance gate clears them
out, plus real matches asserting it does not. Both directions are needed, since
a gate that returned nothing for everything would pass a refusal-only check
while making the app useless.

Those near-miss queries are deliberately *not* threshold negatives. Adding them
would report an unfixable failure and recommend a threshold that cannot exist.

**The condenser is measured too**, now. Six conversations paired with what the
condensed query must and must not contain — a taste proxy must not survive into
the query, a subject name must, a new topic must replace the old rather than
join it, the corpus blurb must never become the query. Assertions are on
substrings, because the exact phrasing is the model's business and will drift;
what must hold is that the user's subject survives and that things with no
business in a search query stay out of it.

**The router is measured too**, against fourteen labelled conversations —
format-word cases, multi-turn stickiness, a switch that must actually switch,
and ambiguous questions that must come back `unclear`. A router that never says
`unclear` passes a naive accuracy check while quietly guessing on every question
that spans both libraries, which is the behaviour the feature exists to prevent.
`eval.js` calls the real `route()` rather than a copy.

The margin is a **fraction of the measured gap** rather than a constant, and
chunking is why. Moving from one-line summaries to full records pushed both
ends down — floor 0.3543 → 0.2133, ceiling 0.1687 → 0.1308 — because longer,
more discursive text scores lower against short queries. The old absolute 0.05
then rejected 0.17, a threshold that separates the two ends perfectly well, and
reported it as "the corpus has outgrown a single cutoff". The corpus had not
grown at all; the documents had changed shape. An absolute margin transfers
across corpora no better than a threshold transfers across models.

This runs on `postingest` rather than on demand because corpus growth is what
erodes the number. The ceiling is a maximum over the corpus, so every document
added can only push it up. Nothing errors when the gap closes; results just
quietly get worse. `THEORY.md` §9.10 has the full argument, including what the
measurement still does not prove. §9.13 covers the router and the two-table
argument, §9.14 the threshold that cannot exist, and §9.15 why a named person
is sometimes a subject and sometimes a taste.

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
