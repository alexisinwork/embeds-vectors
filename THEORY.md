# Theory — Embeddings, Vector Databases, and Retrieval

> **Note on scope:** sections 1–8 are general theory and run somewhat *ahead* of
> the code — they cover where the first `embeddings.create()` call eventually
> leads. **Section 9 is the opposite:** a line-by-line explanation of what this
> particular app does and why every decision in it was made, written for someone
> who has never seen the codebase. If you want the concepts, read from the top.
> If you want to understand *this app*, start at section 9.

---

## 1. What an embedding is

An embedding is a list of numbers that represents meaning.

An embedding model takes text — a word, a sentence, a paragraph — and returns a
fixed-length vector, typically a few hundred to a few thousand floats. The
useful property is that **the geometry encodes semantics**: texts that mean
similar things land near each other, regardless of whether they share any
words.

```
"How do I reset my password?"     → [0.021, -0.113, 0.402, ...]
"I forgot my login credentials"   → [0.019, -0.108, 0.398, ...]   ← very close
"What is the capital of France?"  → [-0.312, 0.551, -0.089, ...]  ← far away
```

The first two share almost no vocabulary. Keyword search scores them as
unrelated; embeddings score them as near-identical. That gap is the entire
reason this technology exists.

The "space" is high-dimensional — commonly 384, 768, or 1536 dimensions.
Individual dimensions are not interpretable; no single number means "formality"
or "topic." Meaning is distributed across all of them, which is why the only
sensible operation is comparing whole vectors.

### Which model produces them

Embedding models are **encoder-only** transformers — the BERT family described
in `../HuggingFaceDemo/THEORY.md`, not the decoder-only architecture behind
chat models. They read text bidirectionally and emit a representation rather
than generating tokens. Common choices:

| Model | Dims | Where it runs |
| --- | --- | --- |
| `all-MiniLM-L6-v2` (sentence-transformers) | 384 | Locally — fast, tiny, browser-viable |
| `bge-*`, `gte-*`, `e5-*` families | 384–1024 | Local or hosted, strong open-weight options |
| OpenAI `text-embedding-3-small` / `-large` | 1536 / 3072 | Hosted API |
| Cohere `embed-*` | 1024 | Hosted API |

Embeddings are cheap compared to generation — small models, one forward pass,
no autoregressive loop — which is why embedding an entire corpus is routine
where generating over it would not be.

**The rule that catches everyone once:** vectors from different models are not
comparable. Different models produce different spaces, and even the same model
at a different version may shift. Query and index must use the **same model**.
Changing embedding models means re-embedding the whole corpus — treat that as a
migration, and store the model name and version alongside the vectors.

---

## 2. Measuring similarity

With text as vectors, "related to" becomes arithmetic.

**Cosine similarity** is the standard: the cosine of the angle between two
vectors, ranging from -1 (opposite) through 0 (unrelated) to 1 (identical). It
measures *direction*, ignoring magnitude — which is what you want, since a long
document should not out-score a short one merely for being long.

**Dot product** is equivalent to cosine when vectors are normalized to unit
length, and cheaper to compute. Most modern embedding models return normalized
vectors, so most systems use dot product internally. **Euclidean distance**
also appears; on normalized vectors it ranks identically to cosine.

Two cautions that matter in practice:

- **Similarity is not relevance.** "The deployment succeeded" and "The
  deployment failed" are extremely close in embedding space — same topic, same
  vocabulary, opposite meaning. Embeddings capture aboutness far better than
  they capture negation, numbers, or precise conditions.
- **Scores are not calibrated.** A cosine of 0.82 does not mean "82% relevant,"
  and thresholds do not transfer between models or corpora. Tune per system.

---

## 3. Vector databases and approximate search

Comparing a query against every stored vector — **exact / brute-force k-NN** —
is fine for thousands of items and hopeless for millions. That is what a vector
database solves: an index structure that finds near neighbours without
examining everything.

The core trade is **ANN — approximate nearest neighbour**. You accept a small
chance of missing a true nearest neighbour in exchange for orders-of-magnitude
speedup. For retrieval, that trade is almost always right: the difference
between the 5th and 7th best match rarely changes the final answer.

Index types worth recognizing:

| Index | Idea | Trade-off |
| --- | --- | --- |
| **Flat** | Compare against everything | Exact, slow, fine to ~100k |
| **HNSW** | Navigable small-world graph; greedily walk toward the query | Excellent recall and speed; high memory; the common default |
| **IVF** | Cluster vectors, search only the nearest clusters | Lower memory; needs training; recall depends on how many clusters you probe |
| **PQ** | Compress vectors into quantized codes | Big memory savings, some accuracy loss; often combined with IVF |

Most systems expose knobs — HNSW's `ef_search`, IVF's `nprobe` — that trade
recall against latency at query time. That is the dial to reach for when
results are good but slow, or fast but missing things.

### Where to put them

- **pgvector** — a Postgres extension. Vectors live beside your relational data,
  in a database you already run and back up. Usually the right first choice.
  (`../DreamCatcher` already runs Postgres.)
- **Purpose-built services** — Pinecone, Qdrant, Weaviate, Milvus. Managed
  scaling, richer filtering, more index tuning.
- **Embedded / in-process** — Chroma, LanceDB, FAISS. No server; good for
  prototypes and local tools.
- **Search engines with vector support** — Elasticsearch, OpenSearch. Sensible
  if you already run one and want hybrid search.

The honest advice: start with pgvector or an embedded library. "Vector
database" sounds like a new category of infrastructure, and for corpora under
a million chunks it is usually a table with an index on it.

---

## 4. Chunking — the decision that quietly determines quality

You rarely embed whole documents. A single vector cannot faithfully represent
fifty pages; averaging that much meaning produces a vector near the centre of
everything and close to nothing. So documents are split into **chunks**, each
embedded and indexed separately.

Chunking is where most retrieval quality is won or lost, and it gets far less
attention than model choice.

- **Too large** — the chunk contains the answer plus a lot of unrelated text.
  Its embedding is diluted and it ranks poorly against a specific question.
- **Too small** — the chunk loses the context that makes it interpretable. "It
  must be set before startup" is useless without knowing what *it* is.
- **Split blindly** — a fixed character count cuts mid-sentence and mid-table,
  producing chunks that are individually incoherent.

Practical approaches:

- **Respect structure.** Split on headings, paragraphs, function definitions,
  list items. Structural boundaries are semantic boundaries.
- **Overlap.** Sharing a sentence or two between adjacent chunks stops an
  answer that straddles a boundary from being lost by both.
- **Keep parent context.** Prefix each chunk with its document title and
  section heading so it stands alone.
- **Store metadata.** Source, URL, section, timestamp, permissions. Needed for
  citation, for filtering, and for deletion.

Start around a few hundred tokens with modest overlap, then tune against real
queries. There is no universal answer — it depends on the documents.

---

## 5. RAG — what this is all for

**Retrieval-Augmented Generation** is the dominant application of embeddings.
It solves the problem that a language model knows only what was in its training
data: it cannot answer questions about your documents, your codebase, or
anything from last week.

Two phases.

**Indexing (offline, once per document):**
1. Load documents
2. Chunk them
3. Embed each chunk
4. Store vectors + text + metadata in the vector store

**Retrieval and generation (per query):**
1. Embed the user's question with the **same model**
2. Search for the top-k nearest chunks
3. Paste those chunks into the prompt as context
4. Ask the model to answer *using that context*
5. Cite sources from the chunk metadata

Step 4 is the part people underestimate. A retrieval system that finds the
right passage still needs a prompt that says: answer from the provided context,
say so if the answer is not there, and cite which chunk you used. Without that,
the model happily blends retrieved facts with its own recollection, and you
lose the grounding you just paid for.

RAG is the same *idea* as the web search in `../AskGenie` — give the model
something to read before it answers — with a different retrieval source. Web
search retrieves from the open internet via a provider-run tool; RAG retrieves
from a corpus you control via an index you built. Same grounding principle,
completely different operational surface.

---

## 6. Beyond naive similarity search

Top-k cosine similarity is the starting point, not the finish line. What
production systems add:

**Hybrid search.** Dense vectors miss exact matches — product SKUs, error
codes, rare proper nouns, function names. Keyword search (BM25) nails those and
misses paraphrases. Running both and fusing the rankings — commonly with
Reciprocal Rank Fusion — reliably beats either alone. This is usually the
single biggest improvement over a naive implementation.

**Reranking.** Embedding search is fast because query and document are encoded
*independently* — that is what allows precomputing the index. A **cross-encoder**
reads the query and a candidate together and scores their actual relationship,
which is far more accurate and far too slow to run over a whole corpus. The
standard pattern: retrieve 50 candidates with vectors, rerank them with a
cross-encoder, keep the top 5.

**Metadata filtering.** Restrict by date, source, language, or — critically —
permissions, before or during the vector search. A retrieval system that
returns documents the user is not allowed to see is a data breach with extra
steps. Enforce access control at retrieval, not in the prompt.

**Query transformation.** User questions are often poor search queries. Have a
model rewrite the question, expand it into several sub-queries, or generate a
hypothetical answer and embed *that* instead (HyDE) — hypothetical answers sit
closer in embedding space to real answers than questions do.

---

## 7. Embeddings beyond RAG

Retrieval gets the attention, but the same vectors support:

- **Semantic search** without any generation — better site or docs search.
- **Deduplication** — near-identical items are near-identical vectors.
- **Clustering and topic discovery** — group unlabelled documents.
- **Classification** — embed, then train a cheap classifier on the vectors, or
  just compare against labelled examples. Often beats prompting a large model,
  at a tiny fraction of the cost.
- **Recommendation** — "more like this," where "like" means semantically
  similar.
- **Anomaly detection** — flag items far from every cluster.

The common thread: **turn meaning into geometry, then use ordinary maths.** Not
every problem needs a generative model.

---

## 8. Evaluating retrieval

The failure that wastes the most time is debugging a RAG system end-to-end
when the retrieval step is the problem. Evaluate the stages separately.

**For retrieval,** build a small set of real questions with known-correct
chunks and measure:

- **Recall@k** — is the right chunk in the top k? If it is not, no amount of
  prompt engineering downstream will save the answer.
- **MRR / nDCG** — how highly is it ranked?

**For generation,** given correct context, check whether the answer is
faithful — grounded in the retrieved text rather than invented — and whether it
correctly declines when the context does not contain the answer.

Twenty hand-labelled questions are enough to catch most regressions, and are
worth more than any amount of intuition about whether the results "look good."

This repo does exactly that in `eval.js`, wired to run after every ingest —
§9.10 works through what it measures and why the number it guards decays on its
own.

---

## 9. How this app is actually built — every decision explained

Everything above is general. This section is specific: what the five files in
this folder do, and *why* each choice was made. It assumes no prior knowledge of
the codebase.

### 9.1 What the app does

Type a phrase into a web page; get back the stored sentences that *mean*
something similar, even when they share no words. Searching "music and records"
returns a sentence about vinyl culture — the word "vinyl" never appears in the
query, and the word "records" never appears in the answer. That is section 1's
idea, running.

There are two corpora — ten podcast episodes and twelve films, twenty-two
documents in total. It is deliberately tiny: the point is the machinery, not the
scale. Since a question can belong to either library, the app first decides
which one, and asks when it cannot tell (§9.13).

### 9.2 The central decision: two programs, not one

This is the thing to understand first, because everything else follows from it.

| | `ingest.js` | `index.js` (+ `config.js`, `supabaseClient.js`) |
| --- | --- | --- |
| Runs in | Node, on your machine | The browser |
| When | Once, manually (`npm run ingest`) | Every time someone searches |
| Key it uses | `service_role` — full admin | publishable — public, limited |
| Writes to the database? | Yes | No — physically cannot |

Why split them? Because **writing and reading need different levels of trust.**
Seeding the database means inserting rows, which requires a powerful key. If
that key lived in the browser, it would be handed to every visitor. So the write
path is a script you run yourself, and the browser only ever reads.

This is the standard shape for this kind of app, and it is worth internalising
early: *the trusted work happens where you control the environment.*

### 9.3 The three keys, and why they are not interchangeable

`.env` holds three secrets-shaped things. Only two are actually secret.

**`VITE_SUPABASE_URL` and `VITE_SUPABASE_PUBLISHABLE_KEY` — public by design.**
The `VITE_` prefix is a Vite convention meaning "copy this into the JavaScript
bundle the browser downloads." Anyone can read them in devtools. That is fine
and intended: the publishable key does not grant permission by itself. It only
identifies the project. What you are *allowed* to do is decided by the database
(see 9.4).

**`SUPABASE_SERVICE_ROLE_KEY` — genuinely secret.** No `VITE_` prefix, on
purpose. This key bypasses every security rule in the database. Adding `VITE_`
to its name would inline it into a public web page and hand full control of the
database to anyone who opened the page. The missing prefix is not a style
choice; it is the security boundary. `ingest.js` reads it through
`node --env-file=.env`, which never touches the browser.

**`VITE_OPENAI_API_KEY` — secret, but exposed anyway.** This is the honest wart
in the app. The browser calls OpenAI directly to embed the search query, so the
key ships to the browser and anyone can extract it and spend your money. The
`dangerouslyAllowBrowser: true` flag in `config.js` is the OpenAI SDK refusing
to let this happen quietly. It is acceptable for local practice and *not*
acceptable deployed. The fix is to move the embedding call server-side (a
Supabase Edge Function), so the browser sends text and gets back matches,
never touching an OpenAI key.

### 9.4 Row Level Security — why the browser can read but not write

`.env` being public would be alarming if the publishable key were the only thing
standing between visitors and the data. It isn't. **Row Level Security (RLS)** is
a Postgres feature that attaches rules to a table describing who may see or
change which rows. With RLS on, the default is *deny everything*; you then grant
back specific permissions.

Each corpus table has exactly one policy:

```sql
-- "Public read access to podcasts", for roles anon + authenticated
using (true)   -- applies to SELECT only
```

Read: *anyone may select any row.* There is no INSERT, UPDATE, or DELETE policy,
so those operations are refused. Verified — an insert attempted with the
publishable key returns:

```
42501: new row violates row-level security policy for table "podcasts"
```

So the publishable key really is safe to publish. It can read a couple of dozen
public records, which is all it was ever meant to do.

RLS is not the only layer. Supabase grants `anon` and `authenticated` full
table privileges by default — `INSERT`, `UPDATE`, `DELETE` included — and leaves
RLS to do the actual refusing. Both tables here have those grants revoked down
to `SELECT`, so a future forgotten policy is not the only thing between the
browser and a write. Two independent layers have to fail, not one.

`service_role` sidesteps this entirely: it is flagged `BYPASSRLS` in Postgres,
meaning policies do not apply to it at all. That is precisely why it must never
reach the browser, and precisely why `ingest.js` can write.

### 9.5 The tables

There are two, `podcasts` and `movies`, identical in shape. They started as one
table called `documents`; §9.13 covers why a second corpus got its own table
rather than a `source` column in the first.

```sql
create table podcasts (   -- and movies, identically
  id         bigint generated always as identity primary key,
  content    text not null,
  metadata   jsonb not null default '{}',
  embedding  vector(1536),
  created_at timestamptz not null default now()
);
```

Decision by decision:

- **`vector(1536)`** — the `vector` type comes from **pgvector**, the Postgres
  extension from section 3. 1536 is not arbitrary: it is exactly how many
  numbers `text-embedding-3-small` returns. Declaring the size lets Postgres
  reject a wrong-sized vector instead of storing corrupt data. Swapping to a
  model with different output size — `text-embedding-3-large` returns 3072 —
  means changing this number *and* re-embedding everything. (3072 would also
  need thought: pgvector's HNSW index tops out at 2000 dimensions, so a
  3072-wide column cannot be indexed without asking the API for fewer
  dimensions.)
- **`id ... generated always as identity`** — an auto-incrementing number. The
  older way to write this is `bigserial`; `identity` is the modern SQL-standard
  replacement and is stricter, because it stops code from accidentally supplying
  its own `id` and colliding with the counter.
- **`content`** — the text chunk itself. Stored next to its vector so a search
  can return readable text, not just numbers. This is section 4's chunk.
- **`metadata jsonb`** — unused today, present deliberately. Section 4 explains
  why: source, URL, permissions, and timestamps are what you eventually filter
  and cite on, and retrofitting them later is painful.
- **`embedding` is nullable** — a row can exist before it has been embedded,
  which is useful if ingestion is ever split into stages.

### 9.6 The index, and the operator that must match it

```sql
create index podcasts_embedding_hnsw_idx
  on podcasts using hnsw (embedding vector_cosine_ops);
```

**HNSW** is the graph-based approximate index from section 3. With ten rows it
is pure ceremony — Postgres will scan the table faster than it can consult an
index. It exists so the app is shaped correctly at a million rows.

The subtle part is **`vector_cosine_ops`**. An index only helps if the query
uses the *same distance measure* the index was built for. The query uses `<=>`,
pgvector's cosine-distance operator, which pairs with `vector_cosine_ops`. Had
the query used `<->` (Euclidean) against a cosine index, Postgres would silently
ignore the index and scan everything — no error, just mysterious slowness at
scale. Operator and opclass must agree.

### 9.7 `match_podcasts` / `match_movies` — the search itself

The search does **not** happen in JavaScript. The browser sends the query vector
to Postgres, and Postgres does the comparison. One function per corpus, the same
in every respect but the table it reads:

```sql
create function match_podcasts(
  query_embedding vector,
  match_threshold double precision,
  match_count integer
)
returns table (id bigint, content text, similarity double precision)
language sql
stable
security invoker
set search_path to 'extensions'
as $$
  select
    p.id,
    p.content,
    1 - (p.embedding <=> query_embedding) as similarity
  from podcasts p
  where p.embedding <=> query_embedding < 1 - match_threshold
  order by p.embedding <=> query_embedding asc
  limit least(match_count, 200);
$$;
```

**Why a database function at all?** Because the alternative is downloading all
five thousand — or five million — vectors into the browser and comparing them in
JavaScript. Sending the query to the data instead of the data to the query is
the whole reason vector databases exist.

**Distance versus similarity.** `<=>` returns cosine *distance*, where `0` means
identical. Humans want cosine *similarity*, where `1` means identical. They are
related by `similarity = 1 - distance`, which is the arithmetic in the `select`.

The `where` clause looks backwards until you do the algebra:

```
        distance  <  1 - threshold
1 - similarity    <  1 - threshold
     similarity   >  threshold        ✓
```

So it does mean "more similar than the threshold."

**Why `order by` and `limit` matter.** The HNSW index is only consulted for
`order by <distance> limit n` queries. A bare `where` filter would not use it.
The ordering is load-bearing, not cosmetic.

**`limit least(match_count, 200)`** caps the result at 200 no matter what the
caller asks for, so a hostile or buggy client cannot request a million rows.

**`security invoker`** means the function runs with the *caller's* permissions,
so the RLS policy from 9.4 still applies. The alternative, `security definer`,
would run with the function author's permissions and quietly bypass RLS — a
common way to leak data by accident.

**`returns table (id, content, similarity)`** is a deliberate change from an
earlier version that returned whole rows. Whole rows meant every match shipped
its full 1536-number embedding back to the browser, which never uses it —
**58,827 bytes of response for three results, versus 303 bytes now.** Return the
columns the client renders, not the columns the table happens to have.

Finally, `execute` on this function is granted to `anon`, `authenticated`, and
`service_role` specifically, rather than left granted to `public` as Postgres
does by default. Same access in practice; no implicit blanket grant.

### 9.8 `ingest.js` — two small decisions worth copying

**One batched API call, not one per document.** All pending texts go to OpenAI
in a single request. Five requests for five documents would be five round trips
and five times the overhead; batching is the difference between minutes and
seconds on a real corpus.

**Pair each embedding with its input by index, never by position.** The API
returns an array where each item carries an `index` field saying which input it
answers:

```js
const rows = response.data.map((item) => ({
  content: pending[item.index],   // not pending[i]
  embedding: item.embedding,
}));
```

If the response ever arrives out of order and you pair by array position, every
document is stored with someone else's vector. Nothing crashes. No error is
raised. Search just returns quiet nonsense forever. Using `item.index` makes the
bug impossible rather than unlikely.

The script is also **idempotent** — it reads what is already stored and embeds
only what is missing, so running it twice does not duplicate rows or pay OpenAI
twice. "Already stored" is model-aware; 9.9 explains why it has to be.

### 9.9 Changing the embedding model — a worked example

This app originally ran on `text-embedding-ada-002` and now runs on
`text-embedding-3-small`. That swap is worth walking through, because it looks
like a one-word edit and is not. Section 1 says vectors from different models
are not comparable; here is what that actually costs.

**The trap.** Both models output 1536 numbers. So the column type still fits,
every insert still succeeds, every query still runs, and nothing anywhere raises
an error. If you change only the model string, you get a database of ada vectors
being searched with `-3-small` vectors — two different spaces compared as though
they were one. The results are meaningless, and nothing tells you.

**So the corpus must be re-embedded.** `ingest.js` stamps each row with the
model that produced it:

```js
metadata: { model: MODEL }
```

and on every run treats rows carrying a different model as stale — deletes them
and embeds them again. That is why the idempotency check reads `metadata`
rather than just `content`. Running `npm run ingest` after a model change
migrates the corpus by itself:

```
Re-embedding 5 row(s) from unknown → text-embedding-3-small.
Inserted 5 document(s) embedded by text-embedding-3-small; 0 already current.
```

**One model name, imported twice.** `MODEL` lives in `embeddingModel.js` and is
imported by both `ingest.js` and `index.js`. Writing the name in two places
invites exactly the failure above — corpus on one model, queries on another, no
error. A shared constant makes the two physically unable to disagree.

**The threshold does not survive the move.** This is the part that surprises
people. Similarity scores are not calibrated (section 2), and the two models
score on completely different scales. Both models, same five documents, same
five queries — four real ones and one deliberate nonsense query ("how to bake
sourdough bread") as a negative control:

| | ada-002 | `-3-small` |
| --- | --- | --- |
| Worst correct match | 0.8422 | 0.4039 |
| Best nonsense match | 0.7017 | 0.1765 |
| **Usable gap** | **0.1406** | **0.2273** |

Ada compresses everything into a narrow band near the top: a query with no
relationship whatsoever to the corpus still scores 0.70. `-3-small` spreads the
range out, and its gap is over 50% wider — real matches stand clear of noise
instead of barely clearing it. That is the quality improvement, visible as
numbers.

But the scales do not overlap at all. **The old `0.78` threshold carried over
unchanged would have returned nothing, for every query** — the single strongest
match in the corpus scores 0.7419 under `-3-small`, below the old cutoff. Every
individual piece would keep working, and the app would appear completely broken.

So the threshold was re-measured: find the gap between the worst true match
(0.4039) and the best false one (0.1765), and put the threshold inside it.
Hence `MATCH_THRESHOLD = 0.3` — at the time. Those figures are from the
five-document corpus and five hand-picked queries; §9.10 redoes the measurement
properly and lands somewhere else.

In fairness to the original, `0.78` was a reasonable number *for ada* — it sits
inside ada's 0.7017–0.8422 gap. It was inherited from a tutorial rather than
measured, but it was not wrong. It just stopped being right the moment the model
changed, which is the whole point.

That negative control is the cheap trick worth keeping. A threshold tuned only
on queries you expect to succeed will happily let everything through.

**The checklist, then, for changing embedding models:**

1. Change `MODEL` in one place.
2. Check the output dimensions still match `vector(N)` — and that N ≤ 2000 if
   you want an HNSW index.
3. Re-embed the entire corpus. Not the changed documents. All of them.
4. Re-measure the threshold, negative control included — `npm run ingest` now
   does both, because `postingest` chains straight into `npm run eval` (§9.10).
5. Expect no errors at any point if you skip 3 or 4. That is the danger.

### 9.10 Calibrating the threshold, and why it has to be a command

The match threshold is the app's main tunable number — one per corpus, in
`corpora.js` — and the previous section treats setting it as a thing you do once
after changing models. That is not enough. A threshold is a claim about two
distributions:

- **floor** — over queries that *should* find something, the score of the
  document they should find, minimised.
- **ceiling** — over queries that should find *nothing*, the best score anything
  in the corpus reaches, maximised.

The threshold has to sit between them. If there is no gap, no threshold works,
and that is a finding rather than a tuning problem.

**The measurement.** `eval.js` holds twenty positive queries — two phrasings per
document, because the floor is set by the clumsiest way someone might ask, not
the neatest — and six deliberately unrelated negatives. It asks for the full
ranking (`match_threshold: -1`) so the raw distribution is visible rather than
whatever the current cutoff already admits:

| | score | query |
| --- | --- | --- |
| floor | 0.3543 | "what people buried 100 years ago" |
| ceiling | 0.1687 | "best recipe for sourdough bread" |
| **gap** | **0.1856** | |

All twenty positives rank first, and nothing unrelated clears 0.17 — the
best-scoring piece of noise in the whole set is a *bread recipe* pulling
"Rediscovering lost melodies" at 0.1687.

**Why 0.26 and not 0.3.** The old 0.3 still sits inside that gap, so it works.
But it leaves 0.054 of headroom below the floor against 0.131 above the ceiling,
and those two errors are not equally visible. A threshold set too low returns an
obviously irrelevant result, which you notice immediately. A threshold set too
high returns *"No matches above the similarity threshold"* for a document that
is sitting in the table, ranked first — indistinguishable from an empty corpus.
The asymmetry in consequences argues for the asymmetry in margin, and there is
nothing to buy on the precision side anyway when the nearest noise is 0.09 away.
0.26 is close to the midpoint of the measured gap.

**Why growth erodes it, silently.** The ceiling is a maximum over the corpus.
Every document added is one more chance that some unrelated query lands near
something, so inserting rows can only push the ceiling up — never down. The
floor drifts the other way as later documents cover vaguer or more overlapping
topics. The gap therefore closes from both ends, monotonically, as a *side
effect of the app working as intended*. Nothing errors. Search simply starts
returning confident nonsense, or silently returning nothing.

That is the argument for `npm run eval` being wired to `postingest` in
`package.json`: the thing that invalidates the number is the thing that runs
right before it. Ingest the corpus, and the calibration is rechecked whether you
remember to or not. It fails the build if either end comes within 0.05 of the
threshold, and prints the midpoint that would fit instead.

**The check that keeps the labelled set honest.** `eval.js` also fails when any
stored document has no query aimed at it. Without that, the natural failure mode
is adding five documents to `ingest.js`, leaving `eval.js` untouched, and
getting a green result that measured nothing about the new material. Coverage is
what makes the corpus and the labelled set impossible to drift apart — the same
argument as the shared `MODEL` constant, applied to test data.

**What this measurement is still not.** Worth stating plainly:

- A floor is a **minimum**, the least stable statistic available. Twenty queries
  establish "nothing fell below 0.3543", not a bound. The twenty-first might.
- The queries were written by someone who had already read the corpus, which
  biases them easy. Real users phrase things worse than anyone who knows what is
  in the database.
- Six negatives barely sample the space of things a person can type.

Treat 0.3543 as an optimistic estimate of the true floor. The five-document
version of this corpus measured a floor of 0.4039 (§9.9); ten documents put it
at 0.3543. Different query sets, so not a clean comparison — but the direction
is the one the argument above predicts, and it will keep going that way.

**The alternative, for when it stops working.** An absolute cutoff is not the
only option. You can take top-k and cut *relatively* — keep whatever scores
within some fraction of the best result. That is scale-free: it survives a model
swap and corpus growth with no re-measurement, because it never asserts what a
good absolute score is. The cost is that it can no longer answer "nothing here
is relevant", since something is always within a fraction of the top. That suits
a pipeline where an LLM reads the results and can say so itself (§5) better than
it suits a page that renders them raw. This app keeps the absolute threshold
because the number *is* the thing being learned about, and watching it erode is
the lesson.

### 9.11 Adding generation — the step from search to chat

Sections 9.1–9.10 build a search box: query in, rows out. Turning that into a
chat is step 4 of the build order in §10, and it adds exactly two things — a
step before retrieval and a step after it. Retrieval itself does not change.

**Before: condensing the conversation.**

Naive multi-turn RAG embeds whatever the user just typed. That works until the
second turn, because conversational messages are mostly *reference*, not
*content*:

```
"something about the ocean"     -> rich topical vector, retrieves fine
"which of those is shorter?"    -> almost no topical signal
```

The second string is about the *conversation*, not about oceans. Embedded on
its own it lands nowhere near the ocean documents, `match_podcasts` returns
nothing above the corpus threshold, and the chat dies on the turn where the user
was most engaged. The failure is invisible in the vector: nothing errors, the
score is simply low.

The fix is a cheap LLM call that rewrites the conversation into one
self-contained query, and *that* is what gets embedded. The alternative —
concatenating the last N turns — needs no extra call, and is worse for a
reason specific to this repo. §9.10 spent real effort measuring the floor and
ceiling of the score distribution using short standalone queries, and set
`MATCH_THRESHOLD` in the gap. A concatenated blob is a different kind of text:
several topics averaged into one vector, systematically lower and noisier
similarity to any single document. The threshold would still be 0.26, `eval.js`
would still pass, and both would now be describing a distribution the app no
longer produces. Condensation keeps the embedded text shaped like the thing
that was measured.

That is a real argument, not a measurement — see 9.12.

**After: grounding the answer.**

The generation step's only job is to say, in prose, what the retrieved rows
already contain. Everything in the answerer's system message exists to stop it
doing more than that, because a language model asked about podcasts will
happily supply podcasts from its weights, and the output is indistinguishable
from a real hit — same confident tone, same plausible durations, same
nonexistent show.

The strongest version of that guard is not a prompt at all. When retrieval
returns zero rows the model is never called; a fixed string goes back instead.
Prompt rules are probabilistic and an empty context block is the single
strongest invitation to improvise. Short-circuiting makes the case impossible
rather than unlikely, and it costs one `if`.

One subtler rule earns its place: *earlier turns tell you what the user means,
never what is true*. Retrieved rows stay visible in the transcript long after
the topic moves on, and without that instruction the model treats a document
retrieved on turn two as still-valid grounding on turn six — citing something
that is no longer being retrieved at all. Conversation history and retrieved
context look the same to the model. They have to be told apart explicitly.

---

### 9.12 Chunking `podcasts.txt`, and what it did to the threshold

§4 calls chunking the decision that quietly determines quality. Replacing the
ten one-line summaries with the full `podcasts.txt` records is where that stops
being abstract.

**The split itself is the easy part.** The file is already structured: one
episode per blank-line-separated record, each with title, date, duration, host,
guests, rating, description, highlight quote, and review. A record is exactly
one retrievable thing, so a record is one chunk — `CharacterTextSplitter` on
`\n\n`, `chunkSize` 1000, `chunkOverlap` 0.

The size is derived, not chosen. Records run 734–883 characters and the
splitter *merges* adjacent splits while they fit, so the number is pinned from
both sides: at least 883 or the longest record splits mid-episode, under 1488
or the two shortest merge.

Splitting finer is tempting and wrong here. A chunk holding only the Highlights
line is a floating quotation with no title attached: retrieving it proves a
memorable sentence exists without saying which episode to go and listen to. The
title has to travel with the text that gets embedded.

**Two defaults that do not apply, and why the distinction is worth drawing.**

The common rule of thumb is an overlap of about 10% of the chunk size. It is
good advice for continuous prose, where a boundary is an arbitrary cut: an idea
begins in one chunk and completes in the next, and neither retrieves well for a
query about the part that straddles them. Overlap duplicates a little text
across the seam so one of them does.

Both halves of that reasoning fail here, and it is worth separating them because
only one is about this data. The *semantic* half: these boundaries are not
arbitrary, so nothing is severed and there is no seam to heal. The *mechanical*
half is stronger and more surprising — the parameter cannot do anything at all.
Overlap is carried forward one whole split at a time; the splitter never
subdivides a split to create it. Every split here is a record that already fits
`chunkSize`, so each is emitted alone and the carry-forward pops it entirely.
`chunkOverlap: 100` returns byte-identical chunks. A knob that looks tuned and
is inert is worse than one left at zero, because the next reader assumes the
value was measured.

`RecursiveCharacterTextSplitter` is the other standard default, and on this file
it too produces identical output: its first separator is `\n\n`, and every piece
that yields is already under `chunkSize`, so the recursion never runs. The two
differ on exactly one input — a record longer than `chunkSize`:

```
CharacterTextSplitter  -> 1 chunk   1291 chars, whole record, warns
Recursive              -> 2 chunks   917 + 373, the second starting
                                     "Highlights: When Dr. Sharma said, ..."
```

That 373-character chunk is precisely the headless fragment this section argued
against. So the choice is not "recursive is more robust" versus "character is
simpler" — it is a choice about which failure you prefer when a record
overflows, and here whole-and-oversized wins outright, because oversized costs
nothing: 1291 characters is about 320 tokens against this model's 8191-token
limit. `chunkSize` is not standing between the data and a model constraint. In
this configuration it is a merge threshold, and exceeding it is survivable in a
way that decapitating a record is not.

Recursive remains the better default for prose, or for any source whose
structure is unknown. The point is that this source's structure is known, and a
splitter's job here is to honour it rather than to guess at it.

**Then the threshold broke.** `npm run ingest` chains into `npm run eval`, and
the eval failed immediately:

```
floor    0.3543 -> 0.2133
ceiling  0.1687 -> 0.1308
gap      0.1856 -> 0.0825
```

`MATCH_THRESHOLD` was 0.26 — now *above* the floor, silently dropping real
matches. The obvious reading is that the chunks are too coarse and the fix is to
split finer. Measuring says otherwise. Embedding the worst-scoring query against
the same episode at four granularities:

| representation | score |
|---|---|
| description only | 0.2094 |
| full record (current) | 0.2132 |
| title + description | 0.2128 |
| title + description + highlights | 0.2241 |

Flat. Granularity is not what moved the floor — the *source text* did. The old
document was `"Time capsules (50 min): Revel in the bizarre, endearing, and
profound discoveries that unveil the quirks of a century past."`, a single dense
sentence. The new one is elaborate prose across seven fields. Longer, more
discursive text spreads a document's meaning over more of the vector and scores
lower against a short query, wherever you cut it.

So document *length and style* recalibrate the threshold as surely as swapping
`MODEL` does (§9.9). Same embedding model, same corpus size, same queries —
different numbers.

**And the eval's own constant had the same bug.** `MARGIN` was an absolute
0.05, requiring a gap of at least 0.10 for any threshold to fit. With the gap at
0.0825 it rejected 0.17 — which separates 0.1308 from 0.2133 cleanly — and
printed *"the corpus has outgrown a single global cutoff"*. That diagnosis was
false: the corpus had not grown by a single document. A constant calibrated
against terse text was being compared to scores from discursive text, which is
precisely the error §9.9 documents for thresholds across models, committed one
level up in the test that exists to catch it. The margin is now a fraction of
the measured gap, with an absolute `MIN_GAP` underneath for the case where the
two distributions really have collapsed together.

---

### 9.13 A second corpus — routing, and why it is two tables

Adding `movies.txt` alongside `podcasts.txt` raises two questions that look
like configuration and are not.

**Why two tables rather than a `source` column.** One table with a filter is the
usual advice at this scale, and the metadata already carried a `source` field,
so it was nearly free. Two things argued the other way.

The first is calibration. Podcast records run 734–883 characters and movie
records 324–678, and §9.12 established that document *shape* moves the score
distribution as surely as a model change does. Measured separately, the two
corpora do land in different places:

| | floor | ceiling | gap | threshold |
| --- | --- | --- | --- | --- |
| podcasts | 0.2133 | 0.1308 | 0.0825 | 0.17 |
| movies | 0.2448 | 0.1567 | 0.0881 | 0.20 |

Not dramatically different, but different enough that one cutoff would sit
badly for one of them — and a single table invites exactly that, because there
is one obvious place to put one number.

The second is a property of vector indexes worth knowing generally: **a filter
does not compose cleanly with an ANN search.** An HNSW scan walks the graph to
find the nearest `k` vectors and only then applies `where source = 'movies'`, so
the rows discarded were part of the budget. Ask for five films and you can get
three, not because only three matched but because the other two slots went to
podcasts. pgvector has iterative scans to mitigate this; two tables avoid the
question entirely. The general lesson is that filtering and approximate search
interact, and the interaction is a silent under-return rather than an error.

Chunking made the same point a third time. `chunkSize` is sized to the data
(§9.12), and the two corpora's valid windows do not overlap — `[883, 1488)` for
podcasts, `[678, 753)` for movies. Reusing 1000 on movies merges the two
shortest films into one chunk that retrieves as neither. Nothing warns. Almost
every parameter in this app turns out to belong to a corpus rather than to the
app, which is why `corpora.js` exists.

**Routing.** With two libraries, a question has to reach the right one, and
"space" is a legitimate question for both. The app runs a cheap classification
before anything is embedded: `podcasts`, `movies`, or `unclear`. On `unclear` it
returns a fixed question and stops — nothing embedded, nothing searched, no
answerer call.

Three properties are worth copying:

- **Anything unrecognised becomes `unclear`.** A refusal, an answer instead of a
  label, a truncated word, an invented third library — all land on the branch
  that asks the user rather than the branch that silently searches the wrong
  corpus. Wrong-corpus answers are the dangerous failure here, because they come
  back fluent, grounded, and completely confident.
- **No stored mode.** The router reads the last ten turns, so answering "movies"
  once keeps holding, and "any podcasts about that?" switches cleanly, with no
  state that can get stuck and no way for the transcript to disagree with it.
- **It is measured.** Fourteen labelled conversations, including ambiguous ones
  that must come back `unclear`. A router that never says `unclear` scores well
  on a naive accuracy check while quietly guessing on every question that spans
  both libraries — the exact behaviour the feature exists to prevent. The eval
  calls the real `route()`, not a copy, which is why it lives in its own file
  rather than inside browser-only `rag.js`.

**The bug the router eval caught on its first run**, and the reason to write the
ambiguous cases at all: `"who hosts the one about glaciers"` routed to *movies*.
Both signals point at podcasts — "host" is an explicit format word, and
"glaciers" is in the podcast blurb the router is given. Asked to explain itself,
the model said:

> the user's question about a host indicates they are referring to podcasts, but
> since the previous turn was about movies, I will stay with that library

There was no previous turn. It was a one-message conversation. The prompt told
the model to stay with the library recent turns were about, and the user message
was framed as `Conversation:` — so on turn one the model **invented the history
the framing implied, then deferred to it over the evidence in front of it.**

The fix is structural rather than a firmer instruction: turn one is framed as
`Message:` instead of `Conversation:`, so there is no history to defer to. Same
shape as the condenser's turn-one special case, which skips its call because
there is nothing to resolve against. Here there is nothing to continue from.

The general lesson is that **prompt framing is not cosmetic.** A heading that
implies context the model does not have will be filled in, confidently, and the
invention will look like reasoning. It is worth asking a misbehaving classifier
to explain itself; this took one call to diagnose and would have been very hard
to guess.

---

### 9.14 The threshold that cannot exist, and what to do instead

Asked about Jeff Bezos, then Elon Musk, the app recommended episodes. Neither
name appears anywhere in either corpus. It had said *"Beyond Mars aligns with the
innovative spirit often associated with figures like Jeff Bezos"* — a sentence
with no support in the retrieved row at all.

The first instinct is to raise the threshold. Measure first:

| query | podcast corpus | in the corpus? |
| --- | --- | --- |
| "what people buried 100 years ago" | 0.2133 | **yes** — this is the floor |
| "jeff bezos" | 0.1766 | no |
| "elon musk" | 0.2642 | no |
| "SpaceX rocket launches" | 0.3028 | no |

**The gap is inverted.** Two queries with no counterpart in the corpus outscore
the worst true match, so every threshold either admits them or rejects a real
answer. There is no number. §9.10 said an empty gap is a finding rather than a
tuning problem; this is what that looks like when it actually happens.

**Why the eval said the ceiling was 0.1308.** Every negative in it was
*far-field* — taxes, sourdough, javascript. Those measure how a corpus scores
against text from another world, which is not the question anyone's users ask. A
threshold validated on far-field noise tells you nothing about near-field noise,
and near-field is where real queries live. **If your negatives are all obviously
absurd, your ceiling is an underestimate and you will not know it.**

**Why no threshold can work here.** Section 2 says embeddings capture aboutness
better than negation or precise conditions. Entity presence belongs on that list.
"Elon Musk" genuinely *is* about space and technology, so it lands in the space
and technology neighbourhood — where this corpus lives. The retrieval is not
wrong about topic. It is blind to the entity being absent, and cosine distance
has no way to express "about the right subject, but does not contain the thing
you named."

**The fix is a stage, not a number.** A cheap call filters the retrieved rows
before the answerer sees them; nothing survives, and the fixed `noMatchReply`
goes back. This is reranking (§6) in its smallest useful form, and it pays for
itself on ordinary queries too — "whale communication" retrieves five episodes
and the gate keeps the one that is actually about whale song.

**Three failed prompt fixes, and what they teach.** The obvious cheaper route was
a rule in the answerer telling it to refuse. Three wordings, three failures — it
would refuse and then recommend anyway:

> The collection has nothing on Elon Musk. However, you might enjoy "Tales from
> the Tech Frontier"...

The rule was not weak; it was outranked. That prompt's entire framing is *here
are five documents, recommend two*, and a clause asking it to sometimes not
recommend contradicts the frame it is embedded in. **When a rule fights its
prompt's central instruction, the prompt wins.** Filtering upstream removes the
choice rather than arguing with it — the same move as `stripStopWords` in §9.16
below, and the same one as short-circuiting to a fixed string when nothing
clears the threshold. Three failures in a row is the signal to stop rewording
and change the shape.

The rule stays in the answerer anyway, because the gate fails open on an
unparseable reply and on that path it is the only defence left. Layers, not
replacements.

---

### 9.15 A person is sometimes a subject and sometimes a taste

The relevance gate in §9.14 fixed one problem and created a worse one. Real
transcript, one turn per line:

```
"Recommend me something Jeff Bezos would love"  -> which library?
"podcasts"          -> "Jeff Bezos interests"            0 kept, refused
"AI?"               -> "Jeff Bezos AI"                   0 kept, refused
"Ai ethics"         -> "AI ethics"                       1 kept, answered
"what about Elon Musk?"          -> "Elon Musk AI ethics"      0 kept, refused
"No, it would like space stuff"  -> "Elon Musk space-related"  0 kept, refused
```

The middle column is the condensed query. Every refusal is for a subject the
collection genuinely covers — AI ethics and space are two of the eight things it
is *about* — and the app refused them while printing a list that included them.
Worse than the original bug, and squarely caused by fixing the original bug.

**Two roles for a proper noun.** "An episode about Jeff Bezos" names him as the
*subject*: the record must contain him, and refusing is right. "Something Jeff
Bezos would love" names him as a *taste*: the subject is space and technology,
and he should not appear in the query at all. Nothing in the surface form
distinguishes these — both are a name in a sentence — and §9.14's gate rule
("the name must appear in the record") assumed the first reading always.

The interaction is what makes it severe. The condenser resolves references
against history, so once a name enters it propagates into every later query.
The gate then refuses each one, correctly by its own rule. **Two components each
behaving sensibly composed into a conversation with no exit.** Neither
component's tests would have caught it, because the bug lives in the handoff.

The fix belongs in the condenser, which is the only stage that can see the
difference: a name used as a taste is dropped and replaced by the subjects that
person is associated with, and the framing carries forward so a later "what
about Elon Musk?" also asks what he would enjoy. The gate's rule is narrowed to
match — it now asks whether the query is *about* the named thing, and is told to
judge the query it is given rather than reconstruct the conversation behind it.

**This is query expansion, and it is allowed.** Replacing "Jeff Bezos" with
"space exploration and technology" uses the model's world knowledge, which every
other prompt in this app forbids. The distinction is that grounding constrains
the *answer*, not the *query*. A query is a probe; being wrong about it costs
recall, and the retrieved rows still have to support whatever gets said. Letting
world knowledge shape the search while keeping it out of the answer is the
standard division, and worth stating because the rules look contradictory until
you notice they apply to different halves of the pipeline.

**The real lesson is about test boundaries.** The condenser caused three
user-visible bugs across this project — answering instead of rewriting, keeping
the user's stop words, and welding a name into every query — and every one was
found by a person using the app, because it was the one stage with nothing
measuring it. It now has its own file and its own eval section, for the same
reason the router does. **A stage you cannot call from a test is a stage you are
not testing**, however carefully you wrote it.

---

### 9.16 Two honest caveats that remain

The OpenAI key still ships to the browser (9.3). Fine for local practice, not
for anything deployed — move the embedding call into a Supabase Edge Function
before this goes anywhere public.

**The condenser is inside the retrieval path and outside the eval.** `eval.js`
embeds hand-written standalone queries; the running app embeds *condensed*
ones. That gap was written here as a theoretical caveat and then turned out to
be real, twice, within an hour of the chat being wired up:

- Asked a follow-up whose answer was already in the transcript, the condenser
  *answered* it — emitting 240 characters of prose as the "search query". It
  retrieved well, which is what made it dangerous: the query was now built from
  the assistant's own prior output, so an earlier mistake would become the
  search that confirms it. Fixed by flattening history into one user message
  (role-tagged turns invite the model to take a turn) plus a hard length cap in
  code, because a prompt rule is a tendency and a length check is a guarantee.
- The condenser appended the word *podcast*. `"competitive cheese rolling"`
  scores 0.13 and is correctly refused; `"competitive cheese rolling podcast"`
  scores 0.27 and sails past the threshold. A word describing every document
  equally adds nothing to tell them apart and lifts every score together — it
  moves the ceiling, and the ceiling is half of what the threshold was measured
  against. A vocabulary line in a prompt is now load-bearing for calibration,
  and nothing in the eval would have caught it.
- Then the same failure arrived from the *other* direction, and the fix had to
  change shape. Adding the second corpus, `"a film about competitive cheese
  rolling"` returned four films. The condenser had added nothing — the user
  typed "film", and the prompt only forbade *adding* it. Measured against the
  film corpus:

  ```
  "competitive cheese rolling"               0.1597  -> refused
  "a film about competitive cheese rolling"  0.3745  -> four hits
  ```

  Three words of format vocabulary moved the top score by more than the whole
  measured gap between floor and ceiling. Two rewordings of the prompt both
  failed to remove them, for a reason worth knowing: the model reads such a
  message as *already standalone* and returns it unchanged, so the instruction
  never engages. The fix is `stripStopWords`, a regex applied to whatever the
  condenser returns — the same move as `MAX_QUERY_CHARS`, and the same lesson.
  **When a prompt rule is load-bearing, enforce it in code and keep the prompt
  rule for what code cannot do** — here, stopping the model adding the word in
  the first place.

Both are fixed. Neither was found by the eval; both were found by running the
thing and reading the intermediate values, which is why `ask()` returns the
condensed query and the matches alongside the reply. The real fix is an eval
whose positive queries arrive as second turns of a conversation, and whose
negatives are condensed before being embedded, so the numbers describe the
pipeline that actually runs. Until that exists, the honest statement is that
the calibration covers the retrieval step, and the condenser is now
better-tested than it was but still not measured.

**Top-k retrieval cannot answer a superlative**, and that is structural rather
than a bug to fix. "Which episode is rated highest?" retrieves the five chunks
most similar to that sentence — a question no episode's text is about — and both
5.0-rated episodes can sit outside the five. The answerer is instructed to scope
every comparison to what it was given and never to make a claim about the
library as a whole. That yields an honest answer, not a complete one. Aggregate
questions want a `SELECT ... ORDER BY rating`, which is a different tool
entirely; §6 is where that thread continues.

---

### 9.17 `RAG_Repeat/` — the floor collapsing from the other side

`RAG_Repeat/` is a second, from-scratch pipeline living in this project: its own
`docs/`, its own `support_documents` table, its own `match_documents` function.
It was built against a course's defaults rather than this project's reasoning,
which makes it a useful control — it shows what the numbers look like when
nobody calibrates anything.

**The setup.** One 6,375-character file holding seven unrelated sections —
Apollo 11, Magna Carta, the Black Death, the Seven Wonders, photosynthesis,
*Ozymandias*, computing milestones — embedded whole, as a single row. Threshold
left at the supplied default of `0.3`.

**Every query returned nothing.** Measured with the threshold disabled:

| query | similarity | in the document? |
| --- | --- | --- |
| "Apollo 11 lunar landing 1969 Armstrong" | 0.2267 | **yes — near-verbatim from its own heading** |
| "Who was the first person to walk on the Moon?" | 0.2096 | **yes** |
| "photosynthesis chlorophyll" | 0.1276 | **yes** |
| "how do I return a broken toaster and get a refund?" | 0.0603 | no |

§9.14 showed a gap inverted by *near-field negatives* — unrelated queries
climbing above the floor. This is the same collapse driven from the opposite
end: **the positives fell.** A document answering a question perfectly scores
0.23 against a query lifted from its own first line.

The cause is §4's dilution argument, made concrete. One vector averaging seven
unrelated topics lands near the centroid of the space — close to everything,
specific to nothing. No query matches it well, including queries it answers.

**What survives, and what doesn't.** The ordering is still right: moon queries
score ~3.7× the toaster query. Ranking works. What is destroyed is
*calibration* — a perfect match and a miss are 0.16 apart and both sit low, so
no threshold separates them. Ranking and calibration fail independently, and a
system that only ever ranks (see `../PopChoice/THEORY.md` §1) would not have
noticed anything wrong here.

**The trap.** The obvious fix is to lower the threshold to 0.05. Then the
toaster query retrieves the moon-landing document, and the answerer explains
refund policy from it, fluently. That converts a silent-empty failure into a
confident-wrong one, which is worse: empty results get investigated, and
plausible paragraphs do not.

**The lesson generalises past this corpus.** When the floor is impossibly low,
the threshold is not the broken part. Ask what the vector is *of* before asking
what number to compare it against. A query quoting your source text verbatim
and still scoring 0.23 is a chunking diagnosis, not a tuning one.

**An honest caveat about the follow-up.** After chunking (4 chunks, ~2000
characters each), the best match reached 0.68 and a threshold of 0.5 cleanly
separated three relevant chunks from the fourth. That is a 3× improvement — but
the corpus had *also* been swapped for a single-topic document by then, so
chunking and topical coherence changed together. **It is suggestive, not
controlled.** The clean experiment is to chunk the original seven-topic file and
re-measure the same four queries; the argument in §4 predicts most of the gain
survives, and that prediction is untested here. Recording the confound matters
more than the number: the failure mode this whole document warns about is
believing a measurement that flattered you.

---

## 10. Suggested build order for this repo

1. Embed a handful of strings; print the vectors; compute cosine similarity by
   hand between related and unrelated pairs. Build the intuition first.
2. Load a real document, chunk it, embed the chunks, and search in memory with
   a brute-force scan. No database yet — the concepts are clearer without one.
3. Move the vectors into pgvector (or Chroma) and compare results and latency.
4. Add generation: retrieve top-k, build a grounded prompt, cite sources.
5. Measure recall@k on a small labelled set.
6. Add hybrid search and reranking; re-measure. This is where the real gains
   show up.

---

## 11. Related reading in this repo

- `../PopChoice/THEORY.md` — the companion to this document. Same vector store,
  the opposite problem: a recommender always returns something, so it has no
  threshold to calibrate and lives or dies on ranking instead. Covers rank
  fusion, group choice as a voting problem, and why averaging several people's
  embeddings lands nowhere.
- `../HuggingFaceDemo/THEORY.md` — encoder-only models (the architecture behind
  embeddings) versus the decoder and diffusion families.
- `../AskGenie/THEORY.md` — grounding via web search, the other route to giving
  a model information it was not trained on.
- `../TransformersJs/THEORY.md` — embedding models are small enough to run in a
  browser, which makes fully client-side semantic search possible.
- `../OllamaPracticeMistral/THEORY.md` — Ollama serves embedding models too;
  a fully local RAG stack is a realistic target.
