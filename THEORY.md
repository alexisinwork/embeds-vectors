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

There are five documents in the corpus. It is deliberately tiny: the point is
the machinery, not the scale.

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

This table has exactly one policy:

```sql
-- "Public read access to documents", for roles anon + authenticated
using (true)   -- applies to SELECT only
```

Read: *anyone may select any row.* There is no INSERT, UPDATE, or DELETE policy,
so those operations are refused. Verified — an insert attempted with the
publishable key returns:

```
42501: new row violates row-level security policy for table "documents"
```

So the publishable key really is safe to publish. It can read five public
sentences, which is all it was ever meant to do.

`service_role` sidesteps this entirely: it is flagged `BYPASSRLS` in Postgres,
meaning policies do not apply to it at all. That is precisely why it must never
reach the browser, and precisely why `ingest.js` can write.

### 9.5 The table

```sql
create table documents (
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
  numbers `text-embedding-ada-002` returns. Declaring the size lets Postgres
  reject a wrong-sized vector instead of storing corrupt data. If you ever swap
  embedding models, this number changes and the whole corpus must be
  re-embedded — the migration warned about in section 1.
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
create index documents_embedding_hnsw_idx
  on documents using hnsw (embedding vector_cosine_ops);
```

**HNSW** is the graph-based approximate index from section 3. With five rows it
is pure ceremony — Postgres will scan the table faster than it can consult an
index. It exists so the app is shaped correctly at a million rows.

The subtle part is **`vector_cosine_ops`**. An index only helps if the query
uses the *same distance measure* the index was built for. The query uses `<=>`,
pgvector's cosine-distance operator, which pairs with `vector_cosine_ops`. Had
the query used `<->` (Euclidean) against a cosine index, Postgres would silently
ignore the index and scan everything — no error, just mysterious slowness at
scale. Operator and opclass must agree.

### 9.7 `match_documents` — the search itself

The search does **not** happen in JavaScript. The browser sends the query vector
to Postgres, and Postgres does the comparison:

```sql
create function match_documents(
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
    d.id,
    d.content,
    1 - (d.embedding <=> query_embedding) as similarity
  from documents d
  where d.embedding <=> query_embedding < 1 - match_threshold
  order by d.embedding <=> query_embedding asc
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
twice.

### 9.9 Two honest caveats

**The model is out of date.** `text-embedding-ada-002` is OpenAI's previous
generation. `text-embedding-3-small` is better and cheaper. Ada is kept here
only because it is what the course exercise uses; a real project should start on
`-3-small`. Changing it means re-embedding everything (section 1).

**The `0.78` threshold is a guess.** Section 2 says similarity scores are not
calibrated, and this is that warning in the wild: `0.78` was picked because it is
the number in the tutorial, not because it was measured. On a real corpus it
must be tuned against actual queries — section 8 explains how.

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

- `../HuggingFaceDemo/THEORY.md` — encoder-only models (the architecture behind
  embeddings) versus the decoder and diffusion families.
- `../AskGenie/THEORY.md` — grounding via web search, the other route to giving
  a model information it was not trained on.
- `../TransformersJs/THEORY.md` — embedding models are small enough to run in a
  browser, which makes fully client-side semantic search possible.
- `../OllamaPracticeMistral/THEORY.md` — Ollama serves embedding models too;
  a fully local RAG stack is a realistic target.
