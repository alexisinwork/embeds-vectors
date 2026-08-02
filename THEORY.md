# Theory — Embeddings, Vector Databases, and Retrieval

> **Note on scope:** the code here is an in-progress exercise — embedding a
> handful of strings and pairing each with its vector. So unlike the other
> THEORY files in
> [ai_engineering](https://github.com/alexisinwork/ai_engineering), this one
> runs *ahead* of the code rather than annotating it: it covers where that
> first `embeddings.create()` call leads. Treat it as the design brief.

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

## 9. Suggested build order for this repo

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

## 10. Related reading in this repo

- `../HuggingFaceDemo/THEORY.md` — encoder-only models (the architecture behind
  embeddings) versus the decoder and diffusion families.
- `../AskGenie/THEORY.md` — grounding via web search, the other route to giving
  a model information it was not trained on.
- `../TransformersJs/THEORY.md` — embedding models are small enough to run in a
  browser, which makes fully client-side semantic search possible.
- `../OllamaPracticeMistral/THEORY.md` — Ollama serves embedding models too;
  a fully local RAG stack is a realistic target.
