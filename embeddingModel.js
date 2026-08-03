/**
 * The one place the embedding model is named.
 *
 * Vectors from different models are not comparable — they describe different
 * spaces. If ingest.js and index.js ever disagreed about the model, search
 * would not error, it would just quietly return nonsense. Importing the name
 * from here instead of writing it twice makes that drift impossible.
 *
 * Plain ESM with no dependencies, so it loads unchanged in Node (ingest) and
 * in the browser under Vite (search).
 *
 * DIMENSIONS must match `vector(N)` on both corpus tables. Changing MODEL means
 * re-embedding every corpus; ingest.js detects that and does it for you.
 */
export const MODEL = 'text-embedding-3-small';
export const DIMENSIONS = 1536;

/**
 * MATCH_THRESHOLD used to live here, on the argument that it is a property *of*
 * MODEL: scores are not comparable across models, so the number is meaningless
 * without the line above it.
 *
 * That argument was right and incomplete. The threshold moved 0.26 → 0.17 when
 * podcasts.txt replaced ten one-line summaries — floor 0.3543 → 0.2133, ceiling
 * 0.1687 → 0.1308 — with no model change at all. Longer, more discursive text
 * spreads a document's meaning across more of the vector and scores lower
 * against a short query. So the threshold is a property of the model *and* of
 * the shape of the documents, which means it belongs to a corpus rather than to
 * either one alone.
 *
 * With two corpora that is no longer a naming preference. Podcast records run
 * 734–883 characters and movie records 324–678, so one number cannot describe
 * both. Per-corpus thresholds live in corpora.js, measured by `npm run eval`.
 */
