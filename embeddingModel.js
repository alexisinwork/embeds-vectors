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
 * DIMENSIONS must match `vector(N)` on public.documents. Changing MODEL means
 * re-embedding the whole corpus; ingest.js detects that and does it for you.
 */
export const MODEL = 'text-embedding-3-small';
export const DIMENSIONS = 1536;
