/**
 * The one place the embedding model is named, and the threshold that goes with it.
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

/**
 * Minimum similarity for a result to be shown. Lives here, next to MODEL,
 * because it is a property *of* MODEL — scores are not comparable across
 * models, so this number is meaningless without the line above it. Anyone
 * editing MODEL has to look straight at the value they are invalidating.
 *
 * Measured, not guessed. Against the current corpus the worst true match
 * scores 0.3543 and the best unrelated query reaches 0.1687; 0.26 sits near
 * the middle of that gap. `npm run eval` recomputes both ends and fails if
 * this number stops fitting — it runs automatically after `npm run ingest`,
 * because growing the corpus is what erodes the gap. See THEORY.md §9.10.
 */
export const MATCH_THRESHOLD = 0.26;
