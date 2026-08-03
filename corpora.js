/**
 * The one place a corpus is described.
 *
 * Same argument as embeddingModel.js, applied one level up. Two corpora means
 * every file downstream — chunking, ingest, eval, retrieval, prompts — needs to
 * know a handful of facts about each one, and writing those facts out twice is
 * how the two halves drift apart. A movie searched against the podcast
 * threshold, or chunked at the podcast size, produces no error at all. It just
 * quietly retrieves worse.
 *
 * Plain ESM with no dependencies, so it loads unchanged in Node (ingest, eval)
 * and in the browser under Vite (rag).
 *
 * `source` and `chunkSize` are only meaningful in Node; the browser never reads
 * either. They live here anyway, because splitting this file by runtime would
 * put two halves of one corpus's definition in two places, which is the failure
 * the file exists to prevent.
 */

/**
 * CHUNK_SIZE has to clear two bars in each corpus, and CharacterTextSplitter
 * *merges* adjacent splits while they fit, so both bars are real:
 *
 *   >= the longest record   or that record gets split mid-way, stranding a
 *                           fragment with no title attached (see chunk.js)
 *   <  the two shortest     or they merge into a single chunk holding two
 *      combined             unrelated entries
 *
 * The windows are not close to each other, which is the whole reason this is
 * per-corpus. Podcasts have room; movies barely do:
 *
 *   podcasts   records 734–883    window [883, 1488)    picked 1000
 *   movies     records 324–678    window [678,  753)    picked  700
 *
 * Reusing the podcast 1000 on movies merges the two shortest films (324 + 427
 * + 2 = 753) into one chunk. No error, no warning — just a chunk that is two
 * films, retrieving as neither.
 *
 * Both picks sit low in their window on purpose. The two failures are not
 * symmetric: overshooting leaves a record whole and *warns*, while undershooting
 * the merge bar glues two records together silently. Lean toward the loud one.
 */

/**
 * Threshold is `null` until it has been measured against real embeddings.
 * Guessing it, or inheriting the other corpus's number, is precisely the mistake
 * THEORY.md §9.9 and §9.10 are about — scores are not comparable across models
 * *or* across differently shaped documents. `npm run eval` measures it and
 * prints the value to paste here.
 */
export const CORPORA = {
  podcasts: {
    key: 'podcasts',
    source: 'podcasts.txt',
    table: 'podcasts',
    fn: 'match_podcasts',
    chunkSize: 1000,
    threshold: 0.17,

    // Prompt vocabulary. The answerer's rules are identical for both corpora and
    // only the nouns change, so they are data rather than two near-identical
    // prompts that will drift.
    label: 'podcast library',
    noun: 'episode',
    nouns: 'episodes',
    blurb:
      'space and distant planets, jazz and vinyl, ocean caves and whale songs, ' +
      'glaciers, dreams, AI ethics, and the search for silence',

    /**
     * Words the condenser must not add. Every document in this corpus is a
     * podcast episode, so "podcast" describes all of them equally: it adds no
     * way to tell them apart and lifts every score together, including the
     * unrelated ones. That is the ceiling, and the ceiling is half of what the
     * threshold was measured against. See CONDENSER_SYSTEM in chatModel.js.
     */
    stopWords: ['podcast', 'episode', 'show', 'host', 'library'],
  },

  movies: {
    key: 'movies',
    source: 'movies.txt',
    table: 'movies',
    fn: 'match_movies',
    chunkSize: 700,
    threshold: 0.2,

    label: 'film library',
    noun: 'film',
    nouns: 'films',
    blurb:
      'recent cinema — blockbusters and animation, horror and comedy, ' +
      'biographical drama and whodunnits',

    stopWords: ['movie', 'film', 'cinema', 'library'],
  },
};

/** Stable iteration order for ingest, eval, and anything that reports on both. */
export const CORPUS_KEYS = Object.keys(CORPORA);

/**
 * A threshold of null passed into match_* would compare against SQL NULL, which
 * is not false but *unknown* — the WHERE clause excludes every row and the app
 * reports an empty library rather than a missing setting. Refusing to run is the
 * only version of this that is debuggable.
 */
export function requireThreshold(corpus) {
  if (typeof corpus.threshold !== 'number') {
    throw new Error(
      `${corpus.key} has no measured threshold yet. Run \`npm run ingest\`, then ` +
        `put the value eval.js prints into corpora.js.`
    );
  }
  return corpus.threshold;
}
