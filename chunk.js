/**
 * Turns a corpus source file into the units that get embedded. Node only —
 * ingest.js and eval.js are the importers.
 *
 * Chunking is the decision that quietly determines retrieval quality
 * (THEORY.md §4), and this file is small because both source files already
 * carry the right structure. Every entry is a blank-line-separated record:
 *
 *   podcasts.txt                        movies.txt
 *   Beyond Mars: January 5th - 1 hr     Oppenheimer: 2023 | R | 3h | 8.6 rating
 *   Host: ...                           'Oppenheimer' is an epic biographical
 *   Guest interviews: ...               drama about ...
 *   Average rating: ...
 *   Episode description: ...
 *   Highlights: ...
 *   Review: ...
 *
 * One record is one retrievable thing, so one record is one chunk. Splitting
 * finer would be actively harmful: a chunk holding only the Highlights line is a
 * floating quotation with no title attached, so retrieving it tells you a
 * memorable sentence exists but not which episode to go and listen to. The title
 * has to travel with the text that gets embedded.
 *
 * What differs between the two corpora is only the size at which that holds —
 * see the CHUNK_SIZE note in corpora.js for the measured windows, which do not
 * overlap.
 */
import { readFile } from 'node:fs/promises';
import { CharacterTextSplitter } from '@langchain/textsplitters';

/*
 * CharacterTextSplitter rather than the usual default of
 * RecursiveCharacterTextSplitter — though on these files the two produce
 * byte-identical output. Recursive tries "\n\n" first, and every piece that
 * yields is already under chunkSize, so the recursion never fires.
 *
 * They diverge on exactly one input: a record longer than chunkSize. Recursive
 * falls back to "\n" and emits a second chunk beginning "Highlights: ..." — a
 * quotation with no title attached, the failure this whole file is arranged to
 * avoid. CharacterTextSplitter keeps the record whole and warns.
 *
 * Whole-and-oversized is the better failure here, because oversized costs
 * nothing: the longest record is roughly 320 tokens against this model's 8191
 * limit. chunkSize is not protecting a model constraint. In this configuration
 * it is a merge threshold and not a size cap, which is why exceeding it is
 * survivable and decapitating a record is not.
 *
 * Recursive is still the right default for prose, or for any source whose
 * structure you do not already know. These sources' structure is known.
 */

/**
 * Zero overlap — and on these files every other value is *identical*, which is
 * worth knowing before anyone tunes it expecting an effect.
 *
 * The usual rule of thumb is ~10% of chunkSize. It earns that default on
 * continuous prose, where a boundary is an arbitrary cut: the setup lands in one
 * chunk and the payoff in the next, and neither retrieves well for a query about
 * the idea that straddles them. Overlap heals the seam.
 *
 * Neither half of that applies here. The boundaries are semantic rather than
 * arbitrary — each record is a complete entry, so nothing is severed. And
 * mechanically the parameter cannot bite: overlap is carried forward one whole
 * *split* at a time and the splitter never subdivides a split to produce it.
 * Every split here is a record that already fits chunkSize, so each is emitted
 * alone and the carry-forward drops it entirely. Measured: `chunkOverlap: 100`
 * returns byte-identical chunks. There is no "10% of a record" to be had.
 */
const CHUNK_OVERLAP = 0;

/**
 * Reads one corpus and returns its chunks, each stamped with where it came from.
 *
 * `metadata.corpus` is what lets ingest and eval tell rows apart without
 * re-reading the source files, and it is deliberately the corpus *key* rather
 * than the filename — the filename is an implementation detail that could change
 * without the corpus changing.
 */
export async function loadChunks(corpus) {
  // readFile, not fetch. The starter for this used `fetch('podcasts.txt')`,
  // which is a browser idiom — Node's fetch has no notion of a path relative to
  // the project, and ingest runs in Node because it needs the service_role key.
  const text = await readFile(new URL(corpus.source, import.meta.url), 'utf8');

  const splitter = new CharacterTextSplitter({
    separator: '\n\n',
    chunkSize: corpus.chunkSize,
    chunkOverlap: CHUNK_OVERLAP,
  });

  const chunks = await splitter.splitText(text);

  return chunks.map((content, index) => ({
    content,
    metadata: {
      corpus: corpus.key,
      source: corpus.source,
      chunk: index,
      // The first line is the title line in both formats. Kept in metadata as
      // well as in the text so ingest and eval can name a chunk without
      // re-parsing it.
      title: content.split('\n')[0],
    },
  }));
}
