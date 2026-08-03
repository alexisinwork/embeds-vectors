/**
 * Seeds each corpus table with embeddings. Run: npm run ingest
 *
 * Chunking lives in chunk.js and the per-corpus facts live in corpora.js; this
 * file handles what is already stored, what is now stale, and what still needs
 * embedding. It walks every corpus, because the failure it exists to prevent —
 * corpus and index drifting apart — is not less likely when there are two.
 *
 * Node only. Uses the service_role key, which bypasses RLS — that is why the
 * write path lives here instead of in the browser app, where the anon role has
 * a SELECT policy and no write policy.
 *
 * Builds its own clients rather than importing config.js / supabaseClient.js,
 * because those read import.meta.env, which only exists under Vite.
 */
import OpenAI from 'openai';
import { createClient } from '@supabase/supabase-js';
import { MODEL } from './embeddingModel.js';
import { CORPORA, CORPUS_KEYS } from './corpora.js';
import { loadChunks } from './chunk.js';

const {
  VITE_OPENAI_API_KEY: openaiKey,
  VITE_SUPABASE_URL: supabaseUrl,
  SUPABASE_SERVICE_ROLE_KEY: serviceRoleKey,
} = process.env;

const missing = Object.entries({
  VITE_OPENAI_API_KEY: openaiKey,
  VITE_SUPABASE_URL: supabaseUrl,
  SUPABASE_SERVICE_ROLE_KEY: serviceRoleKey,
})
  .filter(([, value]) => !value)
  .map(([name]) => name);

if (missing.length) {
  console.error(`Missing env var(s): ${missing.join(', ')}\nCopy .env.example to .env and fill it in.`);
  process.exit(1);
}

const openai = new OpenAI({ apiKey: openaiKey });
const supabase = createClient(supabaseUrl, serviceRoleKey);

/** Shallow equality over metadata, whose values are all primitives. */
function sameMetadata(a = {}, b = {}) {
  const keysA = Object.keys(a).sort();
  const keysB = Object.keys(b).sort();
  return (
    keysA.length === keysB.length &&
    keysA.every((key, index) => keysB[index] === key && a[key] === b[key])
  );
}

async function ingestCorpus(corpus) {
  const chunks = await loadChunks(corpus);
  const wanted = new Map(chunks.map((chunk) => [chunk.content, chunk]));

  const sizes = chunks.map((chunk) => chunk.content.length);
  console.log(
    `\n${corpus.key}: ${chunks.length} chunk(s) from ${corpus.source}, ` +
      `${Math.min(...sizes)}–${Math.max(...sizes)} chars (chunkSize ${corpus.chunkSize}).`
  );

  const { data: existing, error: readError } = await supabase
    .from(corpus.table)
    .select('id, content, metadata');

  if (readError) throw readError;

  // A stored row survives only if it is still in the corpus AND was embedded by
  // the model we search with. Two independent ways to go stale:
  //
  //   model drift   vectors from different models describe different spaces, so
  //                 mixing them returns quiet nonsense rather than an error.
  //   corpus drift  the source text changed, so the row describes something no
  //                 longer being ingested.
  //
  // Corpus drift is the one that bites when chunking changes. Matching on
  // content alone leaves the superseded rows in place, because they simply never
  // appear in the new input. The corpus then holds both the old and new shape of
  // every document, and retrieval quietly ranks them against each other.
  const obsolete = existing.filter(
    (row) => !wanted.has(row.content) || row.metadata?.model !== MODEL
  );

  if (obsolete.length) {
    const wrongModel = obsolete.filter((row) => row.metadata?.model !== MODEL).length;
    const dropped = obsolete.length - wrongModel;
    console.log(
      `  deleting ${obsolete.length} stale row(s): ${wrongModel} from another model, ` +
        `${dropped} no longer in the corpus.`
    );

    const { error: deleteError } = await supabase
      .from(corpus.table)
      .delete()
      .in('id', obsolete.map((row) => row.id));

    if (deleteError) throw deleteError;
  }

  const obsoleteIds = new Set(obsolete.map((row) => row.id));
  const current = existing.filter((row) => !obsoleteIds.has(row.id));

  // Metadata can change without the text changing — a new stamp added in
  // chunk.js, a corpus renamed. The embedding is still correct in that case, so
  // re-embedding to fix a label would be paying an API call for a column update.
  // Patch it in place instead, and leave the vector alone.
  const drifted = current.filter(
    (row) => !sameMetadata(row.metadata, { ...wanted.get(row.content).metadata, model: MODEL })
  );

  if (drifted.length) {
    console.log(`  refreshing metadata on ${drifted.length} row(s); embeddings untouched.`);
    for (const row of drifted) {
      const { error: updateError } = await supabase
        .from(corpus.table)
        .update({ metadata: { ...wanted.get(row.content).metadata, model: MODEL } })
        .eq('id', row.id);

      if (updateError) throw updateError;
    }
  }

  const stored = new Set(current.map((row) => row.content));
  const pending = chunks.filter((chunk) => !stored.has(chunk.content));

  if (!pending.length) {
    console.log(`  nothing to embed — all ${chunks.length} chunks stored, embedded by ${MODEL}.`);
    return;
  }

  // One batched call rather than one request per chunk.
  const response = await openai.embeddings.create({
    model: MODEL,
    input: pending.map((chunk) => chunk.content),
  });

  // Pair each embedding with its input by index rather than trusting response order.
  const rows = response.data.map((item) => ({
    content: pending[item.index].content,
    embedding: item.embedding,
    // Stamp the model so a future swap can find these rows and redo them.
    metadata: { ...pending[item.index].metadata, model: MODEL },
  }));

  const { error: writeError } = await supabase.from(corpus.table).insert(rows);

  if (writeError) throw writeError;

  console.log(`  inserted ${rows.length} chunk(s) embedded by ${MODEL}; ${stored.size} already current.`);
}

async function main() {
  // Sequential rather than parallel: the console output is a report, and two
  // corpora interleaving their lines would make it unreadable for no gain worth
  // having on two small files.
  for (const key of CORPUS_KEYS) {
    await ingestCorpus(CORPORA[key]);
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
