/**
 * Seeds public.documents with embeddings. Run: npm run ingest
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

const content = [
  "Beyond Mars: speculating life on distant planets.",
  "Jazz under stars: a night in New Orleans' music scene.",
  "Mysteries of the deep: exploring uncharted ocean caves.",
  "Rediscovering lost melodies: the rebirth of vinyl culture.",
  "Tales from the tech frontier: decoding AI ethics.",
  "The soundscape of silence (30 min): Traverse the globe with sonic explorers to find the world's most serene and silent spots.",
  "Decoding dreams (1 hr 22 min): Step into the realm of the subconscious, deciphering the intricate narratives woven by our dreams.",
  "Time capsules (50 min): Revel in the bizarre, endearing, and profound discoveries that unveil the quirks of a century past.",
  "Frozen in time (1 hr 40 min): Embark on an icy expedition, unearthing secrets hidden within the majestic ancient glaciers.",
  "Songs of the Sea (1 hr): Dive deep with marine biologists to understand the intricate whale songs echoing in our vast oceans.",
];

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

async function main() {
  const { data: existing, error: readError } = await supabase
    .from('documents')
    .select('id, content, metadata');

  if (readError) throw readError;

  // A row is only reusable if it was embedded by the model we are searching
  // with — vectors from different models describe different spaces, so mixing
  // them returns quiet nonsense rather than an error. Rows from an older model
  // are dropped and re-embedded.
  const stale = existing.filter((row) => row.metadata?.model !== MODEL);

  if (stale.length) {
    const previous = [...new Set(stale.map((row) => row.metadata?.model ?? 'unknown'))];
    console.log(`Re-embedding ${stale.length} row(s) from ${previous.join(', ')} → ${MODEL}.`);

    const { error: deleteError } = await supabase
      .from('documents')
      .delete()
      .in('id', stale.map((row) => row.id));

    if (deleteError) throw deleteError;
  }

  const staleIds = new Set(stale.map((row) => row.id));
  const stored = new Set(
    existing.filter((row) => !staleIds.has(row.id)).map((row) => row.content)
  );
  const pending = content.filter((text) => !stored.has(text));

  if (!pending.length) {
    console.log(`Nothing to do — all ${content.length} documents are stored, embedded by ${MODEL}.`);
    return;
  }

  // One batched call rather than one request per chunk.
  const response = await openai.embeddings.create({
    model: MODEL,
    input: pending,
  });

  // Pair each embedding with its input by index rather than trusting response order.
  const rows = response.data.map((item) => ({
    content: pending[item.index],
    embedding: item.embedding,
    // Stamp the model so a future swap can find these rows and redo them.
    metadata: { model: MODEL },
  }));

  const { error: writeError } = await supabase.from('documents').insert(rows);

  if (writeError) throw writeError;

  console.log(`Inserted ${rows.length} document(s) embedded by ${MODEL}; ${stored.size} already current.`);
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
