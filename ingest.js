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

const content = [
  "Beyond Mars: speculating life on distant planets.",
  "Jazz under stars: a night in New Orleans' music scene.",
  "Mysteries of the deep: exploring uncharted ocean caves.",
  "Rediscovering lost melodies: the rebirth of vinyl culture.",
  "Tales from the tech frontier: decoding AI ethics.",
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
  // Re-runnable: skip anything already stored, so repeat runs don't duplicate.
  const { data: existing, error: readError } = await supabase
    .from('documents')
    .select('content');

  if (readError) throw readError;

  const stored = new Set(existing.map((row) => row.content));
  const pending = content.filter((text) => !stored.has(text));

  if (!pending.length) {
    console.log(`Nothing to do — all ${content.length} documents are already stored.`);
    return;
  }

  // One batched call rather than one request per chunk.
  const response = await openai.embeddings.create({
    model: 'text-embedding-ada-002',
    input: pending,
  });

  // Pair each embedding with its input by index rather than trusting response order.
  const rows = response.data.map((item) => ({
    content: pending[item.index],
    embedding: item.embedding,
  }));

  const { error: writeError } = await supabase.from('documents').insert(rows);

  if (writeError) throw writeError;

  console.log(`Inserted ${rows.length} document(s); ${stored.size} already present.`);
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
