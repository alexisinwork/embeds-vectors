/**
 * Checks that MATCH_THRESHOLD still fits the corpus. Run: npm run eval
 * Runs automatically after `npm run ingest` (package.json `postingest`).
 *
 * A threshold is a claim about two distributions:
 *
 *   floor    the lowest score a query gets on the document it should find
 *   ceiling  the highest score anything gets on a query that should match nothing
 *
 * The threshold has to sit between them. The reason this needs to be a command
 * rather than a one-time measurement is that the ceiling is a max over the
 * corpus: every document added is another chance for some unrelated query to
 * land near it, so growth can only push the ceiling up, never down. The floor
 * drifts down at the same time as later documents cover vaguer topics. Nothing
 * errors when the gap closes — searches just start returning confident
 * nonsense, or silently returning nothing. Hence a check that fails loudly.
 *
 * Node only, but unlike ingest.js it connects with the *publishable* key, so it
 * exercises the same path the browser does — RLS policies and the EXECUTE grant
 * on match_documents included. An eval that ran as service_role could pass
 * while the actual app returned nothing.
 */
import OpenAI from 'openai';
import { createClient } from '@supabase/supabase-js';
import { MODEL, MATCH_THRESHOLD } from './embeddingModel.js';

/**
 * Queries that SHOULD find a specific document, paired with a substring that
 * identifies it. Two phrasings each, because the floor is set by the clumsiest
 * way someone might ask, not the neatest.
 */
const positives = [
  ['is there life on other planets?', 'Beyond Mars'],
  ['alien life beyond our solar system', 'Beyond Mars'],
  ['live music in New Orleans', 'Jazz under stars'],
  ['jazz clubs at night', 'Jazz under stars'],
  ['underwater cave exploration', 'Mysteries of the deep'],
  ["what's hidden in unexplored ocean caverns", 'Mysteries of the deep'],
  ['why are records popular again', 'Rediscovering lost melodies'],
  ['vinyl comeback', 'Rediscovering lost melodies'],
  ['moral questions about artificial intelligence', 'Tales from the tech frontier'],
  ['AI ethics', 'Tales from the tech frontier'],
  ['the quietest places on earth', 'The soundscape of silence'],
  ['where can I find total silence', 'The soundscape of silence'],
  ['what do dreams mean', 'Decoding dreams'],
  ['interpreting the subconscious while asleep', 'Decoding dreams'],
  ['what people buried 100 years ago', 'Time capsules'],
  ['old artifacts from a past century', 'Time capsules'],
  ['glacier expedition', 'Frozen in time'],
  ['ancient ice discoveries', 'Frozen in time'],
  ['whale communication', 'Songs of the Sea'],
  ['marine biologists studying whale sounds', 'Songs of the Sea'],
];

/**
 * Queries that should find NOTHING. Without these a threshold tuned only on
 * queries you expect to succeed will happily let everything through — the
 * cheapest mistake to make and the hardest to notice.
 */
const negatives = [
  'bananas in a wheelbarrow',
  'how do I file my taxes',
  'best recipe for sourdough bread',
  'cheap flights to Lisbon',
  'javascript array sort function',
  'symptoms of the common cold',
];

/** How far the threshold must stay clear of each end before this fails. */
const MARGIN = 0.05;

const {
  VITE_OPENAI_API_KEY: openaiKey,
  VITE_SUPABASE_URL: supabaseUrl,
  VITE_SUPABASE_PUBLISHABLE_KEY: publishableKey,
} = process.env;

const missing = Object.entries({
  VITE_OPENAI_API_KEY: openaiKey,
  VITE_SUPABASE_URL: supabaseUrl,
  VITE_SUPABASE_PUBLISHABLE_KEY: publishableKey,
})
  .filter(([, value]) => !value)
  .map(([name]) => name);

if (missing.length) {
  console.error(`Missing env var(s): ${missing.join(', ')}\nCopy .env.example to .env and fill it in.`);
  process.exit(1);
}

const openai = new OpenAI({ apiKey: openaiKey });
const supabase = createClient(supabaseUrl, publishableKey);

const failures = [];

async function main() {
  const { data: corpus, error: readError } = await supabase
    .from('documents')
    .select('id, content, metadata')
    .order('id');

  if (readError) throw readError;

  if (!corpus.length) {
    console.error('No documents stored. Run `npm run ingest` first.');
    process.exit(1);
  }

  const wrongModel = corpus.filter((row) => row.metadata?.model !== MODEL);
  if (wrongModel.length) {
    console.error(`${wrongModel.length} row(s) embedded by another model. Run \`npm run ingest\`.`);
    process.exit(1);
  }

  // Every stored document needs at least one query aimed at it, or the labelled
  // set quietly falls behind the corpus and the floor stops meaning anything.
  // This is what forces the two to be maintained together.
  const unclaimed = corpus.filter(
    (row) => !positives.some(([, want]) => row.content.includes(want))
  );
  for (const row of unclaimed) {
    failures.push(`no eval query covers document ${row.id}: "${row.content.slice(0, 60)}"`);
  }

  const queries = [...positives.map(([query]) => query), ...negatives];
  const response = await openai.embeddings.create({ model: MODEL, input: queries });

  // Pair by index rather than trusting response order, as ingest.js does.
  const vectors = [];
  for (const item of response.data) vectors[item.index] = item.embedding;

  // threshold -1 returns the whole ranking, so the raw distribution is visible
  // rather than whatever the current cutoff already lets through.
  const rank = async (embedding) => {
    const { data, error } = await supabase.rpc('match_documents', {
      query_embedding: embedding,
      match_threshold: -1,
      match_count: 200,
    });
    if (error) throw error;
    return data;
  };

  let floor = { similarity: Infinity };
  let topRanked = 0;

  console.log('POSITIVES — score of the intended document\n');
  for (const [i, [query, want]] of positives.entries()) {
    const rows = await rank(vectors[i]);
    const matches = rows.filter((row) => row.content.includes(want));

    if (matches.length !== 1) {
      failures.push(`"${want}" matches ${matches.length} documents — make the label unambiguous`);
      continue;
    }

    const [hit] = matches;
    const position = rows.indexOf(hit) + 1;
    if (position === 1) topRanked++;
    if (hit.similarity < floor.similarity) floor = { ...hit, query };

    const flag = hit.similarity < MATCH_THRESHOLD + MARGIN ? ' <-- near threshold' : '';
    console.log(`  ${hit.similarity.toFixed(4)}  #${position}  ${query}${flag}`);
  }

  let ceiling = { similarity: -Infinity };

  console.log('\nNEGATIVES — best score anything in the corpus reaches\n');
  for (const [i, query] of negatives.entries()) {
    const [top] = await rank(vectors[positives.length + i]);
    if (top.similarity > ceiling.similarity) ceiling = { ...top, query };

    const flag = top.similarity > MATCH_THRESHOLD - MARGIN ? ' <-- near threshold' : '';
    console.log(`  ${top.similarity.toFixed(4)}      ${query}${flag}`);
    console.log(`               -> ${top.content.slice(0, 58)}`);
  }

  if (floor.similarity < MATCH_THRESHOLD + MARGIN) {
    failures.push(
      `floor ${floor.similarity.toFixed(4)} ("${floor.query}") leaves under ${MARGIN} ` +
        `headroom above MATCH_THRESHOLD ${MATCH_THRESHOLD} — real matches are close to ` +
        `being silently dropped`
    );
  }

  if (ceiling.similarity > MATCH_THRESHOLD - MARGIN) {
    failures.push(
      `ceiling ${ceiling.similarity.toFixed(4)} ("${ceiling.query}") is within ${MARGIN} ` +
        `of MATCH_THRESHOLD ${MATCH_THRESHOLD} — unrelated queries are close to ` +
        `returning results`
    );
  }

  const gap = floor.similarity - ceiling.similarity;
  const midpoint = (floor.similarity + ceiling.similarity) / 2;

  console.log(`\nmodel      ${MODEL}`);
  console.log(`corpus     ${corpus.length} documents, ${positives.length} positive / ${negatives.length} negative queries`);
  console.log(`floor      ${floor.similarity.toFixed(4)}  "${floor.query}"`);
  console.log(`ceiling    ${ceiling.similarity.toFixed(4)}  "${ceiling.query}"`);
  console.log(`gap        ${gap.toFixed(4)}`);
  console.log(`threshold  ${MATCH_THRESHOLD}  (best fit right now: ${midpoint.toFixed(4)})`);
  console.log(`rank@1     ${topRanked}/${positives.length}`);

  if (failures.length) {
    console.error('\nFAIL');
    for (const failure of failures) console.error(`  - ${failure}`);
    if (gap > 2 * MARGIN) {
      console.error(`\nSet MATCH_THRESHOLD in embeddingModel.js to ~${midpoint.toFixed(2)}.`);
    } else {
      console.error(
        `\nThe gap itself has closed to ${gap.toFixed(4)} — no threshold fits. ` +
          `The corpus has outgrown a single global cutoff; see THEORY.md §9.10.`
      );
    }
    process.exit(1);
  }

  console.log('\nOK — threshold sits clear of both ends.');
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
