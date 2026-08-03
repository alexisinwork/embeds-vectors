/**
 * Checks that each corpus threshold still fits its corpus, and that the router
 * still sends questions to the right library. Run: npm run eval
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
 * Everything is measured per corpus, because a threshold is a property of the
 * documents as much as of the model: podcast records run 734–883 characters and
 * movie records 324–678, and longer text scores lower against a short query.
 * One number cannot describe both distributions. See embeddingModel.js.
 *
 * The router gets its own section. It is the only component that can send a
 * question to the wrong library, and a wrong library is invisible in the answer
 * — the reply is fluent, grounded, and about the wrong thing.
 *
 * Node only, but unlike ingest.js it connects with the *publishable* key, so it
 * exercises the same path the browser does — RLS policies and the EXECUTE grants
 * on match_podcasts / match_movies included. An eval that ran as service_role
 * could pass while the actual app returned nothing.
 */
import OpenAI from 'openai';
import { createClient } from '@supabase/supabase-js';
import { MODEL } from './embeddingModel.js';
import { CORPORA, CORPUS_KEYS } from './corpora.js';
import { route, UNCLEAR } from './router.js';
import { keepRelevant } from './relevance.js';
import { condense } from './condense.js';
import { isFixedReply } from './chatModel.js';

/**
 * Queries that SHOULD find a specific document, paired with a substring that
 * identifies it. Two phrasings each, because the floor is set by the clumsiest
 * way someone might ask, not the neatest.
 *
 * Labels are matched with `content.includes`, which is case-sensitive, so they
 * track the source files exactly.
 *
 * These are written the way the *condenser* emits queries — short, topical, and
 * free of the corpus's own stop words. Measuring with "a movie about the atomic
 * bomb" would measure a query shape the pipeline never actually produces, and
 * would inflate every score together (see condenserSystem in chatModel.js).
 */
const LABELLED = {
  podcasts: {
    positives: [
      ['is there life on other planets?', 'Beyond Mars'],
      ['alien life beyond our solar system', 'Beyond Mars'],
      ['live music in New Orleans', 'Jazz Under Stars'],
      ['jazz clubs at night', 'Jazz Under Stars'],
      ['underwater cave exploration', 'Mysteries of the Deep'],
      ["what's hidden in unexplored ocean caverns", 'Mysteries of the Deep'],
      ['why are records popular again', 'Rediscovering Lost Melodies'],
      ['vinyl comeback', 'Rediscovering Lost Melodies'],
      ['moral questions about artificial intelligence', 'Tales from the Tech Frontier'],
      ['AI ethics', 'Tales from the Tech Frontier'],
      ['the quietest places on earth', 'The Soundscape of Silence'],
      ['where can I find total silence', 'The Soundscape of Silence'],
      ['what do dreams mean', 'Decoding Dreams'],
      ['interpreting the subconscious while asleep', 'Decoding Dreams'],
      ['what people buried 100 years ago', 'Time Capsules'],
      ['old artifacts from a past century', 'Time Capsules'],
      ['glacier expedition', 'Frozen in Time'],
      ['ancient ice discoveries', 'Frozen in Time'],
      ['whale communication', 'Songs of the Sea'],
      ['marine biologists studying whale sounds', 'Songs of the Sea'],

      // Chunking put hosts, guests, ratings and reviews into the embedded text
      // alongside the description. A labelled set that only ever asked about
      // subject matter would leave all of that embedded but unmeasured.
      ['hosted by Danielle Mitchell', 'Beyond Mars'],
      ['interview with a glaciologist', 'Frozen in Time'],
      ['which one had an acoustic ecologist on', 'The Soundscape of Silence'],
    ],
    negatives: [
      'bananas in a wheelbarrow',
      'how do I file my taxes',
      'best recipe for sourdough bread',
      'cheap flights to Lisbon',
      'javascript array sort function',
      'symptoms of the common cold',
    ],
  },

  movies: {
    positives: [
      ['the making of the atomic bomb', 'Oppenheimer'],
      ['Manhattan Project physicist', 'Oppenheimer'],
      ['animated story about fire and water characters', 'Elemental'],
      ['a city where the elements live together', 'Elemental'],
      ['navy test pilot training graduates', 'Top Gun'],
      ['fighter jet aviator pushing the limits', 'Top Gun'],
      ['a doll travels to the real world', 'Barbie'],
      ['Ken and Barbie Land', 'Barbie'],
      ['exclusive restaurant on a remote island', 'The Menu'],
      ['a chef with shocking surprises', 'The Menu'],
      ['lifelike doll that protects a child', 'M3GAN'],
      ['roboticist builds an AI companion', 'M3GAN'],
      ['murder weekend on a Greek island', 'Glass Onion'],
      ['Benoit Blanc detective', 'Glass Onion'],
      ['Brooklyn plumbers transported through a pipe', 'Super Mario'],
      ['brothers rescue a captured princess', 'Super Mario'],
      ['retired detective attends a seance', 'A Haunting in Venice'],
      ['post-war crime mystery', 'A Haunting in Venice'],
      ['alien scarab gives a teenager armour', 'Blue Beetle'],
      ['superhero with an ancient relic suit', 'Blue Beetle'],
      ['elite team of mercenaries', 'Expend4bles'],
      ['high stakes missions too dangerous for others', 'Expend4bles'],
      ['junior stargazing competition', 'Asteroid City'],
      ['a grieving father takes his family away', 'Asteroid City'],
    ],
    /**
     * Deliberately free of food and travel. "sourdough bread" is a clean
     * negative against podcasts and a dishonest one against movies, where The
     * Menu is set in a restaurant — it would measure a near-miss as if it were
     * noise and push the ceiling up for the wrong reason.
     */
    negatives: [
      'bananas in a wheelbarrow',
      'how do I file my taxes',
      'javascript array sort function',
      'symptoms of the common cold',
      'mortgage interest rates explained',
      'how to knit a scarf',
    ],
  },
};

/**
 * Conversations with the library they should be routed to.
 *
 * The multi-turn cases are the point. Routing is re-decided every turn from
 * history rather than stored, so "movies" on turn two holding on turn four is
 * behaviour, not state — and behaviour is the kind of thing that stops working
 * silently when a prompt is edited.
 *
 * The ambiguous cases matter just as much in the other direction. A router that
 * never says unclear passes a naive accuracy check while quietly guessing on
 * every question that spans both libraries, which is the exact behaviour this
 * feature exists to prevent.
 */
const ROUTES = [
  // Format words present — no excuse for getting these wrong.
  [['what should I watch tonight'], 'movies'],
  [['a thriller set in a restaurant'], 'movies'],
  [['who directed the one about the atomic bomb'], 'movies'],
  [['what should I listen to on my commute'], 'podcasts'],
  [['an episode about whale songs'], 'podcasts'],
  [['who hosts the one about glaciers'], 'podcasts'],

  // Subject only, covered by both libraries. These must ask.
  [['something about space'], UNCLEAR],
  [['I want something about science'], UNCLEAR],
  [['recommend me something good'], UNCLEAR],

  // The clarifying exchange itself: ask, get an answer, honour it.
  [
    [
      'something about space',
      'Happy to dig in — are you curious about movies or podcasts?',
      'movies',
    ],
    'movies',
  ],
  [
    [
      'something about space',
      'Happy to dig in — are you curious about movies or podcasts?',
      'podcasts please',
    ],
    'podcasts',
  ],

  // Stickiness: a follow-up that means nothing on its own stays where it was.
  [
    [
      'a film about the atomic bomb',
      'Oppenheimer follows the physicist leading the Manhattan Project.',
      'how long is it?',
    ],
    'movies',
  ],
  [
    [
      'an episode about whale songs',
      'Songs of the Sea has marine biologists on whale communication.',
      'the shorter one?',
    ],
    'podcasts',
  ],

  // ...and a switch that must actually switch.
  [
    [
      'an episode about whale songs',
      'Songs of the Sea has marine biologists on whale communication.',
      'any films about the ocean?',
    ],
    'movies',
  ],
];

/**
 * Queries that clear a threshold but must not reach the answerer, paired with
 * ones that must survive.
 *
 * This section exists because the negative sets above are all *far-field* —
 * taxes, sourdough, javascript — and a threshold measured against those does not
 * bound near-field noise at all. Measured against the podcast corpus:
 *
 *   "what people buried 100 years ago"   0.2133   <- the floor, a real match
 *   "elon musk"                          0.2642
 *   "SpaceX rocket launches"             0.3028
 *
 * Neither of the last two has any counterpart in the corpus, and both outscore
 * the worst true match. The gap is inverted; no cutoff admits the first and
 * rejects the others. So this is deliberately *not* measured as a threshold
 * negative — adding these to `negatives` would report an unfixable failure and
 * suggest a number that cannot exist. What is testable is the defence: the
 * relevance gate must clear them out before the answerer sees them.
 *
 * The `keep` cases are as load-bearing as the `none` ones. A gate that returned
 * nothing for everything would refuse every absent entity and pass a
 * refusal-only check while making the app useless.
 */
const GROUNDING = [
  ['elon musk', 'podcasts', 'none'],
  ['jeff bezos', 'podcasts', 'none'],
  ['jeff bezos', 'movies', 'none'],
  ['Taylor Swift', 'podcasts', 'none'],
  ['the Titanic', 'podcasts', 'none'],
  ['SpaceX rocket launches', 'podcasts', 'none'],

  ['whale communication', 'podcasts', 'keep'],
  ['glacier expedition', 'podcasts', 'keep'],
  ['hosted by Danielle Mitchell', 'podcasts', 'keep'],
  ['the making of the atomic bomb', 'movies', 'keep'],
  ['Benoit Blanc detective', 'movies', 'keep'],
  ['Ken and Barbie Land', 'movies', 'keep'],
];

/**
 * Conversations paired with what the condensed query must and must not contain.
 *
 * The condenser sits inside the retrieval path and was for a long time the only
 * stage with nothing measuring it. It produced three user-visible bugs in a row,
 * each found by hand in the running app — see the header of condense.js. This
 * section is the answer to that.
 *
 * Assertions are on substrings rather than exact strings on purpose. The exact
 * phrasing is the model's business and will drift; what must hold is that the
 * user's subject survives and that things which have no business in a search
 * query stay out of it.
 */
const CONDENSING = [
  {
    label: 'a taste proxy is not a search subject',
    corpus: 'podcasts',
    turns: ['recommend me something Jeff Bezos would love', 'podcasts'],
    forbid: ['bezos'],
    require: ['space'],
  },
  {
    label: 'a person named as the subject stays in the query',
    corpus: 'podcasts',
    turns: ['is there an episode about Jeff Bezos'],
    require: ['bezos'],
  },
  {
    label: 'a new topic replaces the old one rather than joining it',
    corpus: 'podcasts',
    turns: ['recommend me something Jeff Bezos would love', 'podcasts', 'AI ethics'],
    forbid: ['bezos', 'space'],
    require: ['ai'],
  },
  {
    label: 'the corpus blurb never becomes the query',
    corpus: 'movies',
    turns: [
      'something about space',
      "I don't have anything in the film library that matches that. It's a small collection — recent cinema — blockbusters and animation, horror and comedy, biographical drama and whodunnits. Try one of those?",
      'who directed it?',
    ],
    forbid: ['whodunnit', 'blockbuster'],
  },
  {
    label: 'the condenser rewrites rather than answers',
    corpus: 'movies',
    turns: [
      'who directed Oppenheimer',
      'Christopher Nolan directed Oppenheimer.',
      'and how long is it?',
    ],
    forbid: ['nolan'],
    require: ['oppenheimer'],
  },
  {
    label: 'stop words come out even when the user typed them',
    corpus: 'movies',
    turns: ['a film about competitive cheese rolling', 'yes', 'that one'],
    forbid: ['film', 'movie'],
  },
];

/**
 * How far a threshold must sit from each end, as a fraction of the gap between
 * them.
 *
 * This was an absolute 0.05, and replacing it is the lesson podcasts.txt taught.
 * Chunking the full records instead of one-line summaries compressed the whole
 * distribution — floor 0.3543 → 0.2133, ceiling 0.1687 → 0.1308 — because longer
 * text scores lower against short queries. A constant derived from terse
 * documents then rejected 0.17, a threshold that separates the two ends cleanly,
 * and reported it as "the corpus has outgrown a single cutoff". That diagnosis
 * was wrong: the corpus had not grown at all, the documents had changed shape.
 *
 * An absolute margin no more transfers across corpora than a threshold transfers
 * across models (§9.9) — which is now literally true, since podcasts and movies
 * are two differently shaped corpora measured by the same code. A fraction of
 * the measured gap does transfer, because it asks the question that actually
 * matters — is the threshold centred in the space available — rather than
 * comparing a distance to a number remembered from a different distribution.
 */
const MARGIN_FRACTION = 0.25;

/**
 * A quarter of a vanishing gap is still vanishing, so the relative test needs an
 * absolute floor under it. Below this the two distributions sit close enough
 * that no single cutoff is trustworthy however well centred it is, and the
 * corpus genuinely has outgrown one global threshold.
 */
const MIN_GAP = 0.05;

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

/** Measures one corpus and reports it. Returns nothing; pushes to `failures`. */
async function evaluateCorpus(corpus) {
  const { positives, negatives } = LABELLED[corpus.key];

  const { data: rows, error: readError } = await supabase
    .from(corpus.table)
    .select('id, content, metadata')
    .order('id');

  if (readError) throw readError;

  console.log(`\n${'='.repeat(70)}\n${corpus.key.toUpperCase()}  (${corpus.table})\n${'='.repeat(70)}`);

  if (!rows.length) {
    failures.push(`${corpus.key}: no documents stored — run \`npm run ingest\``);
    console.log('  empty.');
    return;
  }

  const wrongModel = rows.filter((row) => row.metadata?.model !== MODEL);
  if (wrongModel.length) {
    failures.push(
      `${corpus.key}: ${wrongModel.length} row(s) embedded by another model — run \`npm run ingest\``
    );
    return;
  }

  // Every stored document needs at least one query aimed at it, or the labelled
  // set quietly falls behind the corpus and the floor stops meaning anything.
  // This is what forces the two to be maintained together.
  const unclaimed = rows.filter((row) => !positives.some(([, want]) => row.content.includes(want)));
  for (const row of unclaimed) {
    failures.push(
      `${corpus.key}: no eval query covers document ${row.id}: "${row.content.split('\n')[0].slice(0, 55)}"`
    );
  }

  const queries = [...positives.map(([query]) => query), ...negatives];
  const response = await openai.embeddings.create({ model: MODEL, input: queries });

  // Pair by index rather than trusting response order, as ingest.js does.
  const vectors = [];
  for (const item of response.data) vectors[item.index] = item.embedding;

  // threshold -1 returns the whole ranking, so the raw distribution is visible
  // rather than whatever the current cutoff already lets through.
  const rank = async (embedding) => {
    const { data, error } = await supabase.rpc(corpus.fn, {
      query_embedding: embedding,
      match_threshold: -1,
      match_count: 200,
    });
    if (error) throw error;
    return data;
  };

  // Both ends are measured before anything is judged, because the margin is a
  // fraction of the gap between them and does not exist until both are known.
  let floor = { similarity: Infinity };
  let ceiling = { similarity: -Infinity };
  let topRanked = 0;

  const positiveRows = [];
  for (const [i, [query, want]] of positives.entries()) {
    const ranked = await rank(vectors[i]);
    const matches = ranked.filter((row) => row.content.includes(want));

    if (matches.length !== 1) {
      failures.push(
        `${corpus.key}: "${want}" matches ${matches.length} documents — make the label unambiguous`
      );
      continue;
    }

    const [hit] = matches;
    const position = ranked.indexOf(hit) + 1;
    if (position === 1) topRanked++;
    if (hit.similarity < floor.similarity) floor = { ...hit, query };

    positiveRows.push({ query, similarity: hit.similarity, position });
  }

  const negativeRows = [];
  for (const [i, query] of negatives.entries()) {
    const [top] = await rank(vectors[positives.length + i]);
    if (top.similarity > ceiling.similarity) ceiling = { ...top, query };

    negativeRows.push({ query, similarity: top.similarity, content: top.content });
  }

  const gap = floor.similarity - ceiling.similarity;
  const midpoint = (floor.similarity + ceiling.similarity) / 2;
  const margin = gap * MARGIN_FRACTION;
  const threshold = corpus.threshold;

  console.log('\nPOSITIVES — score of the intended document\n');
  for (const row of positiveRows) {
    const near = threshold !== null && row.similarity < threshold + margin;
    console.log(
      `  ${row.similarity.toFixed(4)}  #${row.position}  ${row.query}${near ? ' <-- near threshold' : ''}`
    );
  }

  console.log('\nNEGATIVES — best score anything in the corpus reaches\n');
  for (const row of negativeRows) {
    const near = threshold !== null && row.similarity > threshold - margin;
    console.log(`  ${row.similarity.toFixed(4)}      ${row.query}${near ? ' <-- near threshold' : ''}`);
    console.log(`               -> ${row.content.split('\n')[0].slice(0, 58)}`);
  }

  if (gap < MIN_GAP) {
    failures.push(
      `${corpus.key}: gap ${gap.toFixed(4)} is under ${MIN_GAP} — real and unrelated matches ` +
        `score too closely for any single cutoff to separate them`
    );
  } else if (threshold === null) {
    // Not an error in the corpus — an unmeasured setting. The number to use is
    // right there, which is the whole point of failing rather than defaulting.
    failures.push(
      `${corpus.key}: threshold is not set. Measured floor ${floor.similarity.toFixed(4)}, ` +
        `ceiling ${ceiling.similarity.toFixed(4)} — put ${midpoint.toFixed(2)} in corpora.js`
    );
  } else {
    if (floor.similarity < threshold + margin) {
      failures.push(
        `${corpus.key}: floor ${floor.similarity.toFixed(4)} ("${floor.query}") leaves under ` +
          `${margin.toFixed(4)} headroom above threshold ${threshold} — real matches are close ` +
          `to being silently dropped`
      );
    }
    if (ceiling.similarity > threshold - margin) {
      failures.push(
        `${corpus.key}: ceiling ${ceiling.similarity.toFixed(4)} ("${ceiling.query}") is within ` +
          `${margin.toFixed(4)} of threshold ${threshold} — unrelated queries are close to ` +
          `returning results`
      );
    }
  }

  console.log(`\ndocuments  ${rows.length}`);
  console.log(`queries    ${positives.length} positive / ${negatives.length} negative`);
  console.log(`floor      ${floor.similarity.toFixed(4)}  "${floor.query}"`);
  console.log(`ceiling    ${ceiling.similarity.toFixed(4)}  "${ceiling.query}"`);
  console.log(`gap        ${gap.toFixed(4)}`);
  console.log(`margin     ${margin.toFixed(4)}  (${MARGIN_FRACTION} of the gap, required at each end)`);
  console.log(
    `threshold  ${threshold === null ? 'UNSET' : threshold}  (best fit right now: ${midpoint.toFixed(4)})`
  );
  console.log(`rank@1     ${topRanked}/${positives.length}`);
}

/**
 * Exercises the real route() from router.js, not a copy. Every mismatch is a
 * failure: unlike a threshold there is no margin to be centred in, and a router
 * that sends a podcast question to the film library produces an answer that is
 * fluent, grounded, and about the wrong thing.
 */
async function evaluateRouter() {
  console.log(`\n${'='.repeat(70)}\nROUTER\n${'='.repeat(70)}\n`);

  let correct = 0;

  for (const [turns, expected] of ROUTES) {
    // Stored as bare strings alternating user/assistant, which is what the
    // conversation looks like by the time index.js hands it to ask().
    const conversation = turns.map((content, index) => ({
      role: index % 2 === 0 ? 'user' : 'assistant',
      content,
    }));

    const actual = await route(openai, conversation);
    const ok = actual === expected;
    if (ok) correct++;
    else failures.push(`router: "${turns.at(-1)}" routed to ${actual}, expected ${expected}`);

    const shown = turns.length > 1 ? `[${turns.length} turns] ${turns.at(-1)}` : turns[0];
    console.log(`  ${ok ? 'ok  ' : 'FAIL'}  ${actual.padEnd(9)} ${shown}`);
  }

  console.log(`\naccuracy   ${correct}/${ROUTES.length}`);
}

/**
 * Exercises the real keepRelevant() from relevance.js against rows that really
 * did clear the threshold, so the gate is measured on the input it actually
 * sees rather than on a hand-built fixture.
 */
async function evaluateGrounding() {
  console.log(`\n${'='.repeat(70)}\nGROUNDING — what survives the relevance gate\n${'='.repeat(70)}\n`);

  let correct = 0;

  for (const [query, key, expected] of GROUNDING) {
    const corpus = CORPORA[key];

    const embedding = await openai.embeddings.create({ model: MODEL, input: query });
    const { data: retrieved, error } = await supabase.rpc(corpus.fn, {
      query_embedding: embedding.data[0].embedding,
      match_threshold: corpus.threshold,
      match_count: 5,
    });
    if (error) throw error;

    const kept = await keepRelevant(openai, query, retrieved, corpus);
    const actual = kept.length ? 'keep' : 'none';
    const ok = actual === expected;
    if (ok) correct++;
    else {
      failures.push(
        expected === 'none'
          ? `grounding: "${query}" (${key}) reached the answerer with ` +
            `${kept.length} row(s) — nothing in the corpus is about it`
          : `grounding: "${query}" (${key}) was cleared out entirely — the gate ` +
            `is dropping real matches`
      );
    }

    // A 'none' case that retrieved nothing passes without testing anything: the
    // threshold caught it before the gate was reached. Worth seeing, because it
    // means that row of the table is currently vacuous.
    const vacuous = expected === 'none' && retrieved.length === 0 ? '  (threshold caught it first)' : '';

    console.log(
      `  ${ok ? 'ok  ' : 'FAIL'}  ${key.padEnd(9)} ${String(retrieved.length).padStart(2)} retrieved ` +
        `-> ${String(kept.length).padStart(2)} kept   want=${expected.padEnd(4)} "${query}"${vacuous}`
    );
  }

  console.log(`\naccuracy   ${correct}/${GROUNDING.length}`);
}

/**
 * Exercises the real condense() from condense.js.
 *
 * Filters fixed replies exactly as rag.js does, so a case can include one in its
 * turns and still measure what the app would actually send.
 */
async function evaluateCondensing() {
  console.log(`\n${'='.repeat(70)}\nCONDENSING — what actually gets embedded\n${'='.repeat(70)}\n`);

  let correct = 0;

  for (const { label, corpus: key, turns, require = [], forbid = [] } of CONDENSING) {
    const conversation = turns.map((content, index) => ({
      role: index % 2 === 0 ? 'user' : 'assistant',
      content,
    }));

    const meaningful = conversation.filter(
      (message) => message.role === 'user' || !isFixedReply(message.content)
    );

    const query = await condense(openai, meaningful, CORPORA[key]);
    const lower = query.toLowerCase();

    const missing = require.filter((word) => !lower.includes(word));
    const present = forbid.filter((word) => lower.includes(word));
    const ok = !missing.length && !present.length;
    if (ok) correct++;

    if (missing.length) {
      failures.push(`condensing (${label}): ${JSON.stringify(query)} is missing ${missing.join(', ')}`);
    }
    if (present.length) {
      failures.push(`condensing (${label}): ${JSON.stringify(query)} still contains ${present.join(', ')}`);
    }

    console.log(`  ${ok ? 'ok  ' : 'FAIL'}  ${label}`);
    console.log(`        ${JSON.stringify(query)}`);
  }

  console.log(`\naccuracy   ${correct}/${CONDENSING.length}`);
}

async function main() {
  for (const key of CORPUS_KEYS) {
    await evaluateCorpus(CORPORA[key]);
  }

  await evaluateRouter();
  await evaluateCondensing();
  await evaluateGrounding();

  if (failures.length) {
    console.error(`\n${'='.repeat(70)}\nFAIL`);
    for (const failure of failures) console.error(`  - ${failure}`);
    process.exit(1);
  }

  console.log(
    '\nOK — thresholds sit clear of both ends, the router agrees with its labels, ' +
      'the condenser embeds what the user asked for, and the gate keeps real ' +
      'matches while clearing out absent subjects.'
  );
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
