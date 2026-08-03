/**
 * Retrieval-augmented generation: conversation in, grounded answer out.
 *
 * No DOM here. index.js owns the transcript and the rendering; this file owns
 * the API calls and the order they happen in. Keeping the split means the
 * pipeline can be reasoned about without reading any rendering code, and the
 * rendering can change without touching a prompt.
 *
 * The pipeline, with two corpora, is:
 *
 *   route → unclear ────────────────────────────► CLARIFY_REPLY
 *         → podcasts | movies → condense → retrieve → answer
 *                                              └─ nothing found → noMatchReply
 *
 * Two of the three exits never reach the answerer. Both are deliberate: a model
 * asked to respond with no grounding writes something fluent and invented, and
 * that output is indistinguishable from a real answer. Short-circuiting keeps a
 * routing failure looking like a routing failure and a retrieval failure looking
 * like a retrieval failure.
 *
 * Browser-only — it imports config.js and supabaseClient.js, both of which read
 * import.meta.env. That is also why eval.js builds its own Node clients instead
 * of importing from here.
 */
import openai from './config.js';
import supabase from './supabaseClient.js';
import { MODEL } from './embeddingModel.js';
import { CORPORA, requireThreshold } from './corpora.js';
import { route, UNCLEAR } from './router.js';
import { keepRelevant } from './relevance.js';
import {
  CHAT_MODEL,
  CLARIFY_REPLY,
  condenserSystem,
  answererSystem,
  noMatchReply,
  stripStopWords,
  isFixedReply,
  transcript,
  HISTORY_LIMIT,
} from './chatModel.js';

const MATCH_COUNT = 5;

/**
 * Longest thing accepted as a "query". A rewrite that overruns this is not a
 * query, it is an answer or an echo, and embedding it would search with text
 * the model wrote rather than text the user asked for. Fifteen words is the
 * instruction; this is the backstop for when the instruction does not hold,
 * because a prompt rule is a tendency and a length check is a guarantee.
 */
const MAX_QUERY_CHARS = 200;

/**
 * Collapse the conversation into one standalone query. See condenserSystem for
 * why this step exists at all.
 */
async function condense(conversation, corpus) {
  const latest = conversation.at(-1);

  // Turn one has no history to resolve against, so the message is already
  // standalone and the call would spend a round trip returning its own input.
  // This is the common case, which makes it worth special-casing. It still goes
  // through the stop-word strip: the user's own "a film about ..." inflates
  // scores exactly as much on turn one as on turn six.
  if (conversation.length === 1) return stripStopWords(latest.content, corpus);

  const response = await openai.chat.completions.create({
    model: CHAT_MODEL,
    // Temperature 0: this is a mechanical rewrite, and a query that varies
    // between identical conversations would make retrieval bugs unreproducible.
    temperature: 0,
    messages: [
      { role: 'system', content: condenserSystem(corpus) },
      {
        role: 'user',
        content: `Conversation so far:\n${transcript(
          conversation.slice(-HISTORY_LIMIT, -1)
        )}\n\nLatest message: ${latest.content}\n\nSearch query:`,
      },
    ],
  });

  const query = response.choices[0].message.content?.trim();

  // Fall back to the raw message rather than embedding an empty string (which
  // would rank the whole corpus by nothing in particular) or a runaway rewrite.
  if (!query || query.length > MAX_QUERY_CHARS) return stripStopWords(latest.content, corpus);
  return stripStopWords(query, corpus);
}

/** Embed the query, then let Postgres do the nearest-neighbour search. */
async function retrieve(query, corpus) {
  // Same MODEL every corpus was embedded with — see embeddingModel.js.
  const embeddingResponse = await openai.embeddings.create({
    model: MODEL,
    input: query,
  });

  const { data, error } = await supabase.rpc(corpus.fn, {
    query_embedding: embeddingResponse.data[0].embedding,
    // Throws rather than passing null, which SQL would treat as unknown and
    // silently match nothing. See requireThreshold in corpora.js.
    match_threshold: requireThreshold(corpus),
    match_count: MATCH_COUNT,
  });

  if (error) throw error;
  return data;
}

/**
 * Numbered so the answerer can refer to entries internally, and labelled as a
 * relevance-selected subset rather than the whole library. An earlier version
 * called it "the complete library excerpt", which reads as "this is everything
 * there is" and licensed exactly one bad answer: asked for the highest-rated
 * episode, the model named the best of these five as the best of the ten. See
 * answererSystem for the full argument.
 */
function contextBlock(matches, corpus) {
  return [
    `CONTEXT — ${matches.length} ${corpus.noun}(s) retrieved for this turn, ranked by relevance.`,
    `This is a subset of the ${corpus.label}, not all of it.`,
    ...matches.map((match, index) => `${index + 1}. ${match.content}`),
  ].join('\n');
}

/**
 * One conversational turn. Takes the transcript ending in the user's message,
 * returns the reply plus what it was grounded in.
 *
 * `domain`, `query`, `retrieved` and `matches` come back for observability: they
 * are what you look at when an answer is wrong, to tell "routed to the wrong
 * library" from "retrieval found the wrong rows" from "the gate threw away good
 * rows" from "everything was fine and the model misread it" — four failures with
 * nothing in common except how they look on screen. `retrieved` is what cleared
 * the threshold and `matches` is what survived the relevance gate; the two
 * differing is the gate doing its job.
 */
export async function ask(conversation) {
  // The router and condenser resolve the latest message against earlier turns,
  // and the app's own fixed replies carry nothing to resolve against — see
  // isFixedReply for the query a no-match message once produced. The answerer
  // below still sees the unfiltered transcript, so a refusal stays part of the
  // conversation.
  const meaningful = conversation.filter(
    (message) => message.role === 'user' || !isFixedReply(message.content)
  );

  const domain = await route(openai, meaningful);

  // Nothing is embedded and nothing is searched on this branch. The question is
  // the whole answer.
  if (domain === UNCLEAR) {
    return { reply: CLARIFY_REPLY, domain, matches: [], query: null };
  }

  const corpus = CORPORA[domain];
  const query = await condense(meaningful, corpus);
  const retrieved = await retrieve(query, corpus);

  // Nothing cleared the threshold. Calling the model here would mean asking it
  // to ground an answer in an empty context, which is precisely the prompt that
  // produces a confident invention.
  if (!retrieved.length) {
    return { reply: noMatchReply(corpus), domain, retrieved, matches: retrieved, query };
  }

  // Clearing the threshold is not the same as being relevant. "elon musk"
  // outscores the worst true match against a corpus containing nothing about
  // him, and no cutoff separates those two facts — see relevanceSystem.
  const matches = await keepRelevant(openai, query, retrieved, corpus);

  // Same short-circuit, one stage later and for a different reason: rows were
  // found, none of them answer the question. Handing them to the answerer is
  // what produced "the collection has nothing on Elon Musk, however you might
  // enjoy...", because a model given documents will find a use for them.
  if (!matches.length) {
    return { reply: noMatchReply(corpus), domain, retrieved, matches, query };
  }

  const response = await openai.chat.completions.create({
    model: CHAT_MODEL,
    // Low but not zero: enough variation that repeated questions do not read as
    // canned, not enough to wander from the context.
    temperature: 0.3,
    messages: [
      { role: 'system', content: answererSystem(corpus) },
      ...conversation.slice(-HISTORY_LIMIT),
      // Last, not first. The context is per-turn and the freshest instruction
      // should be the one nearest the generation.
      { role: 'system', content: contextBlock(matches, corpus) },
    ],
  });

  return { reply: response.choices[0].message.content.trim(), domain, retrieved, matches, query };
}
