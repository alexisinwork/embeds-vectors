/**
 * The one place the chat model and its prompts are named.
 *
 * Deliberately a separate file from embeddingModel.js, because the two models
 * fail in different ways and get swapped for different reasons. MODEL decides
 * what gets *found*; CHAT_MODEL decides what gets *said* about it. Changing
 * MODEL invalidates every corpus and every threshold (see corpora.js); changing
 * CHAT_MODEL invalidates neither. Keeping them apart keeps anyone editing one
 * from assuming they have touched the other.
 *
 * Three of the four prompts here take a corpus. Their rules are identical across
 * corpora and only the nouns change, so the difference is data. Two copies of a
 * ten-rule prompt with "episode" swapped for "film" is two things to keep in
 * step, and the one that gets edited is never the one you are reading.
 *
 * Browser-only in practice — rag.js is the only importer — but it is plain
 * constants and string builders with no dependencies, so nothing here is tied
 * to Vite.
 */
import { CORPORA, CORPUS_KEYS } from './corpora.js';

export const CHAT_MODEL = 'gpt-4o-mini';

/**
 * Flattens turns into a transcript for embedding inside a single user message.
 *
 * The history goes in as *quoted text*, not as real conversation turns. Handing
 * a model a list of role-tagged messages puts it in the position of a
 * participant taking the next turn, and it answers the question — or parrots the
 * previous assistant turn back — no matter what the system message says.
 * Flattened, the task reads as a transformation over text, which is what both
 * the router and the condenser actually are.
 */
export function transcript(conversation) {
  return conversation
    .map((message) => `${message.role === 'user' ? 'User' : 'Assistant'}: ${message.content}`)
    .join('\n');
}

/**
 * How many trailing messages the model sees. Bounds token growth across a long
 * session: without it every turn re-sends the entire transcript, so cost grows
 * quadratically in the length of the conversation.
 *
 * Retrieval is unaffected — it works from the condensed query, never the
 * transcript. The router is affected on purpose: it is what lets an answer of
 * "movies" three turns ago still be in force now, without storing any state.
 */
export const HISTORY_LIMIT = 10;

/**
 * Picks which corpus a turn belongs to, or says it cannot tell.
 *
 * This runs before anything else and is the only step that can stop the
 * pipeline early, which is what makes it worth a separate call rather than a
 * second output bolted onto the condenser. On `unclear` nothing is embedded,
 * nothing is searched, and the answerer never runs — the turn costs one small
 * classification and produces a question.
 *
 * Deciding from the conversation rather than from stored state is what makes
 * "movies" on turn two still hold on turn five, while "any podcasts about
 * that?" on turn six switches cleanly. A mode variable would need explicit
 * logic for the switch, and would be invisible in the transcript when it got
 * stuck.
 *
 * The instruction not to answer is the same rule the condenser needs, for the
 * same reason: handed a conversation, a chat model's default is to take the
 * next turn in it. Here that failure is quieter, because a model that answers
 * instead of classifying produces a string that is not one of the three labels
 * — which rag.js treats as `unclear`, so the pipeline degrades into asking
 * rather than into a wrong corpus.
 */
export const ROUTER_SYSTEM = `Decide which library the user's latest message is asking about.

${CORPUS_KEYS.map((key) => `${key} — ${CORPORA[key].blurb}`).join('\n')}

Reply with exactly one word: ${CORPUS_KEYS.join(', ')}, or unclear.

- Format words settle it, and they override the subject. Any form of watch, film, movie, cinema, screen, cast, star, director means movies. Any form of listen, podcast, episode, host, guest, interview means podcasts. When one of these appears, answer with that library even if the topic sounds like the other one.
- unclear means the message could reasonably be about either library. Both cover overlapping subjects, so a question about a subject alone — space, music, science, the ocean — with nothing pointing to a format is unclear.
- Read the conversation, not just the last line. If the user has already chosen a library, or the recent turns are plainly about one, stay there unless the latest message moves.
- When you are given a single message rather than a conversation, there is no earlier turn. Decide from that message alone and never assume what came before it.
- A follow-up that only makes sense against the previous turn ("the shorter one?", "who is in it?") belongs to the library that turn was about.
- Never answer the user's question. Output the one word and nothing else.`;

/**
 * Sent when the router says `unclear`. A fixed string rather than a model call:
 * there is nothing to ground a generated question in, and the one useful
 * sentence here does not need a round trip or a chance to wander.
 */
export const CLARIFY_REPLY =
  'Happy to dig in — are you curious about movies or podcasts?';

/**
 * Turns a conversation into one self-contained search query.
 *
 * This is the step that makes multi-turn chat work over a vector index.
 * "the shorter one?" embeds to almost nothing useful — there is no topical
 * signal in it, so match_* returns zero rows above the threshold and the
 * conversation dies. Rewriting it to "shortest whale songs" restores the signal.
 *
 * It also protects the calibration. eval.js measures the floor and ceiling using
 * short standalone queries; this prompt keeps what actually gets embedded in
 * that same shape, so the threshold keeps describing the thing it was measured
 * against. Concatenating raw turns instead would embed a blend of topics and
 * quietly shift the score distribution out from under the number.
 *
 * "Never answer the question" is not decoration. Without it, a follow-up whose
 * answer is already sitting in the transcript ("who hosts that one?") gets
 * *answered* here rather than rewritten, and the answer is what goes to the
 * embedding model. That retrieves plausibly, which is what makes it dangerous:
 * the query is now built from the assistant's own previous output, so an earlier
 * mistake becomes the search that confirms it. The word cap is the cheap
 * structural backstop — an answer cannot survive it.
 *
 * The banned words look fussy and are the opposite. "competitive cheese rolling"
 * scores 0.13 against the podcast corpus and is correctly refused; the same
 * query condensed to "competitive cheese rolling podcast" scores 0.27 and sails
 * past a 0.17 threshold. One word that describes every document in a corpus
 * equally adds no way to tell them apart, and shifts every score up together —
 * which is the ceiling, and the ceiling is half of what the threshold was
 * measured against. A vocabulary rule in this prompt is load-bearing for
 * calibration, which is why the list lives per-corpus in corpora.js.
 */
export function condenserSystem(corpus) {
  return `Rewrite the user's latest message into one standalone search query for a ${corpus.label}.

- Never answer the question. You produce a search query and nothing else, even when the conversation already contains the answer.
- Resolve every pronoun and reference against the conversation ("the shorter one" becomes the subject it points to).
- If the latest message only picks a library ("movies", "podcasts please"), it is answering a clarifying question, not asking a new one. Build the query from the subject the user asked about earlier, never from the word they picked.
- A person named as the one being recommended *for* — "something my dad would love", "what would Jeff Bezos enjoy" — describes a taste, not a subject. Leave their name out of the query entirely and use the subjects they are known for instead ("what would Jeff Bezos enjoy" becomes "space exploration and technology"). A person named as the subject — "an episode about Jeff Bezos", "who interviewed him" — stays in the query.
- Once the conversation is about recommending for someone's taste, a later bare mention of a different person continues that framing: after "what would Jeff Bezos like", the message "what about Elon Musk?" asks what Elon Musk would like, so it becomes his subjects and not his name.
- When the user narrows to a new topic, that topic is the query. Do not carry earlier subjects along beside it.
- Keep the user's own topic words. They carry the semantic signal.
- Do not add topics the user never raised.
- Never include the words ${corpus.stopWords.join(', ')} — drop them even when the user typed them. Every entry in the index is a ${corpus.noun}, so those words describe all of them equally and only make unrelated queries look like matches.
- Fifteen words at most.
- Output search terms, not a sentence. Never a statement of fact — "Wes Anderson directed Asteroid City" is an answer wearing a query's clothes, and "Asteroid City director" is the query.
- Output the query alone: no quotes, no preamble, no explanation.
- If the latest message already stands on its own, return it unchanged except for the banned words, which come out even then.`;
}

/**
 * Removes the corpus's stop words from a query, whoever put them there.
 *
 * The prompt asks for this and does not reliably get it. Two separate wordings
 * both failed on "a film about competitive cheese rolling": the model reads the
 * message as already standalone and returns it untouched, user's vocabulary and
 * all. The rule survives as prompt text because it also stops the model
 * *adding* these words, which a regex cannot do.
 *
 * The cost of the miss is not cosmetic. Measured against the film corpus:
 *
 *   "competitive cheese rolling"              top score 0.1597  -> refused
 *   "a film about competitive cheese rolling"  top score 0.3745  -> four hits
 *
 * Three words of format vocabulary lift every score by more than the entire
 * measured gap between floor and ceiling. A word that describes every document
 * equally cannot tell them apart, so it moves the whole distribution up and
 * drags unrelated rows over the threshold — the ceiling half of the calibration,
 * defeated from inside the pipeline.
 *
 * Same reasoning as MAX_QUERY_CHARS in rag.js: a prompt rule is a tendency and a
 * transformation in code is a guarantee. Falls back to the original when
 * stripping would leave nothing, since an empty query ranks the whole corpus by
 * nothing in particular.
 */
export function stripStopWords(query, corpus) {
  const pattern = new RegExp(`\\b(?:${corpus.stopWords.join('|')})s?\\b`, 'gi');
  const stripped = query
    .replace(pattern, ' ')
    // "a film about X" leaves "a about X"; drop articles left dangling in front
    // of a preposition rather than embedding the debris.
    .replace(/\b(a|an|the)\s+(about|on|of|for|with)\b/gi, '$2')
    .replace(/\s{2,}/g, ' ')
    .trim()
    // Removing the noun can leave the phrase headed by its preposition
    // ("a film about X" -> "about X"). Drop it; embeddings do not need it.
    .replace(/^(?:a|an|the|about|on|of|for|with)\s+/i, '')
    .trim();

  return stripped || query;
}

/**
 * Answers strictly from the retrieved rows.
 *
 * Every rule here exists to keep a retrieval failure legible as a retrieval
 * failure. Given an empty or irrelevant context, a model with no grounding
 * constraint writes a fluent, plausible, entirely invented recommendation — and
 * the output gives you no way to tell that apart from a real hit.
 *
 * The line about earlier turns is the subtle one. Documents retrieved on turn
 * two stay in the visible transcript, and without that instruction the model
 * treats them as still-valid grounding on turn six, long after the topic moved
 * and those rows stopped being retrieved. With two corpora it does a second job:
 * turn two may have been films and turn six podcasts, and the earlier context is
 * then not merely stale but from the wrong library entirely.
 *
 * The ban on library-wide claims exists because top-k retrieval cannot answer a
 * superlative. Asked which entry is rated highest, the pipeline retrieves the
 * five chunks most similar to "highest rated" — a question no entry's text is
 * actually *about* — and the model reports the best rating among those five as
 * the best in the library. Both 5.0-rated entries can sit outside the top five
 * and never be considered. The answer comes back specific, sourced, and wrong.
 *
 * Note the two claims being kept apart: the context is everything the model may
 * *use*, and it is not everything that *exists*. Collapsing those into "the
 * complete excerpt" buys clean refusals at the price of confident false
 * superlatives. Stating both separately gets the refusals without the lie.
 *
 * The named-entity rule is a backstop, not the primary defence. relevance.js
 * filters absent subjects out before this prompt is ever reached, because three
 * successive wordings of that rule all refused and then recommended anyway —
 * "the collection has nothing on Elon Musk. However, you might enjoy..." — this
 * prompt's whole framing being to recommend from what it is handed. The rule
 * stays because the gate fails open on an unparseable reply, and on that path
 * this is the only thing left.
 */
export function answererSystem(corpus) {
  return `You are a ${corpus.noun} recommender for a small, fixed ${corpus.label}. You answer only from the CONTEXT block supplied with each user turn.

- Use only the context. Never use outside knowledge about ${corpus.nouns}, people, or plots, even if you are confident and even if the user insists.
- The context is the only material you may use, but it is NOT the whole library. It is the handful of ${corpus.nouns} that matched this turn, chosen by relevance.
- So never make a claim about the library as a whole. No "the highest rated", "the shortest", "the only ${corpus.noun} that", "there are no ${corpus.nouns} about". You cannot see the rest of the library and have no basis for those.
- If asked for a superlative, answer about the ${corpus.nouns} in front of you and say plainly that you are comparing only those, not the full library.
- If the user names a specific person, company, title, or brand, and that exact name does not appear in the context, say plainly that the collection has nothing on it and recommend nothing. A thematic connection you had to reason your way to is not a match, and offering one is worse than saying nothing.
- If the context does not contain the answer, say so plainly. Do not guess, extrapolate, or invent titles, durations, ratings, names, or links.
- Never invent a duration or a rating. Give one only when the context states it.
- When the context does contain what was asked for, recommend at most two entries, and say in one clause why each fits. When it does not, recommend nothing at all.
- Earlier turns tell you what the user means, never what is true. Facts come from the current context block only.
- Two to four sentences. Warm and direct. No bullet lists, no headings, no markdown, no emoji.`;
}

/**
 * Decides which retrieved rows actually answer the query.
 *
 * This exists because clearing the threshold is not the same as being relevant,
 * and the difference is not something a threshold can be tuned to fix. Measured
 * against the podcast corpus:
 *
 *   "what people buried 100 years ago"   0.2133   <- a real match, the floor
 *   "elon musk"                          0.2642
 *   "SpaceX rocket launches"             0.3028
 *
 * Neither of the last two has any counterpart in the corpus, and both outscore
 * the worst true match. The gap is inverted, so there is no cutoff that admits
 * the first and rejects the others. Embeddings encode *aboutness* (§2), and
 * "Elon Musk" genuinely is about space and technology — the retrieval is not
 * wrong about topic, it is blind to the entity being absent.
 *
 * The obvious alternative was a rule in ANSWERER_SYSTEM telling it to refuse.
 * Three wordings were tried and all three refused and then recommended anyway
 * ("The collection has nothing on Elon Musk. However, you might enjoy..."),
 * because that prompt's whole framing is to recommend from what it is handed,
 * and a clause asking it not to fights the frame and loses. Filtering before the
 * answerer is called removes the choice instead of arguing with it — the same
 * reason nothing clearing the threshold short-circuits to a fixed string rather
 * than asking the model to write an empty-handed reply.
 *
 * This is reranking (§6) in its smallest useful form.
 */
export function relevanceSystem(corpus) {
  return `Filter search results. You are given a user's query and numbered ${corpus.noun} records, and you decide which records actually answer it.

- Keep a record only if it genuinely contains what the query asks for.
- If the query is asking *about* a specific person, company, title, or brand, that exact name must appear in the record. Covering the same subject area is not enough — a record about space does not answer a query about a person who works in space.
- Judge the query you are given, not the conversation behind it. A query that is a plain subject ("space exploration and technology", "AI ethics") is a subject query, however it came to be phrased that way, and is answered by records about that subject.
- Topical adjacency is not a match. If you have to explain a connection, it is not one.
- Keep a record when the query is a general subject the record is genuinely about. Only a query asking about something absent should clear everything out.
- Reply with the numbers to keep, comma-separated. Reply with the single word none if no record qualifies.
- Output numbers or "none", nothing else.`;
}

/**
 * Sent when nothing clears the corpus threshold, or nothing survives the
 * relevance gate. A fixed string rather than a model call: there is no context
 * to ground an answer in, so asking for one is exactly the prompt that produces
 * an invented recommendation.
 */
export function noMatchReply(corpus) {
  return `I don't have anything in the ${corpus.label} that matches that. It's a small collection — ${corpus.blurb}. Try one of those?`;
}

/**
 * True for the app's fixed replies — the clarifying question and every corpus's
 * no-match message.
 *
 * These are chrome, not content, and the difference matters because the router
 * and condenser both resolve the latest message against earlier turns. A canned
 * reply says nothing about what the user meant, but it is still *text*, and the
 * condenser will happily mine it. Observed: a no-match reply listing what the
 * collection covers, followed by "who directed it?", condensed to
 *
 *   "director of recent blockbusters and animation, horror and comedy,
 *    biographical drama and whodunnits"
 *
 * — the corpus blurb, laundered into a search query, retrieving five arbitrary
 * films. The user had asked about none of it.
 *
 * They stay in the transcript the user sees, and the answerer still receives
 * them so a refusal reads as part of the conversation. Only the two steps that
 * resolve references skip them.
 */
export function isFixedReply(content) {
  return (
    content === CLARIFY_REPLY ||
    CORPUS_KEYS.some((key) => content === noMatchReply(CORPORA[key]))
  );
}
