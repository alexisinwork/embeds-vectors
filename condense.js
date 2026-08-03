/**
 * Collapses a conversation into one standalone search query.
 *
 * Its own file for the same reason as router.js and relevance.js: eval.js must
 * be able to call the real thing. That mattered more here than anywhere else —
 * this step sits inside the retrieval path and was for a long time the only
 * stage with nothing measuring it, and it produced three separate user-visible
 * bugs in a row:
 *
 *   1. It answered the question instead of rewriting it, so the query was built
 *      from the assistant's own previous output.
 *   2. It kept the user's "a film about ...", inflating every score by more than
 *      the whole floor-to-ceiling gap (fixed in code by stripStopWords).
 *   3. It welded a named person into every later query — "AI?" became "Jeff
 *      Bezos AI" — so once someone was mentioned the conversation could not get
 *      away from them, and the relevance gate refused everything after.
 *
 * Each was found by hand, in the app, by a user. That is the argument for the
 * CONDENSING section in eval.js.
 *
 * See condenserSystem in chatModel.js for what the prompt is trying to do.
 */
import { CHAT_MODEL, condenserSystem, stripStopWords, transcript, HISTORY_LIMIT } from './chatModel.js';

/**
 * Longest thing accepted as a "query". A rewrite that overruns this is not a
 * query, it is an answer or an echo, and embedding it would search with text the
 * model wrote rather than text the user asked for. Fifteen words is the
 * instruction; this is the backstop for when the instruction does not hold,
 * because a prompt rule is a tendency and a length check is a guarantee.
 */
export const MAX_QUERY_CHARS = 200;

export async function condense(openai, conversation, corpus) {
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
