/**
 * Picks which corpus a conversation turn belongs to, or says it cannot tell.
 *
 * Its own file, separate from rag.js, for one reason: eval.js has to be able to
 * measure it. rag.js imports config.js and supabaseClient.js, both of which read
 * import.meta.env and therefore only load under Vite. A router living there
 * would be unreachable from Node, and the only way to test it would be a second
 * copy in eval.js — a copy that would pass its own tests while the real router
 * drifted away from it. The one component with no measurement is exactly the one
 * that should not be duplicated.
 *
 * Hence the injected client: the caller supplies `openai`, so the browser passes
 * the Vite-configured one and eval.js passes a Node one, and both exercise the
 * same function.
 */
import { CHAT_MODEL, ROUTER_SYSTEM, HISTORY_LIMIT, transcript } from './chatModel.js';
import { CORPUS_KEYS } from './corpora.js';

/** What route() returns when it cannot tell. Not a corpus key. */
export const UNCLEAR = 'unclear';

/**
 * Returns a corpus key, or UNCLEAR.
 *
 * Anything that is not a known corpus key becomes UNCLEAR, which makes every way
 * this call can misbehave — a refusal, an answer instead of a label, a truncated
 * word, a hallucinated third library — land on the branch that asks the user
 * rather than the branch that silently searches the wrong corpus. A failure that
 * costs a question is strictly better than one that returns confident answers
 * from the wrong library.
 */
export async function route(openai, conversation) {
  const history = conversation.slice(-HISTORY_LIMIT);

  /*
   * Turn one is framed as a lone message, not as a "Conversation".
   *
   * This is not cosmetic. ROUTER_SYSTEM tells the model to stay with the
   * library the recent turns were about, and presenting a single message under
   * a "Conversation:" heading invites it to apply that rule to history it does
   * not have. Asked to explain itself on "who hosts the one about glaciers", it
   * answered: "the user's question about a host indicates podcasts, but since
   * the previous turn was about movies, I will stay with that library" — on a
   * one-message conversation with no previous turn at all. It invented the
   * history the framing implied, then deferred to it over the evidence in front
   * of it.
   *
   * rag.js special-cases turn one for the condenser for a related reason: there
   * is nothing to resolve against. Here there is nothing to continue from.
   */
  const content =
    history.length === 1
      ? `Message: ${history[0].content}\n\nLibrary:`
      : `Conversation:\n${transcript(history)}\n\nLibrary:`;

  const response = await openai.chat.completions.create({
    model: CHAT_MODEL,
    // Mechanical classification: a label that varied between identical
    // conversations would make routing bugs unreproducible.
    temperature: 0,
    // The answer is one word. Anything longer is the model ignoring the
    // instruction, and truncation turns that into UNCLEAR rather than into a
    // paragraph that happens to begin with a corpus name.
    max_tokens: 4,
    messages: [
      { role: 'system', content: ROUTER_SYSTEM },
      { role: 'user', content },
    ],
  });

  const label = response.choices[0].message.content?.trim().toLowerCase().replace(/[^a-z]/g, '');

  return CORPUS_KEYS.includes(label) ? label : UNCLEAR;
}
