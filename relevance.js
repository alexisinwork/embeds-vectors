/**
 * Drops retrieved rows that do not actually answer the query.
 *
 * Its own file for the same reason as router.js: eval.js must be able to call
 * the real thing rather than a copy, and rag.js is browser-only because it
 * imports config.js. Hence the injected `openai` client — the browser passes the
 * Vite-configured one, the eval passes a Node one.
 *
 * See relevanceSystem in chatModel.js for why a threshold cannot do this job.
 */
import { CHAT_MODEL, relevanceSystem } from './chatModel.js';

/**
 * Returns the subset of `matches` that genuinely answer `query`, preserving
 * retrieval order.
 *
 * **Fails open.** If the reply cannot be parsed, every match is kept. The
 * alternative — dropping everything on a parse hiccup — turns a good answer into
 * "I don't have anything" and makes the app look broken for a reason no user can
 * see. Failing open degrades to the previous behaviour, where the answerer's own
 * grounding rules are still in force as a second layer, so a parse failure costs
 * precision rather than correctness.
 */
export async function keepRelevant(openai, query, matches, corpus) {
  if (!matches.length) return matches;

  const numbered = matches
    .map((match, index) => `${index + 1}. ${match.content}`)
    .join('\n\n');

  const response = await openai.chat.completions.create({
    model: CHAT_MODEL,
    // A judgement that varied between identical inputs would make this the
    // hardest stage in the pipeline to debug.
    temperature: 0,
    // Enough for "1, 2, 3, 4, 5" and no more. A model writing prose here has
    // ignored the instruction, and truncating it lands on the fail-open path.
    max_tokens: 16,
    messages: [
      { role: 'system', content: relevanceSystem(corpus) },
      { role: 'user', content: `Query: ${query}\n\nRecords:\n${numbered}\n\nKeep:` },
    ],
  });

  const raw = response.choices[0].message.content?.trim().toLowerCase() ?? '';

  if (raw === 'none') return [];

  const kept = raw
    .split(/[^0-9]+/)
    .filter(Boolean)
    .map((digits) => Number(digits) - 1)
    .filter((index) => index >= 0 && index < matches.length);

  // Nothing usable came back, and it was not an explicit "none". Fail open.
  if (!kept.length) return matches;

  const unique = [...new Set(kept)].sort((a, b) => a - b);
  return unique.map((index) => matches[index]);
}
