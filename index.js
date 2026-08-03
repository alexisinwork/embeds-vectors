import openai from './config.js';
import supabase from './supabaseClient.js';
import { MODEL, MATCH_THRESHOLD } from './embeddingModel.js';

const form = document.getElementById('search-form');
const input = document.getElementById('query');
const results = document.getElementById('results');

/** Embed the query, then let Postgres do the nearest-neighbour search. */
async function search(query) {
  // Same MODEL the corpus was embedded with — see embeddingModel.js.
  const embeddingResponse = await openai.embeddings.create({
    model: MODEL,
    input: query,
  });

  const { data, error } = await supabase.rpc('match_documents', {
    query_embedding: embeddingResponse.data[0].embedding,
    match_threshold: MATCH_THRESHOLD,
    match_count: 5,
  });

  if (error) throw error;
  return data;
}

/** textContent, not innerHTML — row content is data, never markup. */
function setMessage(text, className) {
  const item = document.createElement('li');
  item.className = className;
  item.textContent = text;
  results.replaceChildren(item);
}

function render(matches) {
  if (!matches.length) {
    setMessage('No matches above the similarity threshold.', 'empty');
    return;
  }

  results.replaceChildren(
    ...matches.map((match) => {
      const item = document.createElement('li');
      item.textContent = match.content;
      return item;
    })
  );
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();

  const query = input.value.trim();
  if (!query) return;

  setMessage('Searching…', 'empty');

  try {
    render(await search(query));
  } catch (error) {
    console.error(error);
    setMessage(error.message, 'error');
  }
});
