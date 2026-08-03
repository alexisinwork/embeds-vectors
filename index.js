import { ask } from './rag.js';

const form = document.getElementById('chat-form');
const input = document.getElementById('message');
const button = form.querySelector('button');
const transcript = document.getElementById('transcript');

/**
 * The conversation, stored in the shape the OpenAI API already takes, so it can
 * be passed to ask() without translation. This array is the single source of
 * truth: render() derives the DOM from it rather than appending as it goes,
 * which keeps what is on screen from drifting out of step with what the model
 * is being sent.
 */
const conversation = [];

let busy = false;

/**
 * textContent, not innerHTML. That mattered when rows came from our own corpus;
 * it matters more now that the text is model output shaped by user input.
 */
function messageNode(className, text) {
  const item = document.createElement('li');
  item.className = className;
  item.textContent = text;
  return item;
}

/** `transient` is the pending or error bubble — shown, but never part of the conversation. */
function render(transient) {
  const nodes = conversation.map((message) => messageNode(message.role, message.content));
  if (transient) nodes.push(transient);

  transcript.replaceChildren(...nodes);
  transcript.scrollTop = transcript.scrollHeight;
}

function setBusy(value) {
  busy = value;
  input.disabled = value;
  button.disabled = value;
  if (!value) input.focus();
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();

  const message = input.value.trim();
  if (!message || busy) return;

  conversation.push({ role: 'user', content: message });
  input.value = '';
  setBusy(true);
  render(messageNode('assistant pending', 'Thinking…'));

  try {
    const { reply } = await ask(conversation);
    conversation.push({ role: 'assistant', content: reply });
    render();
  } catch (error) {
    console.error(error);
    // The user's message stays in the conversation. The turn failed, but the
    // context it added is still valid, so a retry continues rather than
    // restarts. The error bubble is transient and disappears on the next render.
    render(messageNode('assistant error', error.message));
  } finally {
    setBusy(false);
  }
});
