import { createClient } from '@supabase/supabase-js';

const url = import.meta.env.VITE_SUPABASE_URL;
const publishableKey = import.meta.env.VITE_SUPABASE_PUBLISHABLE_KEY;

/** Ensure the Supabase config is available */
if (!url || !publishableKey) {
  throw new Error(
    'VITE_SUPABASE_URL / VITE_SUPABASE_PUBLISHABLE_KEY are missing. Copy .env.example to .env.'
  );
}

/**
 * Browser client. Read-only in practice: RLS on `documents` grants anon a
 * SELECT policy and nothing else, so inserts from here are rejected.
 * Seeding goes through ingest.js.
 */
export default createClient(url, publishableKey);
