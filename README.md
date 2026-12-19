# zad-ai-proxy

Small read-only proxy for the Zad app's AI assistant.

`POST /ai/suggest` with `Authorization: Bearer <supabase access token>` and a JSON body
`{"text": "..."}` returns ordered task suggestions. It verifies the token against
Supabase Auth, calls Gemini, and returns data only. It never writes to the database.

Environment variables:

- `SUPABASE_URL` — project URL
- `SUPABASE_ANON_KEY` — anon key
- `GEMINI_API_KEY` — Google AI Studio key
- `GEMINI_MODEL` — optional, defaults to `gemini-2.5-flash-lite`

Free Render web service: sleeps after 15 minutes idle and takes about a minute to wake.
