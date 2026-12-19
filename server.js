'use strict';
/**
 * Zad AI proxy — read-only task suggestion service.
 * POST /ai/suggest  (Authorization: Bearer <supabase access token>)
 * Verifies the Supabase access token, asks Gemini for ordered task suggestions and,
 * if Gemini refuses or fails, falls back to Groq. It never writes to the database.
 */

const http = require('http');

const PORT = Number(process.env.PORT || 10000);
const SUPABASE_URL = (process.env.SUPABASE_URL || '').replace(/\/+$/, '');
const SUPABASE_KEY = process.env.SUPABASE_ANON_KEY || process.env.SUPABASE_PUBLISHABLE_KEY || '';
const GEMINI_API_KEY = process.env.GEMINI_API_KEY || '';
const GEMINI_MODEL = process.env.GEMINI_MODEL || 'gemini-3.5-flash-lite';
const GROQ_API_KEY = process.env.GROQ_API_KEY || '';
const GROQ_MODEL = process.env.GROQ_MODEL || 'llama-3.3-70b-versatile';
const MAX_TEXT_CHARS = 4000;
const MAX_BODY_BYTES = 64 * 1024;
const RATE_LIMIT_PER_HOUR = 30;
const PROVIDER_TIMEOUT_MS = 20000;

const RATE = new Map();

function json(res, status, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': Buffer.byteLength(body),
    'access-control-allow-origin': '*',
    'access-control-allow-headers': 'authorization, content-type, apikey',
    'access-control-allow-methods': 'POST, GET, OPTIONS',
    'cache-control': 'no-store',
  });
  res.end(body);
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on('data', (c) => {
      size += c.length;
      if (size > MAX_BODY_BYTES) {
        reject(Object.assign(new Error('payload_too_large'), { status: 413 }));
        req.destroy();
        return;
      }
      chunks.push(c);
    });
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}

async function verifySupabaseToken(token) {
  const r = await fetch(`${SUPABASE_URL}/auth/v1/user`, {
    method: 'GET',
    headers: { apikey: SUPABASE_KEY, authorization: `Bearer ${token}` },
  });
  if (!r.ok) return null;
  const user = await r.json().catch(() => null);
  if (!user || !user.id) return null;
  return user;
}

function rateLimited(userId) {
  const now = Date.now();
  const windowStart = now - 3600 * 1000;
  const hits = (RATE.get(userId) || []).filter((t) => t > windowStart);
  if (hits.length >= RATE_LIMIT_PER_HOUR) {
    RATE.set(userId, hits);
    return true;
  }
  hits.push(now);
  RATE.set(userId, hits);
  if (RATE.size > 5000) RATE.clear();
  return false;
}

const SYSTEM_INSTRUCTION = [
  'You are the task-suggestion engine inside the Zad app.',
  'The user writes freely; you turn that text into a short, ordered list of tasks.',
  'Rules:',
  '- Return only tasks that are stated or clearly implied by the user text. Never invent tasks, dates, people or details.',
  '- Write each title in the same language the user wrote in, short and actionable (max 80 characters).',
  '- priority must be high, medium or low. Keep the user\'s own ordering inside the same priority.',
  '- due: YYYY-MM-DD only when the user gave a day (relative days may be resolved against the current date given to you); otherwise an empty string.',
  '- note: optional extra detail from the user text, max 140 characters, else empty string.',
  '- Return at most 12 tasks. If the text contains no task at all, return an empty tasks array.',
  '- You never chat, never answer questions and never explain. Output is data only.',
  '- Answer with a single JSON object: {"tasks":[{"title":"...","priority":"high|medium|low","due":"YYYY-MM-DD or empty","note":"..."}]}',
].join('\n');

const RESPONSE_SCHEMA = {
  type: 'object',
  properties: {
    tasks: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          title: { type: 'string' },
          priority: { type: 'string', enum: ['high', 'medium', 'low'] },
          due: { type: 'string' },
          note: { type: 'string' },
        },
        required: ['title', 'priority'],
        propertyOrdering: ['title', 'priority', 'due', 'note'],
      },
    },
  },
  required: ['tasks'],
  propertyOrdering: ['tasks'],
};

function buildUserText(payload) {
  const today = new Date().toISOString().slice(0, 10);
  const parts = [`Today is ${today} (UTC).`, `User text:\n"""\n${payload.text}\n"""`];
  if (payload.timezone) parts.push(`User timezone: ${payload.timezone}`);
  if (payload.locale) parts.push(`User language hint: ${payload.locale}`);
  return parts.join('\n');
}

function cleanTasks(raw) {
  const tasks = Array.isArray(raw) ? raw : [];
  return tasks
    .filter((t) => t && typeof t.title === 'string' && t.title.trim())
    .slice(0, 12)
    .map((t, i) => ({
      order: i + 1,
      title: String(t.title).trim().slice(0, 120),
      priority: ['high', 'medium', 'low'].includes(t.priority) ? t.priority : 'medium',
      due: typeof t.due === 'string' ? t.due.trim().slice(0, 10) : '',
      note: typeof t.note === 'string' ? t.note.trim().slice(0, 160) : '',
    }));
}

async function postJson(url, headers, body) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), PROVIDER_TIMEOUT_MS);
  try {
    const r = await fetch(url, {
      method: 'POST',
      signal: controller.signal,
      headers,
      body: JSON.stringify(body),
    });
    const text = await r.text();
    return { status: r.status, text };
  } finally {
    clearTimeout(timer);
  }
}

async function callGemini(payload) {
  if (!GEMINI_API_KEY) return { ok: false, reason: 'no_key' };
  let out;
  try {
    out = await postJson(
      `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(GEMINI_MODEL)}:generateContent`,
      { 'content-type': 'application/json', 'x-goog-api-key': GEMINI_API_KEY },
      {
        systemInstruction: { parts: [{ text: SYSTEM_INSTRUCTION }] },
        contents: [{ role: 'user', parts: [{ text: buildUserText(payload) }] }],
        generationConfig: {
          temperature: 0.3,
          maxOutputTokens: 2048,
          responseMimeType: 'application/json',
          responseSchema: RESPONSE_SCHEMA,
        },
      }
    );
  } catch (e) {
    return { ok: false, reason: 'timeout_or_network' };
  }
  if (out.status !== 200) return { ok: false, reason: 'http_' + out.status };
  let data;
  try {
    data = JSON.parse(out.text);
  } catch (_) {
    return { ok: false, reason: 'bad_json' };
  }
  const candidate = (data.candidates || [])[0];
  const text = candidate && candidate.content && candidate.content.parts
    ? candidate.content.parts.map((p) => p.text || '').join('')
    : '';
  if (!text) {
    const blocked = data.promptFeedback && data.promptFeedback.blockReason;
    return { ok: false, reason: blocked ? 'blocked_' + blocked : 'empty_response' };
  }
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch (_) {
    return { ok: false, reason: 'model_invalid_json' };
  }
  return { ok: true, provider: 'gemini', model: GEMINI_MODEL, suggestions: cleanTasks(parsed.tasks) };
}

async function callGroq(payload) {
  if (!GROQ_API_KEY) return { ok: false, reason: 'no_key' };
  let out;
  try {
    out = await postJson(
      'https://api.groq.com/openai/v1/chat/completions',
      { 'content-type': 'application/json', authorization: `Bearer ${GROQ_API_KEY}` },
      {
        model: GROQ_MODEL,
        temperature: 0.3,
        max_tokens: 1500,
        response_format: { type: 'json_object' },
        messages: [
          { role: 'system', content: SYSTEM_INSTRUCTION },
          { role: 'user', content: buildUserText(payload) },
        ],
      }
    );
  } catch (e) {
    return { ok: false, reason: 'timeout_or_network' };
  }
  if (out.status !== 200) return { ok: false, reason: 'http_' + out.status };
  let data;
  try {
    data = JSON.parse(out.text);
  } catch (_) {
    return { ok: false, reason: 'bad_json' };
  }
  const choice = (data.choices || [])[0];
  const text = choice && choice.message && typeof choice.message.content === 'string' ? choice.message.content : '';
  if (!text) return { ok: false, reason: 'empty_response' };
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch (_) {
    return { ok: false, reason: 'model_invalid_json' };
  }
  return { ok: true, provider: 'groq', model: GROQ_MODEL, suggestions: cleanTasks(parsed.tasks) };
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://localhost');

  if (req.method === 'OPTIONS') {
    res.writeHead(204, {
      'access-control-allow-origin': '*',
      'access-control-allow-headers': 'authorization, content-type, apikey',
      'access-control-allow-methods': 'POST, GET, OPTIONS',
      'access-control-max-age': '86400',
    });
    return res.end();
  }

  if (req.method === 'GET' && (url.pathname === '/' || url.pathname === '/health')) {
    return json(res, 200, {
      ok: true,
      service: 'zad-ai-proxy',
      providers: { gemini: { configured: Boolean(GEMINI_API_KEY), model: GEMINI_MODEL }, groq: { configured: Boolean(GROQ_API_KEY), model: GROQ_MODEL } },
      supabase_configured: Boolean(SUPABASE_URL && SUPABASE_KEY),
    });
  }

  if (url.pathname !== '/ai/suggest') return json(res, 404, { error: 'not_found' });
  if (req.method !== 'POST') return json(res, 405, { error: 'method_not_allowed' });

  const auth = req.headers['authorization'] || '';
  const token = auth.startsWith('Bearer ') ? auth.slice(7).trim() : '';
  if (!token) return json(res, 401, { error: 'missing_token' });

  let payload;
  try {
    const body = await readBody(req);
    payload = JSON.parse(body || '{}');
  } catch (e) {
    return json(res, e.status || 400, { error: e.status ? e.message : 'invalid_json' });
  }

  const text = typeof payload.text === 'string' ? payload.text.trim() : '';
  if (!text) return json(res, 400, { error: 'missing_text' });
  if (text.length > MAX_TEXT_CHARS) return json(res, 413, { error: 'text_too_long', max: MAX_TEXT_CHARS });

  let user;
  try {
    user = await verifySupabaseToken(token);
  } catch (e) {
    return json(res, 503, { error: 'auth_unreachable' });
  }
  if (!user) return json(res, 401, { error: 'invalid_token' });

  if (rateLimited(user.id)) return json(res, 429, { error: 'rate_limited' });

  const attempt = { text, timezone: payload.timezone, locale: payload.locale };
  const failures = [];

  let result = await callGemini(attempt);
  if (!result.ok) {
    failures.push('gemini:' + result.reason);
    console.warn('gemini failed, trying fallback:', result.reason);
    result = await callGroq(attempt);
    if (!result.ok) failures.push('groq:' + result.reason);
  }

  if (!result.ok) {
    console.error('all providers failed:', failures.join(', '));
    return json(res, 503, {
      error: 'ai_unavailable',
      message_ar: 'الذكاء الاصطناعي مشغول دلوقتي، جرّب تاني بعد شوية.',
      attempts: failures,
    });
  }

  return json(res, 200, {
    ok: true,
    provider: result.provider,
    model: result.model,
    suggestions: result.suggestions,
  });
});

server.listen(PORT, () => {
  console.log(`zad-ai-proxy listening on ${PORT}`);
});
