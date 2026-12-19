'use strict';
/**
 * Zad AI proxy — read-only task suggestion service.
 * POST /ai/suggest  (Authorization: Bearer <supabase access token>)
 * Verifies the Supabase access token, asks Gemini for ordered task suggestions,
 * and returns them. It never writes to the database.
 */

const http = require('http');
const crypto = require('crypto');

const PORT = Number(process.env.PORT || 10000);
const SUPABASE_URL = (process.env.SUPABASE_URL || '').replace(/\/+$/, '');
const SUPABASE_ANON_KEY = process.env.SUPABASE_ANON_KEY || '';
const GEMINI_API_KEY = process.env.GEMINI_API_KEY || '';
const GEMINI_MODEL = process.env.GEMINI_MODEL || 'gemini-3.5-flash-lite';
const GROQ_API_KEY = process.env.GROQ_API_KEY || '';
const GROQ_MODEL = process.env.GROQ_MODEL || 'llama-3.3-70b-versatile';
const MAX_TEXT_CHARS = 4000;
const MAX_BODY_BYTES = 64 * 1024;
const RATE_LIMIT_PER_HOUR = 30;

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
    headers: { apikey: SUPABASE_ANON_KEY, authorization: `Bearer ${token}` },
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

function normalizeTasks(parsed) {
  let raw = [];
  if (Array.isArray(parsed)) raw = parsed;
  else if (parsed && Array.isArray(parsed.tasks)) raw = parsed.tasks;
  else if (parsed && Array.isArray(parsed.suggestions)) raw = parsed.suggestions;
  else if (parsed && Array.isArray(parsed.items)) raw = parsed.items;
  return raw
    .filter((t) => t && typeof t === 'object')
    .map((t) => {
      const title = t.title || t.task || t.name || t.text || '';
      return { title, priority: t.priority, due: t.due || t.date || '', note: t.note || t.details || '' };
    })
    .filter((t) => typeof t.title === 'string' && t.title.trim())
    .slice(0, 12)
    .map((t, i) => ({
      order: i + 1,
      title: String(t.title).trim().slice(0, 120),
      priority: ['high', 'medium', 'low'].includes(t.priority) ? t.priority : 'medium',
      due: typeof t.due === 'string' ? t.due.trim().slice(0, 10) : '',
      note: typeof t.note === 'string' ? t.note.trim().slice(0, 160) : '',
    }));
}

async function callGemini(payload) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 25000);
  try {
    const r = await fetch(
      `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(GEMINI_MODEL)}:generateContent`,
      {
        method: 'POST',
        signal: controller.signal,
        headers: { 'content-type': 'application/json', 'x-goog-api-key': GEMINI_API_KEY },
        body: JSON.stringify({
          systemInstruction: { parts: [{ text: SYSTEM_INSTRUCTION }] },
          contents: [{ role: 'user', parts: [{ text: buildUserText(payload) }] }],
          generationConfig: {
            temperature: 0.3,
            maxOutputTokens: 2048,
            responseMimeType: 'application/json',
            responseSchema: RESPONSE_SCHEMA,
          },
        }),
      }
    );
    const raw = await r.text();
    if (!r.ok) {
      return { error: 'gemini_http_' + r.status, detail: raw.slice(0, 300), status: r.status };
    }
    let data;
    try {
      data = JSON.parse(raw);
    } catch (_) {
      return { error: 'gemini_bad_json', status: 502 };
    }
    const candidate = (data.candidates || [])[0];
    const text = candidate && candidate.content && candidate.content.parts
      ? candidate.content.parts.map((p) => p.text || '').join('')
      : '';
    if (!text) {
      const blocked = data.promptFeedback && data.promptFeedback.blockReason;
      return { error: blocked ? 'blocked:' + blocked : 'empty_response', status: 502 };
    }
    let parsed;
    try {
      parsed = JSON.parse(text);
    } catch (_) {
      return { error: 'model_invalid_json', status: 502 };
    }
    return { suggestions: normalizeTasks(parsed) };
  } finally {
    clearTimeout(timer);
  }
}

async function callGroq(payload) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 20000);
  try {
    const r = await fetch('https://api.groq.com/openai/v1/chat/completions', {
      method: 'POST',
      signal: controller.signal,
      headers: { 'content-type': 'application/json', authorization: `Bearer ${GROQ_API_KEY}` },
      body: JSON.stringify({
        model: GROQ_MODEL,
        temperature: 0.3,
        messages: [
          { role: 'system', content: SYSTEM_INSTRUCTION },
          { role: 'user', content: buildUserText(payload) },
        ],
      }),
    });
    const raw = await r.text();
    if (!r.ok) return { error: 'groq_http_' + r.status, detail: raw.slice(0, 300), status: r.status };
    let data;
    try {
      data = JSON.parse(raw);
    } catch (_) {
      return { error: 'groq_bad_json', status: 502 };
    }
    const choice = (data.choices || [])[0];
    const text = choice && choice.message && typeof choice.message.content === 'string' ? choice.message.content : '';
    if (!text) return { error: 'groq_empty_response', status: 502 };
    let parsed;
    try {
      const cleanedText = text.replace(/^```(?:json)?\s*/i, '').replace(/```\s*$/, '').trim();
      parsed = JSON.parse(cleanedText);
    } catch (_) {
      return { error: 'groq_model_invalid_json', status: 502 };
    }
    return { suggestions: normalizeTasks(parsed) };
  } finally {
    clearTimeout(timer);
  }
}

// ---------------------------------------------------------------------------
// Auth: username/password accounts on top of Supabase Auth.
// Usernames map to a Supabase Auth email; accounts without an email get a
// synthetic, non-routable address and are auto-confirmed (no mail is sent).
// ---------------------------------------------------------------------------

const SERVICE_KEY = process.env.SUPABASE_SERVICE_ROLE_KEY || '';
const SYNTHETIC_DOMAIN = process.env.SYNTHETIC_EMAIL_DOMAIN || 'zad.invalid';
const USERNAME_RE = /^[a-z0-9_]{3,20}$/;
const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;
const BAD_CREDENTIALS = { error: 'invalid_credentials', message: 'Wrong username or password.' };

// --- Our own confirmation / reset codes, sent through MailerSend ------------
// Supabase's dashboard templates are not applied on this project's custom SMTP,
// so the proxy issues the six-digit code itself and mails it. Supabase Auth
// still owns the code (admin generate_link returns the OTP without mailing it)
// and still verifies it, so nothing about expiry or single use changes.

const MAILERSEND_API_TOKEN = process.env.MAILERSEND_API_TOKEN || '';
const MAIL_FROM = process.env.MAIL_FROM || 'noreply@test-zkq340e5w1kgd796.mlsender.net';
const MAIL_FROM_NAME = process.env.MAIL_FROM_NAME || 'Zad';
const CODE_SEND_WINDOW_MS = 10 * 60 * 1000;
const CODE_SEND_MAX = 3;
const CODE_TRY_WINDOW_MS = 10 * 60 * 1000;
const CODE_TRY_MAX = 6;
const CODE_SEND = new Map();
const CODE_TRIES = new Map();

function windowHit(map, key, windowMs, max) {
  const now = Date.now();
  const hits = (map.get(key) || []).filter((t) => now - t < windowMs);
  if (hits.length >= max) {
    const oldest = hits[0];
    map.set(key, hits);
    return Math.max(1, Math.ceil((windowMs - (now - oldest)) / 1000));
  }
  hits.push(now);
  map.set(key, hits);
  if (map.size > 5000) map.clear();
  return 0;
}

function codeEmailHtml(code, kind) {
  const title = kind === 'recovery' ? 'كود استرجاع كلمة السر - Zad' : 'كود تأكيد الحساب - Zad';
  const lead = kind === 'recovery' ? 'كود استرجاع كلمة السر بتاعك هو:' : 'كود تأكيد الحساب بتاعك هو:';
  return '<div dir="rtl" style="font-family:Arial,Helvetica,sans-serif;text-align:right">'
    + '<h2>' + title + '</h2>'
    + '<p>' + lead + '</p>'
    + '<p style="font-size:30px;font-weight:700;letter-spacing:8px">' + code + '</p>'
    + '<p>الكود صالح لمدة 10 دقايق. لو مش إنت اللي طلبت ده، اتجاهل الرسالة دي.</p>'
    + '<p>فريق Zad</p></div>';
}

async function sendCodeEmail(to, code, kind) {
  if (!MAILERSEND_API_TOKEN) return { ok: false, reason: 'no_mail_token' };
  const subject = kind === 'recovery' ? 'كود استرجاع كلمة السر - Zad' : 'كود تأكيد الحساب - Zad';
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 20000);
  try {
    const r = await fetch('https://api.mailersend.com/v1/email', {
      method: 'POST',
      signal: controller.signal,
      headers: { 'content-type': 'application/json', authorization: `Bearer ${MAILERSEND_API_TOKEN}` },
      body: JSON.stringify({
        from: { email: MAIL_FROM, name: MAIL_FROM_NAME },
        to: [{ email: to }],
        subject,
        html: codeEmailHtml(code, kind),
      }),
    });
    if (r.status >= 200 && r.status < 300) return { ok: true };
    const detail = (await r.text()).slice(0, 200);
    console.log('mailersend send failed', r.status, detail);
    return { ok: false, reason: 'http_' + r.status };
  } catch (e) {
    console.log('mailersend send threw', String(e).slice(0, 120));
    return { ok: false, reason: 'network' };
  } finally {
    clearTimeout(timer);
  }
}

function otpFrom(data) {
  if (!data) return null;
  return data.email_otp || (data.properties && data.properties.email_otp) || null;
}

async function issueCode(email, type) {
  const r = await sb('/auth/v1/admin/generate_link', { method: 'POST', body: { type, email } });
  const code = otpFrom(r.data);
  if (!r.ok || !code) {
    const msg = sbMessage(r.data);
    console.log('generate_link failed', r.status, JSON.stringify(r.data).slice(0, 200));
    return { ok: false, msg };
  }
  return { ok: true, code };
}

function normUsername(value) {
  return String(value || '').trim().toLowerCase();
}

async function sb(pathname, opts) {
  const o = opts || {};
  const headers = { apikey: o.key || SERVICE_KEY, 'content-type': 'application/json' };
  headers.authorization = 'Bearer ' + (o.token || o.key || SERVICE_KEY);
  if (o.prefer) headers.prefer = o.prefer;
  const r = await fetch(SUPABASE_URL + pathname, {
    method: o.method || 'GET',
    headers,
    body: o.body ? JSON.stringify(o.body) : undefined,
  });
  const text = await r.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch (_) { data = { raw: text }; }
  return { ok: r.ok, status: r.status, data };
}

function sbMessage(data) {
  if (!data) return '';
  return String(data.msg || data.message || data.error_description || data.error || data.raw || '');
}

async function findIdentity(identifier) {
  const id = String(identifier || '').trim().toLowerCase();
  if (!id) return null;
  const column = id.includes('@') ? 'email' : 'username';
  const q = '/rest/v1/auth_identities?select=username,user_id,email,has_real_email,recovery_hash,recovery_salt&' +
    column + '=eq.' + encodeURIComponent(id) + '&limit=1';
  const r = await sb(q);
  if (!r.ok || !Array.isArray(r.data) || !r.data.length) return null;
  return r.data[0];
}

function sessionPayload(data, ident) {
  const user = (data && data.user) || {};
  return {
    access_token: data.access_token,
    refresh_token: data.refresh_token,
    expires_in: data.expires_in,
    token_type: data.token_type || 'bearer',
    user: { id: user.id, email: ident && ident.has_real_email ? ident.email : null },
  };
}

async function handleSignup(payload) {
  if (!SERVICE_KEY) return { status: 503, body: { error: 'auth_unavailable' } };
  const username = normUsername(payload.username);
  const password = String(payload.password || '');
  const realEmail = String(payload.email || '').trim().toLowerCase();

  if (!USERNAME_RE.test(username)) {
    return { status: 400, body: { error: 'bad_username', message: '3-20 characters: a-z, 0-9, underscore.' } };
  }
  if (password.length < 8 || password.length > 72) {
    return { status: 400, body: { error: 'weak_password', message: 'Password must be 8-72 characters.' } };
  }
  if (realEmail && !EMAIL_RE.test(realEmail)) {
    return { status: 400, body: { error: 'bad_email', message: 'That email address is not valid.' } };
  }
  if (await findIdentity(username)) return { status: 409, body: { error: 'username_taken' } };
  if (realEmail && (await findIdentity(realEmail))) return { status: 409, body: { error: 'email_taken' } };

  const email = realEmail || username + '@' + SYNTHETIC_DOMAIN;
  let userId = null;

  if (realEmail) {
    const wait = windowHit(CODE_SEND, email, CODE_SEND_WINDOW_MS, CODE_SEND_MAX);
    if (wait) return { status: 429, body: { error: 'too_many_requests', retry_after: wait } };
    const r = await sb('/auth/v1/admin/users', {
      method: 'POST',
      body: { email, password, email_confirm: false, user_metadata: { username } },
    });
    const msg = sbMessage(r.data);
    if (!r.ok || !r.data || !r.data.id) {
      if (/already|registered|exists/i.test(msg)) return { status: 409, body: { error: 'email_taken' } };
      if (/password/i.test(msg)) return { status: 400, body: { error: 'weak_password', message: msg.slice(0, 200) } };
      return { status: 400, body: { error: 'signup_failed', message: msg.slice(0, 200) } };
    }
    userId = r.data.id;
    const issued = await issueCode(email, 'signup');
    const sent = issued.ok ? await sendCodeEmail(email, issued.code, 'signup') : { ok: false };
    if (!issued.ok || !sent.ok) {
      await sb('/auth/v1/admin/users/' + userId, { method: 'DELETE' });
      return {
        status: 502,
        body: {
          error: 'email_send_failed',
          message_ar: 'مش قادرين نبعت كود التأكيد دلوقتي. جرّب تاني بعد شوية، أو سجّل من غير إيميل.',
        },
      };
    }
  } else {
    const r = await sb('/auth/v1/admin/users', {
      method: 'POST',
      body: { email, password, email_confirm: true, user_metadata: { username } },
    });
    if (!r.ok || !r.data || !r.data.id) {
      return { status: 400, body: { error: 'signup_failed', message: sbMessage(r.data).slice(0, 200) } };
    }
    userId = r.data.id;
  }

  let recoveryCode = null;
  const identity = { username, user_id: userId, email, has_real_email: Boolean(realEmail) };
  if (!realEmail) {
    recoveryCode = newRecoveryCode();
    const salt = crypto.randomBytes(16).toString('hex');
    identity.recovery_salt = salt;
    identity.recovery_hash = hashRecoveryCode(salt, recoveryCode);
    identity.recovery_set_at = new Date().toISOString();
  }
  const ins = await sb('/rest/v1/auth_identities', {
    method: 'POST',
    prefer: 'return=minimal',
    body: identity,
  });
  if (!ins.ok) {
    console.log('identity insert failed', ins.status, JSON.stringify(ins.data).slice(0, 300));
    await sb('/auth/v1/admin/users/' + userId, { method: 'DELETE' });
    return { status: 409, body: { error: 'username_taken' } };
  }
  const signupBody = { needs_code: Boolean(realEmail), username };
  if (recoveryCode) signupBody.recovery_code = recoveryCode;
  return { status: 200, body: signupBody };
}

async function handleConfirm(payload) {
  if (!SERVICE_KEY) return { status: 503, body: { error: 'auth_unavailable' } };
  const username = normUsername(payload.username);
  const code = String(payload.code || '').trim();
  if (!code) return { status: 401, body: { error: 'invalid_code' } };

  const ident = await findIdentity(username);
  if (!ident) return { status: 401, body: { error: 'invalid_code' } };

  const tryWait = windowHit(CODE_TRIES, ident.email, CODE_TRY_WINDOW_MS, CODE_TRY_MAX);
  if (tryWait) return { status: 429, body: { error: 'too_many_requests', retry_after: tryWait } };

  const r = await sb('/auth/v1/verify', {
    method: 'POST',
    key: SUPABASE_ANON_KEY,
    body: { type: 'signup', email: ident.email, token: code },
  });
  if (!r.ok || !r.data || !r.data.access_token) return { status: 401, body: { error: 'invalid_code' } };

  await sb('/rest/v1/profiles', {
    method: 'POST',
    prefer: 'resolution=merge-duplicates,return=minimal',
    body: { id: r.data.user.id, username: ident.username, email: ident.has_real_email ? ident.email : null },
  });
  return { status: 200, body: sessionPayload(r.data, ident) };
}

async function handleLogin(payload) {
  if (!SERVICE_KEY) return { status: 503, body: { error: 'auth_unavailable' } };
  const identifier = String(payload.identifier || '').trim();
  const password = String(payload.password || '');
  if (!identifier || !password) return { status: 401, body: BAD_CREDENTIALS };

  const ident = await findIdentity(identifier);
  if (!ident) return { status: 401, body: BAD_CREDENTIALS };

  const r = await sb('/auth/v1/token?grant_type=password', {
    method: 'POST',
    key: SUPABASE_ANON_KEY,
    body: { email: ident.email, password },
  });
  if (!r.ok || !r.data || !r.data.access_token) {
    const msg = sbMessage(r.data);
    if (/confirm/i.test(msg)) return { status: 403, body: { error: 'email_not_confirmed' } };
    return { status: 401, body: BAD_CREDENTIALS };
  }
  return { status: 200, body: sessionPayload(r.data, ident) };
}

async function handleRecover(payload) {
  if (!SERVICE_KEY) return { status: 503, body: { error: 'auth_unavailable' } };
  const identifier = String(payload.username || payload.identifier || payload.email || '').trim();
  const ident = await findIdentity(identifier);
  if (!ident || !ident.has_real_email) return { status: 400, body: { error: 'no_email' } };

  const wait = windowHit(CODE_SEND, ident.email, CODE_SEND_WINDOW_MS, CODE_SEND_MAX);
  if (wait) return { status: 429, body: { error: 'too_many_requests', retry_after: wait } };
  const issued = await issueCode(ident.email, 'recovery');
  if (!issued.ok) return { status: 502, body: { error: 'send_failed' } };
  const sent = await sendCodeEmail(ident.email, issued.code, 'recovery');
  if (!sent.ok) {
    return {
      status: 502,
      body: {
        error: 'email_send_failed',
        message_ar: 'مش قادرين نبعت كود الاسترجاع دلوقتي. جرّب تاني بعد شوية.',
      },
    };
  }
  return { status: 200, body: { ok: true } };
}

async function handleResendConfirmation(payload) {
  if (!SERVICE_KEY) return { status: 503, body: { error: 'auth_unavailable' } };
  const ident = await findIdentity(payload.username || payload.identifier);
  if (!ident || !ident.has_real_email) return { status: 400, body: { error: 'no_email' } };

  const wait = windowHit(CODE_SEND, ident.email, CODE_SEND_WINDOW_MS, CODE_SEND_MAX);
  if (wait) return { status: 429, body: { error: 'too_many_requests', retry_after: wait } };
  const issued = await issueCode(ident.email, 'signup');
  if (!issued.ok) {
    // Already confirmed: same answer the app got before, nothing to resend.
    if (/already confirmed|already verified|already (been )?registered|email_exists/i.test(issued.msg || '')) {
      return { status: 200, body: { ok: true } };
    }
    return { status: 502, body: { error: 'send_failed' } };
  }
  const sent = await sendCodeEmail(ident.email, issued.code, 'signup');
  if (!sent.ok) {
    return {
      status: 502,
      body: {
        error: 'email_send_failed',
        message_ar: 'مش قادرين نبعت كود التأكيد دلوقتي. جرّب تاني بعد شوية.',
      },
    };
  }
  return { status: 200, body: { ok: true } };
}

function newRecoveryCode() {
  return crypto.randomBytes(5).toString('hex').toUpperCase();
}

function hashRecoveryCode(salt, code) {
  return crypto.createHash('sha256').update(String(salt) + String(code || '').trim().toUpperCase()).digest('hex');
}

function retryAfterFrom(message) {
  const m = /after (\d+) seconds?/i.exec(String(message || ''));
  return m ? Number(m[1]) : null;
}

function passwordProblem(password) {
  if (password.length < 8 || password.length > 72) return 'Password must be 8-72 characters.';
  return null;
}

async function setPassword(userId, password) {
  const r = await sb('/auth/v1/admin/users/' + userId, { method: 'PUT', body: { password } });
  return r.ok;
}

async function handleReset(payload) {
  if (!SERVICE_KEY) return { status: 503, body: { error: 'auth_unavailable' } };
  const password = String(payload.new_password || payload.password || '');
  const problem = passwordProblem(password);
  if (problem) return { status: 400, body: { error: 'weak_password', message: problem } };

  const ident = await findIdentity(payload.username || payload.identifier);
  if (!ident || !ident.has_real_email) return { status: 401, body: { error: 'invalid_code' } };

  const code = String(payload.code || '').trim();
  if (!code) return { status: 401, body: { error: 'invalid_code' } };

  let v = await sb('/auth/v1/verify', {
    method: 'POST',
    key: SUPABASE_ANON_KEY,
    body: { type: 'recovery', email: ident.email, token: code },
  });
  if (!v.ok) {
    v = await sb('/auth/v1/verify', {
      method: 'POST',
      key: SUPABASE_ANON_KEY,
      body: { type: 'email', email: ident.email, token: code },
    });
  }
  if (!v.ok) return { status: 401, body: { error: 'invalid_code' } };

  const ok = await setPassword(ident.user_id, password);
  if (!ok) return { status: 502, body: { error: 'reset_failed' } };
  return { status: 200, body: { ok: true } };
}

async function handleRecoverCode(payload) {
  if (!SERVICE_KEY) return { status: 503, body: { error: 'auth_unavailable' } };
  const password = String(payload.new_password || payload.password || '');
  const problem = passwordProblem(password);
  if (problem) return { status: 400, body: { error: 'weak_password', message: problem } };

  const ident = await findIdentity(payload.username || payload.identifier);
  const code = String(payload.recovery_code || payload.code || '').trim().toUpperCase();
  if (!ident || !ident.recovery_hash || !ident.recovery_salt || !code) {
    return { status: 401, body: { error: 'invalid_recovery_code' } };
  }
  const expected = hashRecoveryCode(ident.recovery_salt, code);
  const a = Buffer.from(expected, 'hex');
  const b = Buffer.from(String(ident.recovery_hash), 'hex');
  if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) {
    return { status: 401, body: { error: 'invalid_recovery_code' } };
  }

  const ok = await setPassword(ident.user_id, password);
  if (!ok) return { status: 502, body: { error: 'reset_failed' } };
  return { status: 200, body: { ok: true } };
}

const RESET_PAGE = [
  '<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8">',
  '<meta name="viewport" content="width=device-width,initial-scale=1">',
  '<title>Zad - استرجاع كلمة السر</title></head>',
  '<body style="font-family:system-ui,sans-serif;background:#140b22;color:#f3eefc;padding:32px;line-height:1.7">',
  '<h1 style="font-size:22px">Zad</h1>',
  '<p>افتح تطبيق Zad، اختار «نسيت كلمة السر»، واكتب الكود اللي في الإيميل (6 أرقام).</p>',
  '<p style="opacity:.7">Open the Zad app, choose "Forgot password", and enter the 6-digit code from this email. The link in the email is not needed.</p>',
  '</body></html>',
].join('');

const AUTH_ROUTES = {
  '/auth/signup': handleSignup,
  '/auth/confirm': handleConfirm,
  '/auth/login': handleLogin,
  '/auth/recover': handleRecover,
  '/auth/reset': handleReset,
  '/auth/recover-code': handleRecoverCode,
  '/auth/resend-confirmation': handleResendConfirmation,
};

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

  const authHandler = AUTH_ROUTES[url.pathname];
  if (authHandler) {
    if (req.method !== 'POST') return json(res, 405, { error: 'method_not_allowed' });
    let authPayload;
    try {
      authPayload = JSON.parse((await readBody(req)) || '{}');
    } catch (e) {
      return json(res, 400, { error: 'invalid_json' });
    }
    let out;
    try {
      out = await authHandler(authPayload);
    } catch (e) {
      out = { status: 500, body: { error: 'server_error' } };
    }
    return json(res, out.status, out.body);
  }

  if (req.method === 'GET' && url.pathname === '/reset') {
    res.writeHead(200, { 'content-type': 'text/html; charset=utf-8', 'cache-control': 'no-store' });
    return res.end(RESET_PAGE);
  }

  if (req.method === 'GET' && url.pathname === '/health') {
    return json(res, 200, {
      ok: true,
      service: 'zad-ai-proxy',
      model: GEMINI_MODEL,
      supabase_configured: Boolean(SUPABASE_URL && SUPABASE_ANON_KEY),
      gemini_configured: Boolean(GEMINI_API_KEY),
      auth_configured: Boolean(SERVICE_KEY && SUPABASE_URL),
    });
  }

  if (req.method === 'GET' && url.pathname === '/') {
    return json(res, 200, {
      ok: true,
      service: 'zad-ai-proxy',
      model: GEMINI_MODEL,
      supabase_configured: Boolean(SUPABASE_URL && SUPABASE_ANON_KEY),
      gemini_configured: Boolean(GEMINI_API_KEY),
      auth_configured: Boolean(SERVICE_KEY && SUPABASE_URL),
      providers: {
        gemini: { configured: Boolean(GEMINI_API_KEY), model: GEMINI_MODEL },
        groq: { configured: Boolean(GROQ_API_KEY), model: GROQ_MODEL },
      },
      routes: ['/ai/suggest', '/health', '/auth/signup', '/auth/confirm', '/auth/login', '/auth/recover', '/auth/reset', '/auth/recover-code', '/auth/resend-confirmation'],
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
  const details = [];
  let result = null;
  let provider = null;

  if (GEMINI_API_KEY) {
    try {
      result = await callGemini(attempt);
    } catch (e) {
      result = { error: 'gemini_timeout_or_network', status: 504 };
    }
    if (result && result.error) {
      failures.push(result.error);
      details.push({ provider: 'gemini', error: result.error, detail: result.detail || null });
      console.warn('gemini failed, trying fallback:', result.error, result.detail || '');
      result = null;
    } else if (result) {
      provider = 'gemini';
    }
  } else {
    failures.push('gemini_key_missing');
  }

  if (!result && GROQ_API_KEY) {
    try {
      result = await callGroq(attempt);
    } catch (e) {
      result = { error: 'groq_timeout_or_network', status: 504 };
    }
    if (result && result.error) {
      failures.push(result.error);
      details.push({ provider: 'groq', error: result.error, detail: result.detail || null });
      console.error('groq failed too:', result.error, result.detail || '');
      result = null;
    } else if (result) {
      provider = 'groq';
    }
  } else if (!result) {
    failures.push('groq_key_missing');
  }

  if (!result) {
    console.error('all providers failed:', failures.join(', '));
    return json(res, 503, {
      error: 'ai_unavailable',
      message_ar: 'الذكاء الاصطناعي مشغول دلوقتي، جرّب تاني بعد شوية.',
      attempts: failures,
      details,
    });
  }

  return json(res, 200, {
    ok: true,
    model: GEMINI_MODEL,
    provider,
    suggestions: result.suggestions,
  });
});

async function providerSelfCheck() {
  const probe = { text: 'self check', timezone: 'UTC' };
  const report = [];
  try {
    const g = await callGemini(probe);
    report.push(g.error ? `gemini=FAIL(${g.error})` : 'gemini=OK');
  } catch (e) {
    report.push('gemini=FAIL(throw)');
  }
  try {
    const q = await callGroq(probe);
    report.push(q.error ? `groq=FAIL(${q.error})` : 'groq=OK');
  } catch (e) {
    report.push('groq=FAIL(throw)');
  }
  console.log('[startup] provider check: ' + report.join(' '));
}

server.listen(PORT, () => {
  console.log(`zad-ai-proxy listening on ${PORT}`);
  providerSelfCheck().catch((e) => console.log('[startup] provider check crashed: ' + String(e)));
});
