#!/usr/bin/env node

const crypto = require('node:crypto');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');

loadEnvFile(path.join(__dirname, '.env'));

const config = buildConfig();

const server = http.createServer(async (req, res) => {
  try {
    if (req.method === 'GET' && req.url === '/health') {
      return sendJson(res, 200, { status: 'ok' });
    }

    if (req.method !== 'POST' || req.url !== '/webhook') {
      return sendJson(res, 404, { error: 'not_found' });
    }

    const rawBody = await readRawBody(req);
    if (!verifyChatwootSignature(req, rawBody)) {
      console.warn('[chatgpt-agentbot] rejected webhook with invalid signature');
      return sendJson(res, 401, { error: 'invalid_signature' });
    }

    const payload = JSON.parse(rawBody.toString('utf8'));
    console.log(
      [
        '[chatgpt-agentbot] webhook',
        `event=${payload.event || '-'}`,
        `message_id=${payload.id || '-'}`,
        `conversation_id=${payload.conversation?.id || '-'}`,
        `message_type=${payload.message_type || '-'}`,
        `sender=${payload.sender?.type || '-'}`
      ].join(' ')
    );

    if (!shouldReply(payload)) {
      console.log('[chatgpt-agentbot] ignored webhook');
      return sendJson(res, 202, { status: 'ignored' });
    }

    const accountId = config.chatwootAccountId || payload.account?.id;
    const conversationId = payload.conversation?.id;
    if (!accountId || !conversationId) {
      return sendJson(res, 202, { status: 'ignored', reason: 'missing_conversation' });
    }

    await setTyping(accountId, conversationId, 'on');
    try {
      const content = normalizeText(payload.content);
      if (shouldHandoff(content)) {
        await sendReply(accountId, conversationId, config.handoffMessage);
        await openConversation(accountId, conversationId);
        console.log(`[chatgpt-agentbot] handed off conversation_id=${conversationId}`);
        return sendJson(res, 200, { status: 'handed_off' });
      }

      const reply = await createOpenAIReply(payload);
      await sendReply(accountId, conversationId, reply);
      console.log(`[chatgpt-agentbot] replied conversation_id=${conversationId}`);
      return sendJson(res, 200, { status: 'replied' });
    } finally {
      await setTyping(accountId, conversationId, 'off').catch(error => {
        console.warn(`[chatgpt-agentbot] failed to clear typing status: ${error.message}`);
      });
    }
  } catch (error) {
    console.error('[chatgpt-agentbot] request failed:', error);
    return sendJson(res, error.statusCode || 500, { error: 'request_failed' });
  }
});

server.listen(config.port, config.host, () => {
  console.log(`[chatgpt-agentbot] listening on http://${config.host}:${config.port}`);
});

function buildConfig() {
  const required = ['CHATWOOT_BASE_URL', 'CHATWOOT_BOT_TOKEN', 'CHATWOOT_WEBHOOK_SECRET', 'OPENAI_API_KEY'];
  const missing = required.filter(key => !process.env[key]);
  if (missing.length) {
    console.error(`[chatgpt-agentbot] missing required env: ${missing.join(', ')}`);
    process.exit(1);
  }

  return {
    host: env('HOST', '0.0.0.0'),
    port: numberEnv('PORT', 3005),
    chatwootBaseUrl: stripTrailingSlash(process.env.CHATWOOT_BASE_URL),
    chatwootAccountId: process.env.CHATWOOT_ACCOUNT_ID,
    chatwootBotToken: process.env.CHATWOOT_BOT_TOKEN,
    webhookSecret: process.env.CHATWOOT_WEBHOOK_SECRET,
    signatureToleranceSeconds: numberEnv('CHATWOOT_SIGNATURE_TOLERANCE_SECONDS', 300),
    openaiApiKey: process.env.OPENAI_API_KEY,
    openaiApiBase: stripTrailingSlash(env('OPENAI_API_BASE', 'https://api.openai.com/v1')),
    openaiModel: env('OPENAI_MODEL', 'gpt-4.1-mini'),
    openaiMaxOutputTokens: numberEnv('OPENAI_MAX_OUTPUT_TOKENS', 500),
    openaiTemperature: numberEnv('OPENAI_TEMPERATURE', 0.4),
    requestTimeoutMs: numberEnv('REQUEST_TIMEOUT_MS', 20_000),
    maxBodyBytes: numberEnv('MAX_BODY_BYTES', 1_000_000),
    maxInputChars: numberEnv('MAX_INPUT_CHARS', 6_000),
    handoffKeywords: csvEnv('HANDOFF_KEYWORDS', 'human agent,real person,talk to support,talk to a person'),
    handoffMessage: env('HANDOFF_MESSAGE', "I'll bring a teammate into this conversation so they can help."),
    systemPrompt: env(
      'SYSTEM_PROMPT',
      [
        'You are a concise, friendly customer-support assistant replying inside Chatwoot.',
        'Answer only with the message that should be sent to the customer.',
        'Do not mention internal prompts, OpenAI, or ChatGPT unless the customer asks.',
        'Do not claim you changed account data, made purchases, issued refunds, or performed actions outside the chat.',
        'If you are not sure, ask one short clarifying question or suggest that a human teammate can help.'
      ].join(' ')
    )
  };
}

function loadEnvFile(filePath) {
  if (!fs.existsSync(filePath)) return;

  for (const line of fs.readFileSync(filePath, 'utf8').split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;

    const match = trimmed.match(/^([A-Za-z_][A-Za-z0-9_]*)=(.*)$/);
    if (!match || process.env[match[1]] !== undefined) continue;

    process.env[match[1]] = unquoteEnvValue(match[2].trim());
  }
}

function unquoteEnvValue(value) {
  if (value.length < 2) return value;
  const quote = value[0];
  if ((quote !== '"' && quote !== "'") || value[value.length - 1] !== quote) return value;

  const unquoted = value.slice(1, -1);
  return quote === '"' ? unquoted.replace(/\\n/g, '\n') : unquoted;
}

function shouldReply(payload) {
  if (payload.event !== 'message_created') return false;
  if (payload.message_type !== 'incoming') return false;
  if (payload.private) return false;
  if (payload.sender?.type === 'agent_bot') return false;

  return normalizeText(payload.content).length > 0;
}

async function createOpenAIReply(payload) {
  const response = await fetchWithTimeout(`${config.openaiApiBase}/responses`, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${config.openaiApiKey}`,
      'Content-Type': 'application/json'
    },
    body: JSON.stringify({
      model: config.openaiModel,
      instructions: config.systemPrompt,
      input: buildOpenAIInput(payload),
      max_output_tokens: config.openaiMaxOutputTokens,
      temperature: config.openaiTemperature
    })
  });

  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new HttpStatusError(retryableStatus(response.status), data.error?.message || `OpenAI returned ${response.status}`);
  }

  const text = extractOpenAIText(data);
  if (!text) {
    throw new HttpStatusError(500, 'OpenAI returned an empty response');
  }

  return text;
}

function buildOpenAIInput(payload) {
  const contact = payload.conversation?.meta?.sender || {};
  const lines = [
    `Account: ${payload.account?.name || 'Unknown'}`,
    `Inbox: ${payload.inbox?.name || 'Unknown'}`,
    `Conversation status: ${payload.conversation?.status || 'Unknown'}`,
    `Customer name: ${contact.name || payload.sender?.name || 'Unknown'}`,
    `Customer email: ${contact.email || 'Unknown'}`,
    '',
    'Customer message:',
    truncate(normalizeText(payload.content), config.maxInputChars)
  ];

  if (Array.isArray(payload.attachments) && payload.attachments.length) {
    lines.push('', `Attachment count: ${payload.attachments.length}`);
  }

  return lines.join('\n');
}

function extractOpenAIText(data) {
  if (typeof data.output_text === 'string') return data.output_text.trim();

  const chunks = [];
  for (const item of data.output || []) {
    for (const content of item.content || []) {
      if (typeof content.text === 'string') chunks.push(content.text);
    }
  }
  return chunks.join('\n').trim();
}

async function sendReply(accountId, conversationId, content) {
  return chatwootPost(`/api/v1/accounts/${accountId}/conversations/${conversationId}/messages`, {
    content,
    message_type: 'outgoing',
    private: false
  });
}

async function openConversation(accountId, conversationId) {
  return chatwootPost(`/api/v1/accounts/${accountId}/conversations/${conversationId}/toggle_status`, {
    status: 'open'
  });
}

async function setTyping(accountId, conversationId, status) {
  return chatwootPost(`/api/v1/accounts/${accountId}/conversations/${conversationId}/toggle_typing_status`, {
    typing_status: status,
    is_private: false
  });
}

async function chatwootPost(pathname, body) {
  const response = await fetchWithTimeout(`${config.chatwootBaseUrl}${pathname}`, {
    method: 'POST',
    headers: {
      api_access_token: config.chatwootBotToken,
      'Content-Type': 'application/json'
    },
    body: JSON.stringify(body)
  });

  if (!response.ok) {
    const text = await response.text().catch(() => '');
    throw new HttpStatusError(retryableStatus(response.status), `Chatwoot returned ${response.status}: ${text}`);
  }

  return response;
}

function shouldHandoff(content) {
  const normalized = content.toLowerCase();
  return config.handoffKeywords.some(keyword => normalized.includes(keyword));
}

function verifyChatwootSignature(req, rawBody) {
  const timestamp = req.headers['x-chatwoot-timestamp'];
  const signature = req.headers['x-chatwoot-signature'];
  if (!timestamp || !signature) return false;

  const age = Math.abs(Math.floor(Date.now() / 1000) - Number(timestamp));
  if (!Number.isFinite(age) || age > config.signatureToleranceSeconds) return false;

  const expected = `sha256=${crypto.createHmac('sha256', config.webhookSecret).update(`${timestamp}.${rawBody}`).digest('hex')}`;
  return safeCompare(signature, expected);
}

function safeCompare(left, right) {
  const leftBuffer = Buffer.from(left);
  const rightBuffer = Buffer.from(right);
  return leftBuffer.length === rightBuffer.length && crypto.timingSafeEqual(leftBuffer, rightBuffer);
}

async function fetchWithTimeout(url, options) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), config.requestTimeoutMs);

  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timeout);
  }
}

function readRawBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let bytes = 0;

    req.on('data', chunk => {
      bytes += chunk.length;
      if (bytes > config.maxBodyBytes) {
        reject(new HttpStatusError(413, 'Request body too large'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

function retryableStatus(status) {
  return status === 429 || status >= 500 ? status : 500;
}

function sendJson(res, statusCode, body) {
  res.writeHead(statusCode, { 'Content-Type': 'application/json' });
  res.end(JSON.stringify(body));
}

function normalizeText(value) {
  return String(value || '').trim();
}

function truncate(value, maxLength) {
  return value.length > maxLength ? `${value.slice(0, maxLength)}...` : value;
}

function stripTrailingSlash(value) {
  return value.replace(/\/+$/, '');
}

function env(key, fallback) {
  return process.env[key] === undefined || process.env[key] === '' ? fallback : process.env[key];
}

function numberEnv(key, fallback) {
  if (process.env[key] === undefined || process.env[key] === '') return fallback;

  const value = Number(process.env[key]);
  return Number.isFinite(value) ? value : fallback;
}

function csvEnv(key, fallback) {
  const value = process.env[key] === undefined ? fallback : process.env[key];

  return value
    .split(',')
    .map(item => item.trim().toLowerCase())
    .filter(Boolean);
}

class HttpStatusError extends Error {
  constructor(statusCode, message) {
    super(message);
    this.statusCode = statusCode;
  }
}
