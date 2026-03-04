import cors from 'cors';
import express from 'express';
import { z } from 'zod';
import { config } from './config.js';
import { normalizeEmotion } from './emotion.js';
import { synthesizeSpeech } from './elevenlabs.js';
import { MemoryStore } from './memoryStore.js';
import { createRealtimeClientSecret } from './openaiRealtime.js';
import { buildRealtimeInstructions } from './promptBuilder.js';
import type { PersonaKey, PersonaProfile } from './types.js';

const PERSONA_KEYS = ['analyst', 'coach', 'rigorous'] as const;
const personaKeySchema = z.enum(PERSONA_KEYS);

class HttpError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

const normalizePersonaKey = (value: string): PersonaKey => {
  const clean = (value || '').trim().toLowerCase();
  return PERSONA_KEYS.includes(clean as PersonaKey) ? (clean as PersonaKey) : 'analyst';
};

const readErrorDetail = (payload: unknown, fallback: string): string => {
  if (!payload || typeof payload !== 'object') return fallback;
  const record = payload as Record<string, unknown>;
  if (typeof record.detail === 'string' && record.detail.trim()) return record.detail;
  if (typeof record.error === 'string' && record.error.trim()) return record.error;
  if (typeof record.message === 'string' && record.message.trim()) return record.message;
  return fallback;
};

interface MemoRequestOptions {
  method?: 'GET' | 'POST';
  query?: Record<string, string | number | undefined>;
  body?: Record<string, unknown>;
  adminToken?: string;
}

const memoRequest = async <T>(path: string, options: MemoRequestOptions = {}): Promise<T> => {
  const url = new URL(`${config.memoApiBaseUrl}${path}`);
  if (options.query) {
    for (const [key, value] of Object.entries(options.query)) {
      if (value === undefined) continue;
      const text = String(value).trim();
      if (!text) continue;
      url.searchParams.set(key, text);
    }
  }

  const headers = new Headers({ Accept: 'application/json' });
  if (options.body) {
    headers.set('Content-Type', 'application/json');
  }
  if (options.adminToken) {
    headers.set('X-Admin-Token', options.adminToken);
  }

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), Math.max(1_000, config.memoRequestTimeoutMs));

  try {
    const response = await fetch(url.toString(), {
      method: options.method || 'GET',
      headers,
      body: options.body ? JSON.stringify(options.body) : undefined,
      signal: controller.signal,
    });

    const raw = await response.text();
    let payload: unknown = null;
    if (raw.trim()) {
      try {
        payload = JSON.parse(raw);
      } catch {
        payload = { raw };
      }
    }

    if (!response.ok) {
      const fallback = raw || `HTTP ${response.status}`;
      throw new HttpError(response.status, readErrorDetail(payload, fallback));
    }

    return (payload || { ok: true }) as T;
  } catch (error) {
    if (error instanceof HttpError) {
      throw error;
    }
    if (error instanceof Error && error.name === 'AbortError') {
      throw new HttpError(504, 'memo-main request timeout');
    }
    const message = error instanceof Error ? error.message : 'memo-main request failed';
    throw new HttpError(502, message);
  } finally {
    clearTimeout(timeout);
  }
};

const resolveAdminToken = (req: express.Request): string => {
  const fromHeader = String(req.header('X-Admin-Token') || '').trim();
  if (fromHeader) return fromHeader;
  return String(config.memoAdminToken || '').trim();
};

const app = express();
const memoryStore = new MemoryStore(config.memoryFile);

app.use(
  cors({
    origin: (origin, callback) => {
      if (!origin) {
        callback(null, true);
        return;
      }
      if (config.corsOrigins.includes(origin)) {
        callback(null, true);
        return;
      }
      callback(new Error(`CORS blocked: ${origin}`));
    },
  }),
);
app.use(express.json({ limit: '10mb' }));

app.get('/health', (_req, res) => {
  res.json({ ok: true, ts: new Date().toISOString() });
});

const memoryUpsertSchema = z.object({
  userId: z.string().min(1),
  memories: z
    .array(
      z.object({
        content: z.string().min(1),
        role: z.enum(['user', 'assistant', 'system']).optional(),
        emotion: z.string().optional(),
        tags: z.array(z.string()).optional(),
      }),
    )
    .min(1),
});

app.post('/api/v1/memory/upsert', async (req, res, next) => {
  try {
    const payload = memoryUpsertSchema.parse(req.body);
    const created = await memoryStore.addRecords(payload.userId, payload.memories);
    res.json({ ok: true, createdCount: created.length, created });
  } catch (error) {
    next(error);
  }
});

const memorySearchSchema = z.object({
  userId: z.string().min(1),
  query: z.string().default(''),
  topK: z.number().int().min(1).max(30).optional(),
});

app.post('/api/v1/memory/search', async (req, res, next) => {
  try {
    const payload = memorySearchSchema.parse(req.body);
    const result = await memoryStore.search(payload.userId, payload.query, payload.topK || config.memoryTopK);
    res.json({ ok: true, items: result });
  } catch (error) {
    next(error);
  }
});

const upsertTurnSchema = z.object({
  userId: z.string().min(1),
  userText: z.string().default(''),
  assistantText: z.string().default(''),
  emotion: z.string().optional(),
});

app.post('/api/v1/memory/upsert-turn', async (req, res, next) => {
  try {
    const payload = upsertTurnSchema.parse(req.body);
    await memoryStore.upsertTurn(payload);
    res.json({ ok: true });
  } catch (error) {
    next(error);
  }
});

const personaTrainSchema = z.object({
  userId: z.string().optional(),
  sessionId: z.string().optional(),
  force: z.boolean().optional(),
  personaKeys: z.array(personaKeySchema).optional(),
});

app.post('/api/v1/persona/train', async (req, res, next) => {
  try {
    const payload = personaTrainSchema.parse(req.body);
    const userId = String(payload.userId || '').trim();
    const sessionId = String(payload.sessionId || '').trim();
    if (!userId && !sessionId) {
      throw new HttpError(400, 'userId or sessionId is required');
    }
    if (userId && sessionId && userId !== sessionId) {
      throw new HttpError(400, 'userId and sessionId must match when both are present');
    }

    const result = await memoRequest<Record<string, unknown>>('/persona/train', {
      method: 'POST',
      body: {
        user_id: userId,
        session_id: sessionId,
        force: Boolean(payload.force),
        persona_keys: payload.personaKeys,
      },
    });
    res.json(result);
  } catch (error) {
    next(error);
  }
});

app.get('/api/v1/persona/presets', async (_req, res, next) => {
  try {
    const result = await memoRequest<Record<string, unknown>>('/persona/presets');
    res.json(result);
  } catch (error) {
    next(error);
  }
});

app.get('/api/v1/persona/:userId', async (req, res, next) => {
  try {
    const userId = String(req.params.userId || '').trim();
    if (!userId) {
      throw new HttpError(400, 'userId is required');
    }

    const personaKey = normalizePersonaKey(String(req.query.personaKey || req.query.persona_key || config.defaultPersonaKey));
    const status = String(req.query.status || 'active').trim() || 'active';

    const result = await memoRequest<Record<string, unknown>>(`/persona/${encodeURIComponent(userId)}`, {
      query: { persona_key: personaKey, status },
    });
    res.json(result);
  } catch (error) {
    next(error);
  }
});

app.get('/api/v1/persona/review/queue', async (req, res, next) => {
  try {
    const adminToken = resolveAdminToken(req);
    if (!adminToken) {
      throw new HttpError(401, 'X-Admin-Token is required');
    }

    const userId = String(req.query.userId || req.query.user_id || '').trim();
    const personaKeyRaw = String(req.query.personaKey || req.query.persona_key || '').trim();
    const limitRaw = Number(req.query.limit || 100);
    const limit = Number.isFinite(limitRaw) ? Math.max(1, Math.min(200, Math.floor(limitRaw))) : 100;

    const result = await memoRequest<Record<string, unknown>>('/persona/review/queue', {
      adminToken,
      query: {
        user_id: userId || undefined,
        persona_key: personaKeyRaw ? normalizePersonaKey(personaKeyRaw) : undefined,
        limit,
      },
    });
    res.json(result);
  } catch (error) {
    next(error);
  }
});

app.post('/api/v1/persona/review/:profileId/approve', async (req, res, next) => {
  try {
    const profileId = String(req.params.profileId || '').trim();
    if (!profileId) {
      throw new HttpError(400, 'profileId is required');
    }

    const adminToken = resolveAdminToken(req);
    if (!adminToken) {
      throw new HttpError(401, 'X-Admin-Token is required');
    }

    const result = await memoRequest<Record<string, unknown>>(`/persona/review/${encodeURIComponent(profileId)}/approve`, {
      method: 'POST',
      adminToken,
    });
    res.json(result);
  } catch (error) {
    next(error);
  }
});

const personaRejectSchema = z.object({
  reason: z.string().optional(),
});

app.post('/api/v1/persona/review/:profileId/reject', async (req, res, next) => {
  try {
    const profileId = String(req.params.profileId || '').trim();
    if (!profileId) {
      throw new HttpError(400, 'profileId is required');
    }

    const adminToken = resolveAdminToken(req);
    if (!adminToken) {
      throw new HttpError(401, 'X-Admin-Token is required');
    }

    const payload = personaRejectSchema.parse(req.body || {});
    const result = await memoRequest<Record<string, unknown>>(`/persona/review/${encodeURIComponent(profileId)}/reject`, {
      method: 'POST',
      adminToken,
      body: { reason: String(payload.reason || 'rejected by admin') },
    });
    res.json(result);
  } catch (error) {
    next(error);
  }
});

const personaExternalRefreshSchema = z.object({
  force: z.boolean().optional(),
});

app.post('/api/v1/persona/external/refresh', async (req, res, next) => {
  try {
    const adminToken = resolveAdminToken(req);
    if (!adminToken) {
      throw new HttpError(401, 'X-Admin-Token is required');
    }

    const payload = personaExternalRefreshSchema.parse(req.body || {});
    const result = await memoRequest<Record<string, unknown>>('/persona/external/refresh', {
      method: 'POST',
      adminToken,
      body: { force: Boolean(payload.force) },
    });
    res.json(result);
  } catch (error) {
    next(error);
  }
});

const secretSchema = z.object({
  userId: z.string().min(1),
  query: z.string().optional(),
  personaKey: personaKeySchema.optional(),
});

interface PersonaFetchResponse {
  ok?: boolean;
  profile?: PersonaProfile | null;
  persona_missing?: boolean;
}

app.post('/api/v1/realtime/client-secret', async (req, res, next) => {
  try {
    const payload = secretSchema.parse(req.body);
    const memories = await memoryStore.search(payload.userId, payload.query || '', config.memoryTopK);
    const personaKey = normalizePersonaKey(payload.personaKey || config.defaultPersonaKey);

    let profile: PersonaProfile | null = null;
    let personaMissing = true;

    if (config.personaV2Enabled) {
      const personaResponse = await memoRequest<PersonaFetchResponse>(`/persona/${encodeURIComponent(payload.userId)}`, {
        query: {
          persona_key: personaKey,
          status: 'active',
        },
      });
      profile = personaResponse.profile || null;
      personaMissing = Boolean(personaResponse.persona_missing ?? !profile);
    }

    const instructions = buildRealtimeInstructions(memories, profile, {
      personaKey,
      personaMissing,
    });
    const session = await createRealtimeClientSecret(instructions);

    res.json({
      ok: true,
      session,
      personaProfile: profile,
      personaKey,
      personaMissing,
      memoryHits: memories.map((item) => ({
        id: item.id,
        role: item.role,
        emotion: item.emotion,
        createdAt: item.createdAt,
        preview: item.content.slice(0, 120),
      })),
    });
  } catch (error) {
    next(error);
  }
});

const ttsSchema = z.object({
  text: z.string().min(1),
  emotion: z.string().optional(),
});

app.post('/api/v1/tts', async (req, res, next) => {
  try {
    if (!config.elevenlabsEnabled) {
      res.status(503).json({
        ok: false,
        error: 'TTS unavailable: set ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID in server .env',
      });
      return;
    }

    const payload = ttsSchema.parse(req.body);
    const tts = await synthesizeSpeech(payload.text, payload.emotion);
    res.json({
      ok: true,
      emotion: normalizeEmotion(payload.emotion),
      ...tts,
    });
  } catch (error) {
    next(error);
  }
});

app.use((error: unknown, _req: express.Request, res: express.Response, _next: express.NextFunction) => {
  const status = error instanceof HttpError ? error.status : error instanceof Error && error.message.startsWith('CORS blocked') ? 403 : 400;
  const message = error instanceof Error ? error.message : 'Unknown server error';
  res.status(status).json({ ok: false, error: message });
});

const bootstrap = async (): Promise<void> => {
  await memoryStore.init();
  if (!config.elevenlabsEnabled) {
    // eslint-disable-next-line no-console
    console.warn('[server] ElevenLabs not configured; /api/v1/tts will return 503');
  }
  app.listen(config.port, () => {
    // eslint-disable-next-line no-console
    console.log(`[server] listening on http://localhost:${config.port}`);
  });
};

bootstrap().catch((error) => {
  // eslint-disable-next-line no-console
  console.error('[server] failed to start', error);
  process.exit(1);
});
