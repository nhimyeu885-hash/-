import dotenv from 'dotenv';
import path from 'node:path';

dotenv.config();

const env = process.env;

const requireString = (name: string, fallback?: string): string => {
  const value = (env[name] ?? fallback ?? '').trim();
  if (!value) {
    throw new Error(`Missing required env: ${name}`);
  }
  return value;
};

const optionalString = (name: string, fallback = ''): string =>
  (env[name] ?? fallback).trim();

const parseNumber = (name: string, fallback: number): number => {
  const value = env[name];
  if (!value) return fallback;
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return fallback;
  return parsed;
};

const parseBoolean = (name: string, fallback: boolean): boolean => {
  const value = (env[name] || '').trim().toLowerCase();
  if (!value) return fallback;
  if (value === '1' || value === 'true' || value === 'yes' || value === 'on') return true;
  if (value === '0' || value === 'false' || value === 'no' || value === 'off') return false;
  return fallback;
};

const parseOrigins = (value: string): string[] =>
  value
    .split(',')
    .map((item) => item.trim())
    .filter(Boolean);

export const config = {
  port: parseNumber('PORT', 8787),
  corsOrigins: parseOrigins(env.CORS_ORIGIN || 'http://localhost:5174'),
  memoApiBaseUrl: (env.MEMO_API_BASE_URL || 'http://localhost:8000').trim().replace(/\/$/, ''),
  memoAdminToken: optionalString('MEMO_ADMIN_TOKEN'),
  memoRequestTimeoutMs: parseNumber('MEMO_REQUEST_TIMEOUT_MS', 15_000),
  personaV2Enabled: parseBoolean('PERSONA_V2_ENABLED', true),
  defaultPersonaKey: (env.DEFAULT_PERSONA_KEY || 'analyst').trim(),
  openaiApiKey: requireString('OPENAI_API_KEY', ''),
  openaiRealtimeModel: (env.OPENAI_REALTIME_MODEL || 'gpt-realtime').trim(),
  openaiTranscribeModel: (env.OPENAI_TRANSCRIBE_MODEL || 'gpt-4o-mini-transcribe').trim(),
  elevenlabsApiKey: optionalString('ELEVENLABS_API_KEY'),
  elevenlabsVoiceId: optionalString('ELEVENLABS_VOICE_ID'),
  elevenlabsModelId: (env.ELEVENLABS_MODEL_ID || 'eleven_flash_v2_5').trim(),
  elevenlabsEnabled:
    optionalString('ELEVENLABS_API_KEY').length > 0 &&
    optionalString('ELEVENLABS_VOICE_ID').length > 0,
  memoryTopK: parseNumber('MEMORY_TOP_K', 8),
  memoryFile: path.resolve(process.cwd(), env.MEMORY_FILE || './data/memory.json'),
  personaFile: path.resolve(process.cwd(), env.PERSONA_FILE || './data/persona.json'),
  personaTrainModel: (env.PERSONA_TRAIN_MODEL || 'gpt-4o-mini').trim(),
  personaTrainTemperature: parseNumber('PERSONA_TRAIN_TEMPERATURE', 0.2),
  personaTrainMaxMemories: parseNumber('PERSONA_TRAIN_MAX_MEMORIES', 120),
  personaTrainMinDelta: parseNumber('PERSONA_TRAIN_MIN_DELTA', 6),
  personaAutoTrainEnabled: parseBoolean('PERSONA_AUTO_TRAIN_ENABLED', true),
  personaAutoTrainIntervalMs: parseNumber('PERSONA_AUTO_TRAIN_INTERVAL_MS', 120_000),
  personaAutoTrainDebounceMs: parseNumber('PERSONA_AUTO_TRAIN_DEBOUNCE_MS', 6_000),
};
