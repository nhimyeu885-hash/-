import { EMOTION_TAGS } from './emotion.js';
import { MemoryRecord, PersonaProfile } from './types.js';

const clampText = (text: string, max = 180): string => {
  if (text.length <= max) return text;
  return `${text.slice(0, max)}...`;
};

const pickProfileText = (profile: PersonaProfile): string =>
  String(profile.profile_text || profile.profileText || '').trim();

const pickResponseStyle = (profile: PersonaProfile): string =>
  String(profile.response_style || profile.responseStyle || '').trim();

const pickDoNots = (profile: PersonaProfile): string[] => {
  if (Array.isArray(profile.do_nots)) return profile.do_nots.map((item) => String(item));
  if (Array.isArray(profile.doNots)) return profile.doNots.map((item) => String(item));
  return [];
};

const pickMemoryCount = (profile: PersonaProfile): number => {
  if (Number.isFinite(profile.source_memory_count)) return Number(profile.source_memory_count);
  if (Number.isFinite(profile.sourceMemoryCount)) return Number(profile.sourceMemoryCount);
  return 0;
};

const pickExternalCount = (profile: PersonaProfile): number => {
  if (Number.isFinite(profile.external_material_count)) return Number(profile.external_material_count);
  if (Number.isFinite(profile.externalMaterialCount)) return Number(profile.externalMaterialCount);
  return 0;
};

const pickProfileTs = (profile: PersonaProfile): string =>
  String(profile.activated_at || profile.created_at || profile.lastTrainedAt || '').trim();

const personaSection = (profile: PersonaProfile | null, personaKey: string, personaMissing: boolean): string => {
  if (!profile) {
    return [
      `personaKey: ${personaKey}`,
      `personaMissing: ${personaMissing}`,
      'mode: fallback',
      'style: use concise, practical Chinese response with clear structure',
    ].join('\n');
  }

  const traits = Array.isArray(profile.traits) && profile.traits.length > 0 ? profile.traits.join(' | ') : 'n/a';
  const doNots = pickDoNots(profile);
  const profileText = pickProfileText(profile);
  const responseStyle = pickResponseStyle(profile);
  const activeAt = pickProfileTs(profile);

  return [
    `personaKey: ${String(profile.persona_key || profile.personaKey || personaKey)}`,
    `status: ${String(profile.status || 'active')}`,
    `personaMissing: ${personaMissing}`,
    `profileText: ${profileText || 'n/a'}`,
    `responseStyle: ${responseStyle || 'n/a'}`,
    `traits: ${traits}`,
    `doNots: ${doNots.length > 0 ? doNots.join(' | ') : 'n/a'}`,
    `activatedAt: ${activeAt || 'n/a'}`,
    `memoryCount: ${pickMemoryCount(profile)}`,
    `externalMaterialCount: ${pickExternalCount(profile)}`,
  ].join('\n');
};

export const buildRealtimeInstructions = (
  memories: MemoryRecord[],
  profile: PersonaProfile | null,
  options?: { personaKey?: string; personaMissing?: boolean },
): string => {
  const personaKey = String(options?.personaKey || profile?.persona_key || profile?.personaKey || 'analyst');
  const personaMissing = Boolean(options?.personaMissing ?? !profile);
  const memorySection =
    memories.length === 0
      ? '- no memory available'
      : memories
          .map((item, index) => {
            const emotion = item.emotion ? ` | emotion=${item.emotion}` : '';
            return `${index + 1}. [${item.createdAt}] ${item.role}${emotion}: ${clampText(item.content)}`;
          })
          .join('\n');

  return [
    'You are a Chinese-speaking digital business research companion.',
    'Understand user emotion from wording and speaking style.',
    'Always respond in strict JSON and no extra text.',
    'JSON schema: {"response":"string","emotion":"one_of_allowed_tags"}.',
    `Allowed emotion tags: ${EMOTION_TAGS.join(', ')}.`,
    'response should be concise, practical, and no longer than 120 Chinese characters.',
    'If uncertain, use emotion="calm".',
    'Use memory context only when relevant and do not hallucinate.',
    '',
    'Persona profile:',
    personaSection(profile, personaKey, personaMissing),
    '',
    'Memory context:',
    memorySection,
  ].join('\n');
};
