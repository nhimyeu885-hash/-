import { config } from './config.js';
import { MemoryRecord, PersonaProfileDraft } from './types.js';

const normalizeLine = (value: unknown): string =>
  String(value || '')
    .replace(/\s+/g, ' ')
    .trim();

const normalizeList = (value: unknown, limit: number): string[] => {
  if (!Array.isArray(value)) return [];
  const unique = new Set<string>();
  const result: string[] = [];
  for (const item of value) {
    const text = normalizeLine(item);
    if (!text || unique.has(text)) continue;
    unique.add(text);
    result.push(text);
    if (result.length >= limit) break;
  }
  return result;
};

const tryParseDraft = (raw: string): PersonaProfileDraft | null => {
  const fenced = raw.match(/```json\s*([\s\S]+?)\s*```/i);
  const candidate = fenced ? fenced[1] : raw;
  const objectMatch = candidate.match(/\{[\s\S]*\}/);
  const text = objectMatch ? objectMatch[0] : candidate;

  try {
    const parsed = JSON.parse(text) as Record<string, unknown>;
    const profileText = normalizeLine(parsed.profileText);
    const responseStyle = normalizeLine(parsed.responseStyle);
    const traits = normalizeList(parsed.traits, 8);
    const doNots = normalizeList(parsed.doNots, 8);

    if (!profileText) return null;
    return {
      profileText,
      responseStyle: responseStyle || '回答简洁、务实、可执行。',
      traits,
      doNots,
    };
  } catch {
    return null;
  }
};

const fallbackDraft = (memories: MemoryRecord[]): PersonaProfileDraft => {
  const recentUserTexts = memories
    .filter((item) => item.role === 'user')
    .slice(-20)
    .map((item) => normalizeLine(item.content))
    .filter(Boolean);

  const traitHints = memories
    .flatMap((item) => item.tags || [])
    .map((tag) => normalizeLine(tag))
    .filter(Boolean)
    .slice(0, 8);

  const profileText =
    recentUserTexts.length > 0
      ? `你是中文商业调研伙伴。要基于用户历史记忆保持一致风格，并优先给出可落地建议。近期关注：${recentUserTexts
          .slice(-3)
          .join('；')}`
      : '你是中文商业调研伙伴，回答需务实、清晰、可执行。';

  return {
    profileText,
    traits: traitHints,
    doNots: ['不要编造未出现的事实', '不要给出空泛结论'],
    responseStyle: '先结论后行动项，最多 3 条关键建议。',
  };
};

const buildPrompt = (memories: MemoryRecord[]): string => {
  const memoryLines =
    memories.length === 0
      ? '- no memory'
      : memories
          .map(
            (item, index) =>
              `${index + 1}. [${item.createdAt}] role=${item.role}${item.emotion ? ` emotion=${item.emotion}` : ''} content=${normalizeLine(item.content)}`,
          )
          .join('\n');

  return [
    '请基于下面记忆生成“数字人人格画像”，只输出 JSON，不要解释。',
    'JSON schema:',
    '{',
    '  "profileText": "string, 2-4句中文，描述该数字人的核心人格与业务关注点",',
    '  "traits": ["string"],',
    '  "doNots": ["string"],',
    '  "responseStyle": "string, 一句话说明输出风格"',
    '}',
    '要求：',
    '1) 只用记忆中可验证的信息，不要臆造背景。',
    '2) traits / doNots 各最多 8 条，避免重复。',
    '3) 用于商业调研场景，强调实用性。',
    '',
    '记忆片段：',
    memoryLines,
  ].join('\n');
};

export const buildPersonaDraft = async (
  memories: MemoryRecord[],
): Promise<{ draft: PersonaProfileDraft; model: string; usedFallback: boolean }> => {
  if (memories.length === 0) {
    return {
      draft: fallbackDraft(memories),
      model: 'fallback',
      usedFallback: true,
    };
  }

  const response = await fetch('https://api.openai.com/v1/chat/completions', {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${config.openaiApiKey}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      model: config.personaTrainModel,
      temperature: config.personaTrainTemperature,
      messages: [
        {
          role: 'system',
          content: '你是一个严格的结构化信息提炼助手。',
        },
        {
          role: 'user',
          content: buildPrompt(memories),
        },
      ],
    }),
  });

  if (!response.ok) {
    const details = await response.text();
    throw new Error(`Persona training failed: ${response.status} ${details}`);
  }

  const json = (await response.json()) as Record<string, unknown>;
  const choices = Array.isArray(json.choices) ? (json.choices as Array<Record<string, unknown>>) : [];
  const first = choices[0] || {};
  const message = (first.message as Record<string, unknown>) || {};
  const content = typeof message.content === 'string' ? message.content : '';
  const parsed = tryParseDraft(content);

  if (!parsed) {
    return {
      draft: fallbackDraft(memories),
      model: `${config.personaTrainModel}:fallback-parse`,
      usedFallback: true,
    };
  }

  return {
    draft: parsed,
    model: config.personaTrainModel,
    usedFallback: false,
  };
};
