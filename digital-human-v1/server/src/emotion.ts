import { EmotionTag } from './types.js';

export const EMOTION_TAGS: EmotionTag[] = [
  'calm',
  'joy',
  'warm',
  'serious',
  'sad',
  'angry',
  'surprised',
  'neutral',
];

const aliases: Record<string, EmotionTag> = {
  calm: 'calm',
  joy: 'joy',
  happy: 'joy',
  warm: 'warm',
  caring: 'warm',
  serious: 'serious',
  focused: 'serious',
  sad: 'sad',
  angry: 'angry',
  surprise: 'surprised',
  surprised: 'surprised',
  neutral: 'neutral',
};

export const normalizeEmotion = (value: string | undefined | null): EmotionTag => {
  if (!value) return 'calm';
  const normalized = value.trim().toLowerCase();
  return aliases[normalized] || 'calm';
};
