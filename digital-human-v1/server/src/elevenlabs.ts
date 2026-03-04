import { config } from './config.js';
import { normalizeEmotion } from './emotion.js';

interface VoiceSettings {
  stability: number;
  similarity_boost: number;
  style: number;
  use_speaker_boost: boolean;
}

const byEmotion = (emotionRaw: string | undefined): VoiceSettings => {
  const emotion = normalizeEmotion(emotionRaw);

  switch (emotion) {
    case 'joy':
      return { stability: 0.42, similarity_boost: 0.78, style: 0.45, use_speaker_boost: true };
    case 'warm':
      return { stability: 0.5, similarity_boost: 0.8, style: 0.38, use_speaker_boost: true };
    case 'serious':
      return { stability: 0.68, similarity_boost: 0.75, style: 0.2, use_speaker_boost: true };
    case 'sad':
      return { stability: 0.62, similarity_boost: 0.74, style: 0.15, use_speaker_boost: true };
    case 'angry':
      return { stability: 0.7, similarity_boost: 0.72, style: 0.35, use_speaker_boost: true };
    case 'surprised':
      return { stability: 0.45, similarity_boost: 0.76, style: 0.48, use_speaker_boost: true };
    case 'neutral':
      return { stability: 0.58, similarity_boost: 0.74, style: 0.22, use_speaker_boost: true };
    case 'calm':
    default:
      return { stability: 0.6, similarity_boost: 0.78, style: 0.18, use_speaker_boost: true };
  }
};

export const synthesizeSpeech = async (text: string, emotion?: string): Promise<{ audioBase64: string; mimeType: string }> => {
  if (!config.elevenlabsEnabled) {
    throw new Error('ElevenLabs is not configured. Set ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID.');
  }

  const response = await fetch(
    `https://api.elevenlabs.io/v1/text-to-speech/${encodeURIComponent(
      config.elevenlabsVoiceId,
    )}/stream?output_format=mp3_44100_128`,
    {
      method: 'POST',
      headers: {
        'xi-api-key': config.elevenlabsApiKey,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        text,
        model_id: config.elevenlabsModelId,
        voice_settings: byEmotion(emotion),
      }),
    },
  );

  if (!response.ok) {
    const details = await response.text();
    throw new Error(`ElevenLabs TTS failed: ${response.status} ${details}`);
  }

  const audioBuffer = await response.arrayBuffer();
  const audioBase64 = Buffer.from(audioBuffer).toString('base64');
  return { audioBase64, mimeType: 'audio/mpeg' };
};
