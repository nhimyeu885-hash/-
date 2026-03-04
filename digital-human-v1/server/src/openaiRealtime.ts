import { config } from './config.js';

export const createRealtimeClientSecret = async (instructions: string): Promise<Record<string, unknown>> => {
  const response = await fetch('https://api.openai.com/v1/realtime/client_secrets', {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${config.openaiApiKey}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      session: {
        type: 'realtime',
        model: config.openaiRealtimeModel,
        modalities: ['text'],
        instructions,
        turn_detection: {
          type: 'server_vad',
          create_response: true,
          interrupt_response: true,
        },
        input_audio_transcription: {
          model: config.openaiTranscribeModel,
        },
      },
    }),
  });

  if (!response.ok) {
    const details = await response.text();
    throw new Error(`Failed to create realtime client secret: ${response.status} ${details}`);
  }

  return (await response.json()) as Record<string, unknown>;
};
