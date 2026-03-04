import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';

type Role = 'system' | 'user' | 'assistant';

type Emotion = 'calm' | 'joy' | 'warm' | 'serious' | 'sad' | 'angry' | 'surprised' | 'neutral';
type PersonaKey = 'analyst' | 'coach' | 'rigorous';

interface ChatMessage {
  id: string;
  role: Role;
  text: string;
  emotion?: Emotion;
  ts: string;
}

interface MemoryHit {
  id: string;
  role: 'user' | 'assistant' | 'system';
  emotion?: Emotion;
  createdAt: string;
  preview: string;
}

interface PersonaProfile {
  id?: string;
  user_id?: string;
  persona_key?: PersonaKey;
  traits: string[];
  do_nots?: string[];
  response_style?: string;
  source_memory_count?: number;
  external_material_count?: number;
  train_reason?: string;
  status?: 'draft' | 'active' | 'rejected' | 'archived';
  profile_text?: string;
  model: string;
  version: number;
  created_at?: string;
  reviewed_at?: string;
  reviewed_by?: string;
  reject_reason?: string;
  activated_at?: string;
}

interface PersonaPreset {
  persona_key: PersonaKey;
  name: string;
  description: string;
  default?: boolean;
}

const API_BASE = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8787').replace(/\/$/, '');
const MEMO_API_BASE = (import.meta.env.VITE_MEMO_API_BASE_URL || 'http://localhost:8000').replace(/\/$/, '');
const DEFAULT_PRESETS: PersonaPreset[] = [
  { persona_key: 'analyst', name: 'Analyst', description: 'Structured analysis, conclusion first.', default: true },
  { persona_key: 'coach', name: 'Coach', description: 'Action oriented, execution and review focused.' },
  { persona_key: 'rigorous', name: 'Rigorous', description: 'Risk-aware and evidence-first responses.' },
];

const readPersonaText = (profile: PersonaProfile | null): string =>
  profile?.profile_text?.trim() || '';

const readPersonaStyle = (profile: PersonaProfile | null): string =>
  profile?.response_style?.trim() || '';

const readPersonaDoNots = (profile: PersonaProfile | null): string[] =>
  Array.isArray(profile?.do_nots) ? profile?.do_nots : [];

interface ToolFileMeta {
  filename: string;
  mime_type: string;
  url: string;
}

interface AudioToolResult {
  transcript: string;
  summary: string;
  memory_ingested: boolean;
  file: ToolFileMeta;
}

interface DocumentToolResult {
  summary: string;
  raw_text_preview: string;
  memory_ingested: boolean;
  file: ToolFileMeta;
}

const emotionColors: Record<Emotion, string> = {
  calm: '#3b82f6',
  joy: '#f59e0b',
  warm: '#ef4444',
  serious: '#334155',
  sad: '#6366f1',
  angry: '#dc2626',
  surprised: '#06b6d4',
  neutral: '#64748b',
};

const uid = (): string => `${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;

const findClientSecret = (session: Record<string, unknown>): string => {
  const direct = session?.client_secret as Record<string, unknown> | undefined;
  if (direct && typeof direct.value === 'string' && direct.value.trim()) {
    return direct.value;
  }

  const fallback = session?.value;
  if (typeof fallback === 'string' && fallback.trim()) {
    return fallback;
  }

  throw new Error('Cannot find client secret in server response.');
};

const parseAssistantPayload = (rawText: string): { response: string; emotion: Emotion } => {
  const trimmed = rawText.trim();
  if (!trimmed) return { response: '', emotion: 'calm' };

  const fenced = trimmed.match(/```json\s*([\s\S]+?)\s*```/i);
  const candidate = fenced ? fenced[1] : trimmed;
  const objectMatch = candidate.match(/\{[\s\S]*\}/);
  const jsonText = objectMatch ? objectMatch[0] : candidate;

  try {
    const parsed = JSON.parse(jsonText) as { response?: unknown; emotion?: unknown };
    const response = typeof parsed.response === 'string' ? parsed.response.trim() : '';
    const emotionRaw = typeof parsed.emotion === 'string' ? parsed.emotion.trim().toLowerCase() : 'calm';
    const emotion = (Object.keys(emotionColors).includes(emotionRaw) ? emotionRaw : 'calm') as Emotion;
    if (response) return { response, emotion };
  } catch {
    // Ignore parsing failure and fallback to plain text.
  }

  return { response: trimmed, emotion: 'calm' };
};

const extractFinalText = (response: unknown): string => {
  if (!response || typeof response !== 'object') return '';
  const r = response as Record<string, unknown>;

  if (typeof r.output_text === 'string') {
    return r.output_text;
  }

  const outputs = Array.isArray(r.output) ? (r.output as Array<Record<string, unknown>>) : [];
  const chunks: string[] = [];

  for (const item of outputs) {
    if (typeof item.text === 'string') chunks.push(item.text);
    const content = Array.isArray(item.content) ? (item.content as Array<Record<string, unknown>>) : [];
    for (const part of content) {
      if (typeof part.text === 'string') chunks.push(part.text);
      if (typeof part.transcript === 'string') chunks.push(part.transcript);
    }
  }

  return chunks.join('').trim();
};

const AvatarFace: React.FC<{
  emotion: Emotion;
  listening: boolean;
  speaking: boolean;
  audioLevel: number;
}> = ({ emotion, listening, speaking, audioLevel }) => {
  const mouthOpen = speaking ? Math.min(1, Math.max(0.08, audioLevel * 2.5)) : listening ? 0.12 : 0.08;
  const ringClass = listening ? 'avatar-ring avatar-ring-listening' : speaking ? 'avatar-ring avatar-ring-speaking' : 'avatar-ring';

  return (
    <div className="avatar-wrap">
      <div className={ringClass} style={{ '--ring-color': emotionColors[emotion] } as React.CSSProperties}>
        <div className="avatar-head" style={{ '--face-color': emotionColors[emotion] } as React.CSSProperties}>
          <div className="avatar-eyes">
            <span className="eye" />
            <span className="eye" />
          </div>
          <div className="mouth" style={{ transform: `scaleY(${mouthOpen})` }} />
        </div>
      </div>
      <div className="avatar-label">emotion: {emotion}</div>
    </div>
  );
};

const App: React.FC = () => {
  const [userId, setUserId] = useState('demo-user-001');
  const [queryHint, setQueryHint] = useState('');
  const [personaKey, setPersonaKey] = useState<PersonaKey>('analyst');
  const [personaPresets, setPersonaPresets] = useState<PersonaPreset[]>(DEFAULT_PRESETS);
  const [personaMissing, setPersonaMissing] = useState(false);
  const [adminToken, setAdminToken] = useState(import.meta.env.VITE_PERSONA_ADMIN_TOKEN || '');
  const [reviewQueue, setReviewQueue] = useState<PersonaProfile[]>([]);
  const [reviewBusy, setReviewBusy] = useState(false);
  const [status, setStatus] = useState('idle');
  const [connected, setConnected] = useState(false);
  const [connecting, setConnecting] = useState(false);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [memoryHits, setMemoryHits] = useState<MemoryHit[]>([]);
  const [personaProfile, setPersonaProfile] = useState<PersonaProfile | null>(null);
  const [personaBusy, setPersonaBusy] = useState(false);
  const [liveUserText, setLiveUserText] = useState('');
  const [liveAssistantText, setLiveAssistantText] = useState('');
  const [lastUserTranscript, setLastUserTranscript] = useState('');
  const [emotion, setEmotion] = useState<Emotion>('calm');
  const [listening, setListening] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [audioLevel, setAudioLevel] = useState(0);
  const [manualText, setManualText] = useState('');
  const [manualMemory, setManualMemory] = useState('');
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [audioBusy, setAudioBusy] = useState(false);
  const [audioResult, setAudioResult] = useState<AudioToolResult | null>(null);
  const [docFile, setDocFile] = useState<File | null>(null);
  const [docBusy, setDocBusy] = useState(false);
  const [docResult, setDocResult] = useState<DocumentToolResult | null>(null);
  const [autoSyncTranscriptToMemo, setAutoSyncTranscriptToMemo] = useState(true);
  const [lastMemoSyncAt, setLastMemoSyncAt] = useState('');

  const pcRef = useRef<RTCPeerConnection | null>(null);
  const dcRef = useRef<RTCDataChannel | null>(null);
  const micRef = useRef<MediaStream | null>(null);
  const assistantDraftRef = useRef('');
  const lastUserTurnRef = useRef('');
  const audioContextRef = useRef<AudioContext | null>(null);
  const rafRef = useRef<number | null>(null);

  const pushMessage = useCallback((role: Role, text: string, nextEmotion?: Emotion) => {
    const clean = text.trim();
    if (!clean) return;
    setMessages((prev) => [{ id: uid(), role, text: clean, emotion: nextEmotion, ts: new Date().toISOString() }, ...prev]);
  }, []);

  const stopMeter = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    setAudioLevel(0);
  }, []);

  const playTts = useCallback(
    async (text: string, emo: Emotion) => {
      const ttsRes = await fetch(`${API_BASE}/api/v1/tts`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, emotion: emo }),
      });

      if (!ttsRes.ok) {
        const detail = await ttsRes.text();
        throw new Error(`TTS request failed: ${detail}`);
      }

      const ttsJson = (await ttsRes.json()) as { audioBase64: string; mimeType: string };
      const url = `data:${ttsJson.mimeType};base64,${ttsJson.audioBase64}`;
      const audio = new Audio(url);

      const audioContext = audioContextRef.current || new AudioContext();
      audioContextRef.current = audioContext;
      await audioContext.resume();

      const analyser = audioContext.createAnalyser();
      analyser.fftSize = 256;
      const source = audioContext.createMediaElementSource(audio);
      source.connect(analyser);
      analyser.connect(audioContext.destination);

      const data = new Uint8Array(analyser.fftSize);

      const tick = () => {
        analyser.getByteTimeDomainData(data);
        let sum = 0;
        for (let i = 0; i < data.length; i += 1) {
          const centered = (data[i] - 128) / 128;
          sum += centered * centered;
        }
        const rms = Math.sqrt(sum / data.length);
        setAudioLevel(Math.min(1, rms * 6));
        rafRef.current = requestAnimationFrame(tick);
      };

      setSpeaking(true);
      tick();

      await audio.play();
      await new Promise<void>((resolve) => {
        audio.onended = () => resolve();
        audio.onerror = () => resolve();
      });

      source.disconnect();
      analyser.disconnect();
      setSpeaking(false);
      stopMeter();
    },
    [stopMeter],
  );

  const handleRealtimeEvent = useCallback(
    async (event: Record<string, unknown>) => {
      const type = String(event.type || '');

      if (type === 'input_audio_buffer.speech_started') {
        setListening(true);
        setStatus('listening');
        return;
      }

      if (type === 'input_audio_buffer.speech_stopped') {
        setListening(false);
        setStatus('thinking');
        return;
      }

      if (type === 'conversation.item.input_audio_transcription.completed') {
        const transcript = typeof event.transcript === 'string' ? event.transcript.trim() : '';
        if (transcript) {
          lastUserTurnRef.current = transcript;
          setLastUserTranscript(transcript);
          setLiveUserText(transcript);
          pushMessage('user', transcript);
        }
        return;
      }

      if (type === 'response.output_text.delta' || type === 'response.text.delta' || type === 'response.audio_transcript.delta') {
        const delta = typeof event.delta === 'string' ? event.delta : '';
        if (delta) {
          assistantDraftRef.current += delta;
          setLiveAssistantText(assistantDraftRef.current);
          setStatus('responding');
        }
        return;
      }

      if (type === 'response.done') {
        const response = event.response;
        const finalRaw = extractFinalText(response) || assistantDraftRef.current;
        assistantDraftRef.current = '';
        setLiveAssistantText('');

        if (!finalRaw.trim()) {
          setStatus('ready');
          return;
        }

        const parsed = parseAssistantPayload(finalRaw);
        const nextEmotion = parsed.emotion;
        setEmotion(nextEmotion);
        pushMessage('assistant', parsed.response, nextEmotion);

        if (lastUserTurnRef.current || parsed.response) {
          fetch(`${API_BASE}/api/v1/memory/upsert-turn`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              userId,
              userText: lastUserTurnRef.current,
              assistantText: parsed.response,
              emotion: nextEmotion,
            }),
          }).catch(() => undefined);
        }

        if (autoSyncTranscriptToMemo && lastUserTurnRef.current) {
          void fetch(`${MEMO_API_BASE}/tools/ingest-transcript`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              user_id: userId,
              session_id: userId,
              user_text: lastUserTurnRef.current,
              assistant_text: parsed.response,
              emotion: nextEmotion,
              source: 'digital-human-v1',
            }),
          })
            .then(async (response) => {
              if (!response.ok) {
                const detail = await response.text();
                throw new Error(detail || `HTTP ${response.status}`);
              }
              setLastMemoSyncAt(new Date().toISOString());
            })
            .catch((error) => {
              const message = error instanceof Error ? error.message : 'unknown error';
              pushMessage('system', `Memo sync failed: ${message}`);
            });
        }

        setStatus('synthesizing');
        await playTts(parsed.response, nextEmotion);
        setStatus('ready');
        setLiveUserText('');
        lastUserTurnRef.current = '';
        return;
      }

      if (type === 'error') {
        const message = typeof event.message === 'string' ? event.message : 'realtime error';
        setStatus(`error: ${message}`);
      }
    },
    [autoSyncTranscriptToMemo, playTts, pushMessage, userId],
  );

  const disconnect = useCallback(() => {
    dcRef.current?.close();
    pcRef.current?.close();
    micRef.current?.getTracks().forEach((track) => track.stop());

    dcRef.current = null;
    pcRef.current = null;
    micRef.current = null;

    stopMeter();
    setListening(false);
    setConnected(false);
    setStatus('disconnected');
  }, [stopMeter]);

  const connect = useCallback(async () => {
    if (!userId.trim()) {
      setStatus('userId is required');
      return;
    }

    setConnecting(true);
    setStatus('requesting session');

    try {
      const tokenRes = await fetch(`${API_BASE}/api/v1/realtime/client-secret`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ userId: userId.trim(), query: queryHint.trim() || undefined, personaKey }),
      });

      if (!tokenRes.ok) {
        const detail = await tokenRes.text();
        throw new Error(`server rejected session: ${detail}`);
      }

      const tokenJson = (await tokenRes.json()) as {
        ok: boolean;
        session: Record<string, unknown>;
        memoryHits: MemoryHit[];
        personaProfile?: PersonaProfile | null;
        personaMissing?: boolean;
      };

      setMemoryHits(tokenJson.memoryHits || []);
      setPersonaProfile(tokenJson.personaProfile || null);
      setPersonaMissing(Boolean(tokenJson.personaMissing ?? !tokenJson.personaProfile));
      const ephemeralToken = findClientSecret(tokenJson.session);

      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      micRef.current = stream;

      const pc = new RTCPeerConnection();
      stream.getTracks().forEach((track) => pc.addTrack(track, stream));

      const dc = pc.createDataChannel('oai-events');
      dc.onopen = () => {
        setStatus('connected');
      };
      dc.onmessage = (evt) => {
        try {
          const payload = JSON.parse(evt.data as string) as Record<string, unknown>;
          void handleRealtimeEvent(payload);
        } catch {
          // Ignore malformed events.
        }
      };

      pc.onconnectionstatechange = () => {
        if (pc.connectionState === 'connected') {
          setConnected(true);
          setStatus('ready');
        } else if (pc.connectionState === 'failed' || pc.connectionState === 'closed' || pc.connectionState === 'disconnected') {
          setConnected(false);
          setStatus(pc.connectionState);
        }
      };

      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);

      const sdpResponse = await fetch('https://api.openai.com/v1/realtime/calls', {
        method: 'POST',
        body: offer.sdp,
        headers: {
          Authorization: `Bearer ${ephemeralToken}`,
          'Content-Type': 'application/sdp',
          'OpenAI-Beta': 'realtime=v1',
        },
      });

      if (!sdpResponse.ok) {
        const detail = await sdpResponse.text();
        throw new Error(`openai sdp failed: ${detail}`);
      }

      const answer = {
        type: 'answer' as RTCSdpType,
        sdp: await sdpResponse.text(),
      };
      await pc.setRemoteDescription(answer);

      pcRef.current = pc;
      dcRef.current = dc;
      pushMessage('system', 'Realtime session started. Speak naturally, server-side VAD is enabled.');
    } catch (error) {
      const message = error instanceof Error ? error.message : 'connect failed';
      setStatus(message);
      disconnect();
    } finally {
      setConnecting(false);
    }
  }, [disconnect, handleRealtimeEvent, personaKey, pushMessage, queryHint, userId]);

  const sendManualText = useCallback(() => {
    const text = manualText.trim();
    if (!text) return;

    const dc = dcRef.current;
    if (!dc || dc.readyState !== 'open') {
      setStatus('data channel is not ready');
      return;
    }

    dc.send(
      JSON.stringify({
        type: 'conversation.item.create',
        item: {
          type: 'message',
          role: 'user',
          content: [{ type: 'input_text', text }],
        },
      }),
    );
    dc.send(JSON.stringify({ type: 'response.create' }));

    lastUserTurnRef.current = text;
    setLastUserTranscript(text);
    pushMessage('user', text);
    setManualText('');
    setStatus('manual text sent');
  }, [manualText, pushMessage]);

  const addManualMemory = useCallback(async () => {
    const content = manualMemory.trim();
    if (!content || !userId.trim()) return;

    const response = await fetch(`${API_BASE}/api/v1/memory/upsert`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        userId: userId.trim(),
        memories: [{ content, role: 'user', tags: ['manual'] }],
      }),
    });

    if (!response.ok) {
      const detail = await response.text();
      setStatus(`memory save failed: ${detail}`);
      return;
    }

    setManualMemory('');
    setStatus('memory saved');
  }, [manualMemory, userId]);

  const parseErrorDetail = useCallback(async (response: Response): Promise<string> => {
    try {
      const json = (await response.json()) as { detail?: unknown; error?: unknown };
      if (typeof json.detail === 'string' && json.detail.trim()) return json.detail;
      if (typeof json.error === 'string' && json.error.trim()) return json.error;
      if (json.detail && typeof json.detail === 'object') return JSON.stringify(json.detail);
      return `HTTP ${response.status}`;
    } catch {
      try {
        const text = await response.text();
        return text || `HTTP ${response.status}`;
      } catch {
        return `HTTP ${response.status}`;
      }
    }
  }, []);

  const isAdmin = useMemo(() => adminToken.trim().length > 0, [adminToken]);

  const fetchPersonaPresets = useCallback(async () => {
    try {
      const response = await fetch(`${API_BASE}/api/v1/persona/presets`);
      if (!response.ok) return;
      const json = (await response.json()) as { presets?: PersonaPreset[]; default_persona_key?: PersonaKey };
      if (Array.isArray(json.presets) && json.presets.length > 0) {
        setPersonaPresets(json.presets);
      } else {
        setPersonaPresets(DEFAULT_PRESETS);
      }
      if (json.default_persona_key) {
        setPersonaKey(json.default_persona_key);
      }
    } catch {
      setPersonaPresets(DEFAULT_PRESETS);
    }
  }, []);

  const refreshActivePersona = useCallback(async () => {
    const cleanUserId = userId.trim();
    if (!cleanUserId) {
      setPersonaProfile(null);
      setPersonaMissing(false);
      return;
    }
    try {
      const response = await fetch(
        `${API_BASE}/api/v1/persona/${encodeURIComponent(cleanUserId)}?personaKey=${encodeURIComponent(personaKey)}&status=active`,
      );
      if (!response.ok) {
        setPersonaProfile(null);
        setPersonaMissing(true);
        return;
      }
      const json = (await response.json()) as { profile?: PersonaProfile | null; persona_missing?: boolean };
      setPersonaProfile(json.profile || null);
      setPersonaMissing(Boolean(json.persona_missing ?? !json.profile));
    } catch {
      setPersonaProfile(null);
      setPersonaMissing(true);
    }
  }, [personaKey, userId]);

  const fetchReviewQueue = useCallback(async () => {
    if (!isAdmin || !userId.trim()) {
      setReviewQueue([]);
      return;
    }
    setReviewBusy(true);
    try {
      const response = await fetch(
        `${API_BASE}/api/v1/persona/review/queue?userId=${encodeURIComponent(userId.trim())}&personaKey=${encodeURIComponent(personaKey)}&limit=50`,
        {
          headers: { 'X-Admin-Token': adminToken.trim() },
        },
      );
      if (!response.ok) {
        throw new Error(await parseErrorDetail(response));
      }
      const json = (await response.json()) as { items?: PersonaProfile[] };
      setReviewQueue(Array.isArray(json.items) ? json.items : []);
    } catch (error) {
      const message = error instanceof Error ? error.message : 'load review queue failed';
      setStatus(`review queue error: ${message}`);
    } finally {
      setReviewBusy(false);
    }
  }, [adminToken, isAdmin, parseErrorDetail, personaKey, userId]);

  const approveDraft = useCallback(
    async (profileId: string) => {
      if (!isAdmin) return;
      const response = await fetch(`${API_BASE}/api/v1/persona/review/${encodeURIComponent(profileId)}/approve`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Admin-Token': adminToken.trim(),
        },
      });
      if (!response.ok) {
        throw new Error(await parseErrorDetail(response));
      }
    },
    [adminToken, isAdmin, parseErrorDetail],
  );

  const rejectDraft = useCallback(
    async (profileId: string, reason: string) => {
      if (!isAdmin) return;
      const response = await fetch(`${API_BASE}/api/v1/persona/review/${encodeURIComponent(profileId)}/reject`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-Admin-Token': adminToken.trim(),
        },
        body: JSON.stringify({ reason }),
      });
      if (!response.ok) {
        throw new Error(await parseErrorDetail(response));
      }
    },
    [adminToken, isAdmin, parseErrorDetail],
  );

  const syncTurnToMemoMemory = useCallback(
    async (userText: string, assistantText: string, emo: Emotion) => {
      const cleanUser = userText.trim();
      if (!cleanUser || !userId.trim()) return;

      const response = await fetch(`${MEMO_API_BASE}/tools/ingest-transcript`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          user_id: userId.trim(),
          session_id: userId.trim(),
          user_text: cleanUser,
          assistant_text: assistantText,
          emotion: emo,
          source: 'digital-human-v1',
        }),
      });

      if (!response.ok) {
        throw new Error(await parseErrorDetail(response));
      }

      setLastMemoSyncAt(new Date().toISOString());
    },
    [parseErrorDetail, userId],
  );

  const syncLastTranscriptNow = useCallback(async () => {
    if (!lastUserTranscript.trim()) {
      setStatus('no transcript available to sync');
      return;
    }
    try {
      await syncTurnToMemoMemory(lastUserTranscript, '', emotion);
      setStatus('last transcript synced to memo');
    } catch (error) {
      const message = error instanceof Error ? error.message : 'sync failed';
      setStatus(`memo sync failed: ${message}`);
    }
  }, [emotion, lastUserTranscript, syncTurnToMemoMemory]);

  const ingestAudioToMemory = useCallback(async () => {
    if (!audioFile) {
      setStatus('please select an audio file');
      return;
    }
    if (!userId.trim()) {
      setStatus('userId is required');
      return;
    }

    setAudioBusy(true);
    try {
      const formData = new FormData();
      formData.append('file', audioFile);
      formData.append('session_id', userId.trim());
      formData.append('ingest_memory', 'true');

      const response = await fetch(`${MEMO_API_BASE}/tools/transcribe-audio`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error(await parseErrorDetail(response));
      }

      const result = (await response.json()) as AudioToolResult;
      setAudioResult(result);
      setStatus('audio transcribed and summarized');
      pushMessage(
        'system',
        `Audio ingested: ${result.file.filename}\n${result.summary.slice(0, 220)}${result.summary.length > 220 ? '...' : ''}`,
      );
    } catch (error) {
      const message = error instanceof Error ? error.message : 'audio ingest failed';
      setStatus(`audio ingest failed: ${message}`);
    } finally {
      setAudioBusy(false);
    }
  }, [audioFile, parseErrorDetail, pushMessage, userId]);

  const summarizeDocumentToMemory = useCallback(async () => {
    if (!docFile) {
      setStatus('please select a document file');
      return;
    }
    if (!userId.trim()) {
      setStatus('userId is required');
      return;
    }

    setDocBusy(true);
    try {
      const formData = new FormData();
      formData.append('file', docFile);
      formData.append('session_id', userId.trim());
      formData.append('ingest_memory', 'true');

      const response = await fetch(`${MEMO_API_BASE}/tools/summarize-document`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error(await parseErrorDetail(response));
      }

      const result = (await response.json()) as DocumentToolResult;
      setDocResult(result);
      setStatus('document summarized and ingested');
      pushMessage(
        'system',
        `Document ingested: ${result.file.filename}\n${result.summary.slice(0, 220)}${result.summary.length > 220 ? '...' : ''}`,
      );
    } catch (error) {
      const message = error instanceof Error ? error.message : 'document ingest failed';
      setStatus(`document ingest failed: ${message}`);
    } finally {
      setDocBusy(false);
    }
  }, [docFile, parseErrorDetail, pushMessage, userId]);

  const trainPersonaNow = useCallback(async () => {
    if (!userId.trim()) {
      setStatus('userId is required');
      return;
    }

    setPersonaBusy(true);
    try {
      const response = await fetch(`${API_BASE}/api/v1/persona/train`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          userId: userId.trim(),
          sessionId: userId.trim(),
          force: true,
          personaKeys: [personaKey],
        }),
      });

      if (!response.ok) {
        const detail = await response.text();
        throw new Error(`train failed: ${detail}`);
      }

      const json = (await response.json()) as {
        ok: boolean;
        skipped?: boolean;
        reason?: string;
        jobs?: Array<{ persona_key?: string; status?: string; version?: number }>;
      };

      await refreshActivePersona();
      if (isAdmin) {
        await fetchReviewQueue();
      }
      const draftCount = Array.isArray(json.jobs) ? json.jobs.length : 0;
      if (json.skipped) {
        setStatus(`persona skipped: ${json.reason || 'unknown'}`);
      } else {
        setStatus(`train submitted: ${draftCount} draft(s) for ${personaKey}`);
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : 'persona train failed';
      setStatus(message);
    } finally {
      setPersonaBusy(false);
    }
  }, [fetchReviewQueue, isAdmin, personaKey, refreshActivePersona, userId]);

  const reviewApproveNow = useCallback(
    async (profileId: string) => {
      try {
        setReviewBusy(true);
        await approveDraft(profileId);
        await fetchReviewQueue();
        await refreshActivePersona();
        setStatus('draft approved and activated');
      } catch (error) {
        const message = error instanceof Error ? error.message : 'approve failed';
        setStatus(`approve failed: ${message}`);
      } finally {
        setReviewBusy(false);
      }
    },
    [approveDraft, fetchReviewQueue, refreshActivePersona],
  );

  const reviewRejectNow = useCallback(
    async (profileId: string) => {
      const reason = window.prompt('Reject reason', 'Not aligned with current style target') || 'rejected by admin';
      try {
        setReviewBusy(true);
        await rejectDraft(profileId, reason);
        await fetchReviewQueue();
        setStatus('draft rejected');
      } catch (error) {
        const message = error instanceof Error ? error.message : 'reject failed';
        setStatus(`reject failed: ${message}`);
      } finally {
        setReviewBusy(false);
      }
    },
    [fetchReviewQueue, rejectDraft],
  );

  useEffect(() => {
    void fetchPersonaPresets();
  }, [fetchPersonaPresets]);

  useEffect(() => {
    void refreshActivePersona();
  }, [refreshActivePersona]);

  useEffect(() => {
    if (isAdmin) {
      void fetchReviewQueue();
      return;
    }
    setReviewQueue([]);
  }, [fetchReviewQueue, isAdmin]);

  const statusColor = useMemo(() => {
    if (status.startsWith('error') || status.includes('failed')) return '#dc2626';
    if (status === 'ready' || status === 'connected') return '#16a34a';
    return '#0f172a';
  }, [status]);

  return (
    <div className="app">
      <header className="topbar">
        <div>
          <h1>Digital Human V1</h1>
          <p className="subtitle">Standalone app: realtime ear + memory brain + elevenlabs mouth</p>
        </div>
        <div className="status" style={{ color: statusColor }}>
          {status}
        </div>
      </header>

      <section className="controls card">
        <label>
          User ID
          <input value={userId} onChange={(e) => setUserId(e.target.value)} placeholder="e.g. u001" />
        </label>
        <label>
          Persona
          <select value={personaKey} onChange={(e) => setPersonaKey(e.target.value as PersonaKey)}>
            {personaPresets.map((preset) => (
              <option key={preset.persona_key} value={preset.persona_key}>
                {preset.name} ({preset.persona_key})
              </option>
            ))}
          </select>
        </label>
        <label>
          Memory query hint
          <input value={queryHint} onChange={(e) => setQueryHint(e.target.value)} placeholder="e.g. this week negotiation context" />
        </label>
        <label>
          Admin Token (optional)
          <input value={adminToken} onChange={(e) => setAdminToken(e.target.value)} placeholder="X-Admin-Token" />
        </label>
        <div className="button-row">
          <button onClick={connect} disabled={connecting || connected}>
            {connecting ? 'Connecting...' : 'Connect Realtime'}
          </button>
          <button className="ghost" onClick={disconnect} disabled={!connected && !connecting}>
            Disconnect
          </button>
        </div>
        <div className="memo-sync-box">
          <label className="inline-switch">
            <input
              type="checkbox"
              checked={autoSyncTranscriptToMemo}
              onChange={(e) => setAutoSyncTranscriptToMemo(e.target.checked)}
            />
            <span>Auto sync transcript to memo-main</span>
          </label>
          <button className="ghost" onClick={syncLastTranscriptNow}>
            Sync Last Transcript
          </button>
          <p className="muted">
            Memo API: {MEMO_API_BASE} {lastMemoSyncAt ? `| last sync ${new Date(lastMemoSyncAt).toLocaleTimeString()}` : ''}
          </p>
        </div>
      </section>

      <main className="grid">
        <section className="card avatar-panel">
          <AvatarFace emotion={emotion} listening={listening} speaking={speaking} audioLevel={audioLevel} />
          <div className="live-box">
            <div>
              <strong>Live user transcript</strong>
              <p>{liveUserText || '-'}</p>
            </div>
            <div>
              <strong>Live assistant stream</strong>
              <p>{liveAssistantText || '-'}</p>
            </div>
          </div>

          <div className="manual">
            <strong>Manual text fallback</strong>
            <textarea
              value={manualText}
              onChange={(e) => setManualText(e.target.value)}
              rows={3}
              placeholder="Type a message if mic is unavailable"
            />
            <button onClick={sendManualText} disabled={!connected}>
              Send Text
            </button>
          </div>
        </section>

        <section className="card memory-panel">
          <div className="memory-head">
            <h2>Memory Hits</h2>
            <span>{memoryHits.length}</span>
          </div>
          <div className="manual-memory" style={{ marginBottom: 12 }}>
            <strong>Persona Profile</strong>
            <p className="muted" style={{ marginTop: 6 }}>
              key: <code>{personaKey}</code> {personaMissing ? '| active persona missing (fallback mode)' : ''}
            </p>
            {personaProfile ? (
              <>
                <p className="muted" style={{ marginTop: 6 }}>
                  v{personaProfile.version} · {personaProfile.model} · status: {personaProfile.status || 'active'} ·{' '}
                  {new Date(personaProfile.activated_at || personaProfile.created_at || '').toLocaleString()}
                </p>
                <p style={{ marginTop: 6 }}>{readPersonaText(personaProfile)}</p>
                <p className="muted">style: {readPersonaStyle(personaProfile) || 'n/a'}</p>
                {Array.isArray(personaProfile.traits) && personaProfile.traits.length > 0 ? (
                  <p className="muted">traits: {personaProfile.traits.join(' | ')}</p>
                ) : null}
                {readPersonaDoNots(personaProfile).length > 0 ? (
                  <p className="muted">do_nots: {readPersonaDoNots(personaProfile).join(' | ')}</p>
                ) : null}
              </>
            ) : (
              <p className="muted" style={{ marginTop: 6 }}>
                No persona profile yet.
              </p>
            )}
            <button onClick={trainPersonaNow} disabled={personaBusy} style={{ marginTop: 8 }}>
              {personaBusy ? 'Submitting...' : 'Train Persona Now'}
            </button>

            {isAdmin ? (
              <div className="review-queue">
                <div className="memory-head">
                  <strong>Draft Queue</strong>
                  <button className="ghost" onClick={() => void fetchReviewQueue()} disabled={reviewBusy}>
                    Refresh
                  </button>
                </div>
                {reviewQueue.length === 0 ? (
                  <p className="muted">No draft in queue.</p>
                ) : (
                  reviewQueue.map((item) => (
                    <article key={item.id || `${item.user_id}-${item.persona_key}-${item.version}`} className="queue-item">
                      <div className="memory-meta">
                        <span>{item.persona_key}</span>
                        <span>v{item.version}</span>
                        <span>{item.status}</span>
                        <span>{new Date(item.created_at || '').toLocaleString()}</span>
                      </div>
                      <p>{readPersonaText(item) || '-'}</p>
                      <div className="queue-actions">
                        <button disabled={reviewBusy} onClick={() => item.id && void reviewApproveNow(item.id)}>
                          Approve
                        </button>
                        <button className="ghost" disabled={reviewBusy} onClick={() => item.id && void reviewRejectNow(item.id)}>
                          Reject
                        </button>
                      </div>
                    </article>
                  ))
                )}
              </div>
            ) : null}
          </div>
          <div className="memory-list"> 
            {memoryHits.length === 0 ? (
              <p className="muted">No memory loaded for this session.</p>
            ) : (
              memoryHits.map((item) => (
                <article key={item.id} className="memory-item">
                  <div className="memory-meta">
                    <span>{item.role}</span>
                    <span>{item.emotion || 'n/a'}</span>
                    <span>{new Date(item.createdAt).toLocaleString()}</span>
                  </div>
                  <p>{item.preview}</p>
                </article>
              ))
            )}
          </div>

          <div className="manual-memory">
            <strong>Add memory</strong>
            <textarea
              value={manualMemory}
              onChange={(e) => setManualMemory(e.target.value)}
              rows={3}
              placeholder="Store a long-term preference or business context"
            />
            <button onClick={addManualMemory}>Save Memory</button>
          </div>

          <div className="ingest-grid">
            <div className="ingest-card">
              <strong>Audio to Transcript to Memory</strong>
              <input
                type="file"
                accept=".mp3,.wav,.m4a,.aac,.ogg,audio/*"
                onChange={(e) => setAudioFile(e.target.files?.[0] || null)}
              />
              <p className="muted">{audioFile ? `Selected: ${audioFile.name}` : 'No audio file selected'}</p>
              <button onClick={ingestAudioToMemory} disabled={audioBusy || !audioFile}>
                {audioBusy ? 'Processing audio...' : 'Process Audio'}
              </button>
              {audioResult && (
                <div className="ingest-result">
                  <p className="muted">Memory ingested: {audioResult.memory_ingested ? 'yes' : 'no'}</p>
                  <details>
                    <summary>Transcript</summary>
                    <pre>{audioResult.transcript}</pre>
                  </details>
                  <details open>
                    <summary>Summary</summary>
                    <pre>{audioResult.summary}</pre>
                  </details>
                </div>
              )}
            </div>

            <div className="ingest-card">
              <strong>Document to Summary to Memory</strong>
              <input
                type="file"
                accept=".pdf,.doc,.docx,.txt,.md,text/*,application/pdf,application/msword,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                onChange={(e) => setDocFile(e.target.files?.[0] || null)}
              />
              <p className="muted">{docFile ? `Selected: ${docFile.name}` : 'No document file selected'}</p>
              <button onClick={summarizeDocumentToMemory} disabled={docBusy || !docFile}>
                {docBusy ? 'Summarizing document...' : 'Process Document'}
              </button>
              {docResult && (
                <div className="ingest-result">
                  <p className="muted">Memory ingested: {docResult.memory_ingested ? 'yes' : 'no'}</p>
                  <details open>
                    <summary>Summary</summary>
                    <pre>{docResult.summary}</pre>
                  </details>
                  <details>
                    <summary>Extract Preview</summary>
                    <pre>{docResult.raw_text_preview}</pre>
                  </details>
                </div>
              )}
            </div>
          </div>
        </section>
      </main>

      <section className="card transcript-panel">
        <h2>Conversation</h2>
        <div className="message-list">
          {messages.length === 0 ? (
            <p className="muted">No turns yet. Connect and speak.</p>
          ) : (
            messages.map((msg) => (
              <article key={msg.id} className={`msg msg-${msg.role}`}>
                <div className="msg-head">
                  <span>{msg.role}</span>
                  <span>{msg.emotion || '-'}</span>
                  <span>{new Date(msg.ts).toLocaleTimeString()}</span>
                </div>
                <p>{msg.text}</p>
              </article>
            ))
          )}
        </div>
      </section>
    </div>
  );
};

export default App;

