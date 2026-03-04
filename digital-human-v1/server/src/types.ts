export type EmotionTag =
  | 'calm'
  | 'joy'
  | 'warm'
  | 'serious'
  | 'sad'
  | 'angry'
  | 'surprised'
  | 'neutral';

export type MemoryRole = 'user' | 'assistant' | 'system';
export type PersonaKey = 'analyst' | 'coach' | 'rigorous';

export interface MemoryRecord {
  id: string;
  userId: string;
  role: MemoryRole;
  content: string;
  emotion?: EmotionTag;
  tags: string[];
  createdAt: string;
}

export interface PersonaProfile {
  id?: string;
  user_id?: string;
  userId?: string;
  persona_key?: PersonaKey | string;
  personaKey?: PersonaKey | string;
  version: number;
  status?: 'draft' | 'active' | 'rejected' | 'archived' | string;
  profile_text?: string;
  profileText?: string;
  traits: string[];
  do_nots?: string[];
  doNots?: string[];
  response_style?: string;
  responseStyle?: string;
  source_memory_count?: number;
  sourceMemoryCount?: number;
  external_material_count?: number;
  externalMaterialCount?: number;
  train_reason?: string;
  model: string;
  created_at?: string;
  reviewed_at?: string | null;
  reviewedBy?: string | null;
  reviewed_by?: string | null;
  reject_reason?: string | null;
  activated_at?: string | null;
  lastMemoryAt?: string | null;
  lastTrainedAt?: string;
}

export interface PersonaProfileDraft {
  profileText: string;
  traits: string[];
  doNots: string[];
  responseStyle: string;
}

export interface PersonaTrainResult {
  profile: PersonaProfile;
  skipped: boolean;
  reason: string;
}
