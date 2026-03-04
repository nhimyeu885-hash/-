import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { nanoid } from 'nanoid';
import { normalizeEmotion } from './emotion.js';
import { EmotionTag, MemoryRecord, MemoryRole } from './types.js';

const tokenize = (input: string): string[] => {
  const lowered = input.toLowerCase();
  const cleaned = lowered.replace(/[^\p{L}\p{N}\s]/gu, ' ');
  const words = cleaned
    .split(/\s+/g)
    .map((item) => item.trim())
    .filter((item) => item.length >= 2);

  if (words.length > 0) return words;

  const compact = lowered.replace(/\s+/g, '');
  const chars = Array.from(compact).filter((ch) => /[\p{L}\p{N}]/u.test(ch));
  return chars;
};

const parseJsonArray = (raw: string): MemoryRecord[] => {
  try {
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(Boolean) as MemoryRecord[];
  } catch {
    return [];
  }
};

export class MemoryStore {
  private readonly filePath: string;

  constructor(filePath: string) {
    this.filePath = filePath;
  }

  async init(): Promise<void> {
    const dir = path.dirname(this.filePath);
    await mkdir(dir, { recursive: true });
    try {
      await readFile(this.filePath, 'utf-8');
    } catch {
      await writeFile(this.filePath, '[]', 'utf-8');
    }
  }

  private async readAll(): Promise<MemoryRecord[]> {
    const raw = await readFile(this.filePath, 'utf-8');
    return parseJsonArray(raw);
  }

  private async writeAll(records: MemoryRecord[]): Promise<void> {
    await writeFile(this.filePath, JSON.stringify(records, null, 2), 'utf-8');
  }

  async addRecords(
    userId: string,
    records: Array<{ content: string; role?: MemoryRole; emotion?: string; tags?: string[] }>,
  ): Promise<MemoryRecord[]> {
    const existing = await this.readAll();
    const now = new Date().toISOString();

    const created: MemoryRecord[] = records
      .map((item) => item.content.trim())
      .filter((content) => content.length > 0)
      .map((content, index) => {
        const src = records[index];
        return {
          id: nanoid(),
          userId,
          role: src.role || 'user',
          content,
          emotion: src.emotion ? normalizeEmotion(src.emotion) : undefined,
          tags: Array.isArray(src.tags) ? src.tags.map((tag) => String(tag).trim()).filter(Boolean) : [],
          createdAt: now,
        } satisfies MemoryRecord;
      });

    if (created.length === 0) return [];
    const merged = [...existing, ...created];
    await this.writeAll(merged);
    return created;
  }

  async upsertTurn(params: {
    userId: string;
    userText: string;
    assistantText: string;
    emotion?: string;
  }): Promise<void> {
    const existing = await this.readAll();
    const now = new Date().toISOString();

    const next: MemoryRecord[] = [...existing];
    if (params.userText.trim()) {
      next.push({
        id: nanoid(),
        userId: params.userId,
        role: 'user',
        content: params.userText.trim(),
        tags: ['turn'],
        createdAt: now,
      });
    }

    if (params.assistantText.trim()) {
      next.push({
        id: nanoid(),
        userId: params.userId,
        role: 'assistant',
        content: params.assistantText.trim(),
        emotion: params.emotion ? normalizeEmotion(params.emotion) : undefined,
        tags: ['turn'],
        createdAt: now,
      });
    }

    await this.writeAll(next);
  }

  async search(userId: string, query: string, topK: number): Promise<MemoryRecord[]> {
    const all = await this.readAll();
    const scoped = all.filter((item) => item.userId === userId);
    if (scoped.length === 0) return [];

    const queryTokens = tokenize(query);

    const scored = scoped.map((item) => {
      const now = Date.now();
      const ageMs = Math.max(0, now - new Date(item.createdAt).getTime());
      const ageHours = ageMs / 3_600_000;
      const recencyBoost = 1 / (1 + ageHours / 24);

      if (queryTokens.length === 0) {
        return { item, score: recencyBoost };
      }

      const itemTokens = new Set(tokenize(`${item.content} ${item.tags.join(' ')}`));
      let overlap = 0;
      for (const token of queryTokens) {
        if (itemTokens.has(token)) overlap += 1;
      }

      const relevance = overlap / queryTokens.length;
      const roleBoost = item.role === 'assistant' ? 0.05 : 0;
      const score = relevance * 2 + recencyBoost + roleBoost;
      return { item, score };
    });

    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, Math.max(1, topK)).map((entry) => entry.item);
  }

  async listUserRecords(userId: string, limit?: number): Promise<MemoryRecord[]> {
    const all = await this.readAll();
    const scoped = all.filter((item) => item.userId === userId);
    if (!Number.isFinite(limit) || !limit || limit <= 0 || scoped.length <= limit) {
      return scoped;
    }
    return scoped.slice(scoped.length - limit);
  }
}
