import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { PersonaProfile } from './types.js';

interface PersonaEntry {
  userId: string;
  profile: PersonaProfile;
  lastProcessedCount: number;
  updatedAt: string;
}

const parseEntries = (raw: string): PersonaEntry[] => {
  try {
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(Boolean) as PersonaEntry[];
  } catch {
    return [];
  }
};

export class PersonaStore {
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

  private async readAll(): Promise<PersonaEntry[]> {
    const raw = await readFile(this.filePath, 'utf-8');
    return parseEntries(raw);
  }

  private async writeAll(entries: PersonaEntry[]): Promise<void> {
    await writeFile(this.filePath, JSON.stringify(entries, null, 2), 'utf-8');
  }

  async getByUser(userId: string): Promise<PersonaEntry | null> {
    const all = await this.readAll();
    return all.find((item) => item.userId === userId) || null;
  }

  async getProfile(userId: string): Promise<PersonaProfile | null> {
    const entry = await this.getByUser(userId);
    return entry?.profile || null;
  }

  async upsert(params: { userId: string; profile: PersonaProfile; lastProcessedCount: number }): Promise<void> {
    const all = await this.readAll();
    const now = new Date().toISOString();
    const nextEntry: PersonaEntry = {
      userId: params.userId,
      profile: params.profile,
      lastProcessedCount: Math.max(0, Math.floor(params.lastProcessedCount)),
      updatedAt: now,
    };

    const index = all.findIndex((item) => item.userId === params.userId);
    if (index >= 0) {
      all[index] = nextEntry;
    } else {
      all.push(nextEntry);
    }

    await this.writeAll(all);
  }

  async setLastProcessedCount(userId: string, count: number): Promise<void> {
    const all = await this.readAll();
    const index = all.findIndex((item) => item.userId === userId);
    if (index < 0) return;
    all[index] = {
      ...all[index],
      lastProcessedCount: Math.max(0, Math.floor(count)),
      updatedAt: new Date().toISOString(),
    };
    await this.writeAll(all);
  }
}
