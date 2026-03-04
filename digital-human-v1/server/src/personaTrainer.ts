import { config } from './config.js';
import { MemoryStore } from './memoryStore.js';
import { buildPersonaDraft } from './personaBuilder.js';
import { PersonaStore } from './personaStore.js';
import { PersonaProfile, PersonaTrainResult } from './types.js';

interface TrainOptions {
  force?: boolean;
  reason?: string;
}

export class PersonaTrainer {
  private readonly memoryStore: MemoryStore;
  private readonly personaStore: PersonaStore;
  private readonly dirtyUsers = new Set<string>();
  private readonly debounceTimers = new Map<string, NodeJS.Timeout>();
  private readonly runningUsers = new Set<string>();
  private interval: NodeJS.Timeout | null = null;

  constructor(memoryStore: MemoryStore, personaStore: PersonaStore) {
    this.memoryStore = memoryStore;
    this.personaStore = personaStore;
  }

  start(): void {
    if (!config.personaAutoTrainEnabled || this.interval) return;
    const intervalMs = Math.max(5_000, config.personaAutoTrainIntervalMs);
    this.interval = setInterval(() => {
      void this.flushDirtyUsers();
    }, intervalMs);
  }

  stop(): void {
    if (this.interval) {
      clearInterval(this.interval);
      this.interval = null;
    }

    for (const timer of this.debounceTimers.values()) {
      clearTimeout(timer);
    }
    this.debounceTimers.clear();
  }

  markDirty(userId: string): void {
    if (!userId.trim()) return;
    this.dirtyUsers.add(userId);

    if (!config.personaAutoTrainEnabled) return;

    const previous = this.debounceTimers.get(userId);
    if (previous) clearTimeout(previous);

    const debounceMs = Math.max(500, config.personaAutoTrainDebounceMs);
    const timer = setTimeout(() => {
      this.debounceTimers.delete(userId);
      void this.trainNow(userId, { reason: 'debounce' });
    }, debounceMs);
    this.debounceTimers.set(userId, timer);
  }

  async getProfile(userId: string): Promise<PersonaProfile | null> {
    return this.personaStore.getProfile(userId);
  }

  async trainNow(userId: string, options: TrainOptions = {}): Promise<PersonaTrainResult> {
    const cleanUserId = userId.trim();
    if (!cleanUserId) {
      throw new Error('userId is required');
    }

    if (this.runningUsers.has(cleanUserId)) {
      const profile = await this.personaStore.getProfile(cleanUserId);
      if (!profile) {
        throw new Error('training already in progress and no existing profile yet');
      }
      return { profile, skipped: true, reason: 'already-running' };
    }

    this.runningUsers.add(cleanUserId);
    try {
      const fullRecords = await this.memoryStore.listUserRecords(cleanUserId);
      if (fullRecords.length === 0) {
        const profile = await this.personaStore.getProfile(cleanUserId);
        if (!profile) {
          throw new Error('no memories found for this user');
        }
        return { profile, skipped: true, reason: 'no-memory' };
      }

      const existing = await this.personaStore.getByUser(cleanUserId);
      const previousCount = existing?.lastProcessedCount || 0;
      const delta = Math.max(0, fullRecords.length - previousCount);

      if (!options.force && existing && delta < Math.max(1, config.personaTrainMinDelta)) {
        return {
          profile: existing.profile,
          skipped: true,
          reason: `delta-too-small:${delta}`,
        };
      }

      const trainingSet = fullRecords.slice(-Math.max(20, config.personaTrainMaxMemories));
      const built = await buildPersonaDraft(trainingSet);
      const lastMemoryAt = fullRecords[fullRecords.length - 1]?.createdAt || null;
      const now = new Date().toISOString();

      const profile: PersonaProfile = {
        userId: cleanUserId,
        profileText: built.draft.profileText,
        traits: built.draft.traits,
        doNots: built.draft.doNots,
        responseStyle: built.draft.responseStyle,
        sourceMemoryCount: fullRecords.length,
        lastMemoryAt,
        lastTrainedAt: now,
        model: built.model,
        version: (existing?.profile.version || 0) + 1,
      };

      await this.personaStore.upsert({
        userId: cleanUserId,
        profile,
        lastProcessedCount: fullRecords.length,
      });

      this.dirtyUsers.delete(cleanUserId);
      return {
        profile,
        skipped: false,
        reason: options.reason || (built.usedFallback ? 'trained-fallback' : 'trained'),
      };
    } finally {
      this.runningUsers.delete(cleanUserId);
    }
  }

  private async flushDirtyUsers(): Promise<void> {
    const users = Array.from(this.dirtyUsers);
    for (const userId of users) {
      try {
        const result = await this.trainNow(userId, { reason: 'interval' });
        if (!result.skipped) {
          this.dirtyUsers.delete(userId);
        }
      } catch {
        // Keep dirty for next retry.
      }
    }
  }
}
