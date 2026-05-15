import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { DEFAULT_MODEL } from "../agents/defaults.js";
import type { SessionEntry } from "../config/sessions.js";
import type { OpenClawConfig } from "../config/types.openclaw.js";
import {
  toSessionDisplayRows,
  resolveSessionDisplayDefaults,
  resolveSessionDisplayModel,
  formatSessionKeyCell,
  formatSessionAgeCell,
  formatSessionModelCell,
  formatSessionFlagsCell,
  SESSION_KEY_PAD,
  SESSION_MODEL_PAD,
} from "./sessions-table.js";
import type { SessionDisplayRow } from "./sessions-table.js";

// Mock the theme module as requested by memory conventions to avoid chalk dependency issues
vi.mock("../terminal/theme.js", () => ({
  theme: {
    accent: (s: string) => `[accent]${s}[/accent]`,
    muted: (s: string) => `[muted]${s}[/muted]`,
    info: (s: string) => `[info]${s}[/info]`,
  },
}));

// Mock model selection to avoid complex config resolution logic dependency
vi.mock("../agents/model-selection.js", () => ({
  resolveConfiguredModelRef: vi.fn(({ cfg }) => {
    if (cfg?.agents?.defaults?.model) {
      return { model: cfg.agents.defaults.model };
    }
    return { model: DEFAULT_MODEL };
  }),
}));

vi.mock("../gateway/session-utils.js", () => ({
  resolveSessionModelRef: vi.fn((_cfg, row) => {
    if (row.modelOverride) {
      return { model: row.modelOverride };
    }
    if (row.model) {
      return { model: row.model };
    }
    return { model: null };
  }),
}));

describe("sessions-table formatting", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2024-01-01T12:00:00Z"));
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.clearAllMocks();
  });

  describe("toSessionDisplayRows", () => {
    it("should transform session entries to display rows and sort by updatedAt desc", () => {
      const now = Date.now();
      const store: Record<string, SessionEntry> = {
        "agent:test-1": {
          updatedAt: now - 10000,
          sessionId: "sess-1",
          model: "gpt-4",
          inputTokens: 10,
        } as SessionEntry,
        "agent:test-2": {
          updatedAt: now - 5000,
          sessionId: "sess-2",
          thinkingLevel: "high",
        } as SessionEntry,
        "agent:test-3": {
          // No updatedAt
        } as SessionEntry,
      };

      const rows = toSessionDisplayRows(store);

      expect(rows).toHaveLength(3);

      // Sorted by updatedAt desc: test-2 (now-5k), test-1 (now-10k), test-3 (0)
      expect(rows[0].key).toBe("agent:test-2");
      expect(rows[1].key).toBe("agent:test-1");
      expect(rows[2].key).toBe("agent:test-3");

      expect(rows[0].ageMs).toBe(5000);
      expect(rows[0].thinkingLevel).toBe("high");

      expect(rows[1].ageMs).toBe(10000);
      expect(rows[1].model).toBe("gpt-4");
      expect(rows[1].inputTokens).toBe(10);

      expect(rows[2].ageMs).toBe(null);
    });
  });

  describe("resolveSessionDisplayDefaults", () => {
    it("should resolve defaults from config", () => {
      const cfg = {
        agents: {
          defaults: {
            model: "claude-3",
          },
        },
      };

      // Without overrides
      const defaultsEmpty = resolveSessionDisplayDefaults({} as unknown as OpenClawConfig);
      expect(defaultsEmpty.model).toBe(DEFAULT_MODEL);

      // With overrides
      const defaults = resolveSessionDisplayDefaults(cfg as unknown as OpenClawConfig);
      expect(defaults.model).toBe("claude-3");
    });
  });

  describe("resolveSessionDisplayModel", () => {
    it("should resolve model from row and config", () => {
      const cfg = {} as unknown as OpenClawConfig;
      const defaults = { model: "default-model" };

      expect(
        resolveSessionDisplayModel(cfg, { key: "agent:test", model: "row-model" }, defaults),
      ).toBe("row-model");

      expect(resolveSessionDisplayModel(cfg, { key: "agent:test" }, defaults)).toBe(
        "default-model",
      );

      expect(
        resolveSessionDisplayModel(
          cfg,
          { key: "agent:test", modelOverride: "overridden-model" },
          defaults,
        ),
      ).toBe("overridden-model");
    });
  });

  describe("formatSessionKeyCell", () => {
    it("should pad short keys", () => {
      const result = formatSessionKeyCell("short", false);
      expect(result).toBe("short" + " ".repeat(SESSION_KEY_PAD - 5));
      expect(result.length).toBe(SESSION_KEY_PAD);
    });

    it("should truncate long keys", () => {
      const longKey = "this-is-a-very-long-session-key-that-exceeds-pad";
      const result = formatSessionKeyCell(longKey, false);
      expect(result).toContain("...");
      expect(result.length).toBe(SESSION_KEY_PAD);
    });

    it("should apply rich formatting", () => {
      const result = formatSessionKeyCell("key", true);
      expect(result).toMatch(/^\[accent\]key\s+\[\/accent\]$/);
    });
  });

  describe("formatSessionAgeCell", () => {
    it("should format valid age", () => {
      const now = Date.now();
      const past = now - 5 * 60 * 1000; // 5 mins ago
      const result = formatSessionAgeCell(past, false);
      expect(result).toMatch(/^5m ago\s*$/);
    });

    it("should return unknown for null", () => {
      const result = formatSessionAgeCell(null, false);
      expect(result).toMatch(/^unknown\s*$/);
    });

    it("should apply rich formatting", () => {
      const result = formatSessionAgeCell(null, true);
      expect(result).toMatch(/^\[muted\]unknown\s+\[\/muted\]$/);
    });
  });

  describe("formatSessionModelCell", () => {
    it("should format model string and pad", () => {
      const result = formatSessionModelCell("gpt-4", false);
      expect(result).toBe("gpt-4" + " ".repeat(SESSION_MODEL_PAD - 5));
    });

    it("should fallback to unknown", () => {
      const result = formatSessionModelCell(null, false);
      expect(result).toMatch(/^unknown\s*$/);
    });

    it("should apply rich formatting", () => {
      const result = formatSessionModelCell("gpt-4", true);
      expect(result).toMatch(/^\[info\]gpt-4\s+\[\/info\]$/);
    });
  });

  describe("formatSessionFlagsCell", () => {
    it("should format active flags separated by spaces", () => {
      const row: Partial<SessionDisplayRow> = {
        thinkingLevel: "high",
        systemSent: true,
        abortedLastRun: true,
        sessionId: "123",
      };

      const result = formatSessionFlagsCell(row as SessionDisplayRow, false);
      expect(result).toBe("think:high system aborted id:123");
    });

    it("should return empty string if no flags", () => {
      const result = formatSessionFlagsCell({} as SessionDisplayRow, false);
      expect(result).toBe("");
    });

    it("should apply rich formatting to flags", () => {
      const row: Partial<SessionDisplayRow> = { systemSent: true };
      const result = formatSessionFlagsCell(row as SessionDisplayRow, true);
      expect(result).toBe("[muted]system[/muted]");
    });
  });
});
