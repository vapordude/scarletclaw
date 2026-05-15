import { describe, it, expect, vi } from "vitest";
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
  SESSION_AGE_PAD,
  SESSION_MODEL_PAD,
} from "./sessions-table.js";

vi.mock("../terminal/theme.js", () => ({
  theme: {
    accent: (s: string) => `[accent]${s}[/accent]`,
    muted: (s: string) => `[muted]${s}[/muted]`,
    info: (s: string) => `[info]${s}[/info]`,
  },
}));

// Mock formatTimeAgo to be deterministic
vi.mock("../infra/format-time/format-relative.js", () => ({
  formatTimeAgo: (_ms: number) => {
    return "just now";
  },
}));

vi.mock("../agents/model-selection.js", () => ({
  resolveConfiguredModelRef: vi.fn().mockReturnValue({ model: "mocked-default-model" }),
}));

vi.mock("../gateway/session-utils.js", () => ({
  resolveSessionModelRef: vi.fn().mockImplementation((_cfg, row, _agentId) => {
    if (row.model) {
      return { model: row.model };
    }
    return { model: null };
  }),
}));

vi.mock("../routing/session-key.js", () => ({
  parseAgentSessionKey: vi.fn().mockImplementation((key) => {
    if (key.startsWith("agent:")) {
      return { agentId: key.substring(6) };
    }
    return null;
  }),
}));

describe("sessions-table", () => {
  describe("toSessionDisplayRows", () => {
    it("maps empty store to empty array", () => {
      expect(toSessionDisplayRows({})).toEqual([]);
    });

    it("maps store entries to display rows and sorts by updatedAt descending", () => {
      const now = Date.now();
      const store: Record<string, SessionEntry> = {
        "old-session": {
          updatedAt: now - 10000,
          model: "gpt-3",
          systemSent: true,
        } as SessionEntry,
        "new-session": {
          updatedAt: now,
          model: "gpt-4",
          sessionId: "12345",
        } as SessionEntry,
        "no-date-session": {
          model: "claude",
        } as SessionEntry,
      };

      const rows = toSessionDisplayRows(store);

      expect(rows).toHaveLength(3);
      // 'new-session' should be first (most recent)
      expect(rows[0].key).toBe("new-session");
      expect(rows[0].model).toBe("gpt-4");

      // 'old-session' should be second
      expect(rows[1].key).toBe("old-session");
      expect(rows[1].systemSent).toBe(true);

      // 'no-date-session' should be last (no updatedAt)
      expect(rows[2].key).toBe("no-date-session");
      expect(rows[2].updatedAt).toBeNull();
      expect(rows[2].ageMs).toBeNull();
    });
  });

  describe("resolveSessionDisplayDefaults", () => {
    it("returns defaults resolved from config", () => {
      const defaults = resolveSessionDisplayDefaults({} as unknown as OpenClawConfig);
      expect(defaults.model).toBe("mocked-default-model");
    });
  });

  describe("resolveSessionDisplayModel", () => {
    it("resolves model from row using session utils", () => {
      const row = { key: "test-key", model: "specific-model" };
      const defaults = { model: "default-model" };

      const result = resolveSessionDisplayModel({} as unknown as OpenClawConfig, row, defaults);
      expect(result).toBe("specific-model");
    });

    it("falls back to default model if row model cannot be resolved", () => {
      const row = { key: "test-key" };
      const defaults = { model: "default-model" };

      const result = resolveSessionDisplayModel({} as unknown as OpenClawConfig, row, defaults);
      expect(result).toBe("default-model");
    });
  });

  describe("formatSessionKeyCell", () => {
    it("pads short keys", () => {
      const result = formatSessionKeyCell("short", false);
      expect(result).toBe("short".padEnd(SESSION_KEY_PAD));
      expect(result.length).toBe(SESSION_KEY_PAD);
    });

    it("truncates long keys", () => {
      const longKey = "very_long_key_that_exceeds_the_padding_limit";
      const result = formatSessionKeyCell(longKey, false);
      expect(result).toMatch(/very_long_key_th\.\.\._limit/);
      expect(result.length).toBe(SESSION_KEY_PAD);
    });

    it("applies rich formatting", () => {
      const result = formatSessionKeyCell("short", true);
      expect(result).toBe(`[accent]${"short".padEnd(SESSION_KEY_PAD)}[/accent]`);
    });
  });

  describe("formatSessionAgeCell", () => {
    it("formats valid updatedAt with padding", () => {
      const now = Date.now();
      const result = formatSessionAgeCell(now - 30000, false);
      expect(result).toBe("just now".padEnd(SESSION_AGE_PAD));
    });

    it("handles null/undefined gracefully", () => {
      const result = formatSessionAgeCell(null, false);
      expect(result).toBe("unknown".padEnd(SESSION_AGE_PAD));
    });

    it("applies rich formatting", () => {
      const result = formatSessionAgeCell(null, true);
      expect(result).toBe(`[muted]${"unknown".padEnd(SESSION_AGE_PAD)}[/muted]`);
    });
  });

  describe("formatSessionModelCell", () => {
    it("pads model strings", () => {
      const result = formatSessionModelCell("gpt-4", false);
      expect(result).toBe("gpt-4".padEnd(SESSION_MODEL_PAD));
    });

    it("handles null/undefined gracefully", () => {
      const result = formatSessionModelCell(null, false);
      expect(result).toBe("unknown".padEnd(SESSION_MODEL_PAD));
    });

    it("applies rich formatting", () => {
      const result = formatSessionModelCell("gpt-4", true);
      expect(result).toBe(`[info]${"gpt-4".padEnd(SESSION_MODEL_PAD)}[/info]`);
    });
  });

  describe("formatSessionFlagsCell", () => {
    it("formats multiple flags properly", () => {
      const row = {
        thinkingLevel: "high",
        verboseLevel: "low",
        reasoningLevel: "medium",
        elevatedLevel: "max",
        responseUsage: "full",
        groupActivation: "auto",
        systemSent: true,
        abortedLastRun: true,
        sessionId: "abc1234",
      };

      const result = formatSessionFlagsCell(row, false);
      const expected = [
        "think:high",
        "verbose:low",
        "reasoning:medium",
        "elev:max",
        "usage:full",
        "activation:auto",
        "system",
        "aborted",
        "id:abc1234",
      ].join(" ");
      expect(result).toBe(expected);
    });

    it("returns empty string for no flags", () => {
      const result = formatSessionFlagsCell({}, false);
      expect(result).toBe("");
    });

    it("applies rich formatting to flags", () => {
      const row = { systemSent: true };
      const result = formatSessionFlagsCell(row, true);
      expect(result).toBe("[muted]system[/muted]");
    });
  });
});
