import { describe, expect, it } from "vitest";
import { parseRuntimeTimeoutSecondsInput } from "./runtime-options.js";
import { AcpRuntimeError } from "../runtime/errors.js";

describe("parseRuntimeTimeoutSecondsInput", () => {
  it("parses valid positive integer strings", () => {
    expect(parseRuntimeTimeoutSecondsInput("120")).toBe(120);
    expect(parseRuntimeTimeoutSecondsInput("86400")).toBe(86400);
    expect(parseRuntimeTimeoutSecondsInput("1")).toBe(1);
  });

  it("handles strings with whitespace", () => {
    expect(parseRuntimeTimeoutSecondsInput("  300  ")).toBe(300);
    expect(parseRuntimeTimeoutSecondsInput("\n60\t")).toBe(60);
  });

  it("throws for non-numeric strings", () => {
    expect(() => parseRuntimeTimeoutSecondsInput("abc")).toThrow(AcpRuntimeError);
    expect(() => parseRuntimeTimeoutSecondsInput("abc")).toThrow(
      "Timeout must be a positive integer in seconds.",
    );
    expect(() => parseRuntimeTimeoutSecondsInput("120s")).toThrow(
      "Timeout must be a positive integer in seconds.",
    );
  });

  it("throws for non-integer numeric strings", () => {
    expect(() => parseRuntimeTimeoutSecondsInput("1.5")).toThrow(
      "Timeout must be a positive integer in seconds.",
    );
    expect(() => parseRuntimeTimeoutSecondsInput("120.0")).toThrow(
      "Timeout must be a positive integer in seconds.",
    );
  });

  it("throws for empty or blank strings", () => {
    expect(() => parseRuntimeTimeoutSecondsInput("")).toThrow(
      "Timeout must be a positive integer in seconds.",
    );
    expect(() => parseRuntimeTimeoutSecondsInput("   ")).toThrow(
      "Timeout must be a positive integer in seconds.",
    );
  });

  it("throws for non-string inputs", () => {
    expect(() => parseRuntimeTimeoutSecondsInput(120)).toThrow(
      "Timeout must be a positive integer in seconds.",
    );
    expect(() => parseRuntimeTimeoutSecondsInput(null)).toThrow(
      "Timeout must be a positive integer in seconds.",
    );
    expect(() => parseRuntimeTimeoutSecondsInput(undefined)).toThrow(
      "Timeout must be a positive integer in seconds.",
    );
    expect(() => parseRuntimeTimeoutSecondsInput({})).toThrow(
      "Timeout must be a positive integer in seconds.",
    );
    expect(() => parseRuntimeTimeoutSecondsInput([])).toThrow(
      "Timeout must be a positive integer in seconds.",
    );
  });

  it("throws for negative integer strings", () => {
    expect(() => parseRuntimeTimeoutSecondsInput("-120")).toThrow(
      "Timeout must be a positive integer in seconds.",
    );
    expect(() => parseRuntimeTimeoutSecondsInput("-1")).toThrow(
      "Timeout must be a positive integer in seconds.",
    );
  });

  it("throws for values outside of bounds", () => {
    expect(() => parseRuntimeTimeoutSecondsInput("0")).toThrow(
      "Timeout must be between 1 and 86400 seconds.",
    );
    expect(() => parseRuntimeTimeoutSecondsInput("86401")).toThrow(
      "Timeout must be between 1 and 86400 seconds.",
    );
    expect(() => parseRuntimeTimeoutSecondsInput("1000000")).toThrow(
      "Timeout must be between 1 and 86400 seconds.",
    );
  });
});
