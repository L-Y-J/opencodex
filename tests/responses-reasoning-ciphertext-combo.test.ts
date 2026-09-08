import { afterEach, describe, expect, test } from "bun:test";
import type { OcxConfig } from "../src/types";
import {
  destinationAcceptsOpenAiReasoningCiphertext,
  sanitizeOrphanFunctionCallOutputsInPlace,
  stripForeignReasoningEncryptedContentInPlace,
} from "../src/server/responses/orphan-tool-output-repair";
import { codexHeaders, FERNET_TASK, originalFetch, post } from "./helpers/agent-task-recovery";

/**
 * Cross-provider reasoning ciphertext regression (local patch family):
 * reasoning `encrypted_content` is bound to the provider/key that produced it
 * (Codex Desktop / OpenAI-keyed Fernet tokens). Replaying it to a DIFFERENT
 * upstream 400s with invalid_encrypted_content. The strip helper must run for
 * non-canonical destinations (observed 2026-09-03 on combo/joy-openai →
 * llm-gw.jd.local) while canonical ChatGPT forward keeps the blob.
 */

function comboResponsesConfig(): OcxConfig {
  const config = {
    port: 0,
    defaultProvider: "mock",
    providers: {
      mock: {
        adapter: "openai-responses",
        baseUrl: "https://responses-upstream.test/v1",
        authMode: "key",
        apiKey: "test-key",
      },
    },
  } as OcxConfig;
  config.combos = {
    routed: {
      strategy: "failover",
      targets: [{ provider: "mock", model: "mock-model" }],
    },
  };
  return config;
}

function canonicalOpenAiConfig(): OcxConfig {
  return {
    defaultProvider: "openai",
    providers: {
      openai: {
        adapter: "openai-responses",
        baseUrl: "https://chatgpt.com/backend-api/codex",
        authMode: "forward",
        codexAccountMode: "direct",
      },
    },
  } as OcxConfig;
}

function keyAuthProviderConfig(providerName: string, baseUrl: string): OcxConfig {
  return {
    defaultProvider: providerName,
    providers: {
      [providerName]: {
        adapter: "openai-responses",
        baseUrl,
        authMode: "key",
        apiKey: "test-key",
      },
    },
  } as OcxConfig;
}

function completedResponse(): Response {
  return Response.json({
    id: "resp_mock",
    object: "response",
    status: "completed",
    model: "mock-model",
    output: [],
    usage: { input_tokens: 2, output_tokens: 1, total_tokens: 3 },
  });
}

function reasoningReplayInput(): unknown[] {
  return [
    { type: "message", role: "user", content: [{ type: "input_text", text: "hi" }] },
    {
      type: "reasoning",
      id: "rs_foreign",
      summary: [{ type: "summary_text", text: "foreign reasoning" }],
      encrypted_content: FERNET_TASK,
    },
  ];
}

afterEach(() => {
  globalThis.fetch = originalFetch;
});

describe("stripForeignReasoningEncryptedContentInPlace", () => {
  test("strips encrypted_content from reasoning items and keeps id/summary", () => {
    const input = reasoningReplayInput();
    expect(stripForeignReasoningEncryptedContentInPlace(input)).toBe(1);
    const reasoning = input[1] as Record<string, unknown>;
    expect(reasoning.type).toBe("reasoning");
    expect(reasoning.id).toBe("rs_foreign");
    expect(reasoning.encrypted_content).toBeUndefined();
    expect(reasoning.summary).toEqual([{ type: "summary_text", text: "foreign reasoning" }]);
  });

  test("leaves non-reasoning and blob-free reasoning items untouched", () => {
    const input: unknown[] = [
      { type: "message", role: "user", content: [{ type: "input_text", text: "hi" }] },
      { type: "reasoning", id: "rs_plain", summary: [] },
      { type: "function_call", name: "exec", arguments: "{}", call_id: "c1" },
      { type: "function_call_output", call_id: "c1", output: "ok" },
    ];
    expect(stripForeignReasoningEncryptedContentInPlace(input)).toBe(0);
    expect((input[1] as Record<string, unknown>).id).toBe("rs_plain");
    expect((input[2] as Record<string, unknown>).type).toBe("function_call");
  });

  test("returns 0 for non-array input", () => {
    expect(stripForeignReasoningEncryptedContentInPlace(undefined)).toBe(0);
    expect(stripForeignReasoningEncryptedContentInPlace({ input: [] })).toBe(0);
  });
});

describe("sanitizeOrphanFunctionCallOutputsInPlace", () => {
  test("converts an output with no call_id into a user message", () => {
    const input: unknown[] = [{
      type: "function_call_output",
      name: "automation_update",
      output: "status updated",
    }];

    expect(sanitizeOrphanFunctionCallOutputsInPlace(input)).toBe(1);
    expect(input).toEqual([{
      type: "message",
      role: "user",
      content: [{
        type: "input_text",
        text: expect.stringContaining("status updated"),
      }],
    }]);
  });
});

describe("destinationAcceptsOpenAiReasoningCiphertext", () => {
  test("true for canonical ChatGPT forward models", () => {
    const config = canonicalOpenAiConfig();
    expect(destinationAcceptsOpenAiReasoningCiphertext("gpt-5.5", config)).toBe(true);
    expect(destinationAcceptsOpenAiReasoningCiphertext("gpt-5.6-terra", config)).toBe(true);
  });

  test("false for key-auth OpenAI API (not the canonical forward backend)", () => {
    // The reserved builtin name "openai" is normalized to the canonical forward
    // provider, so model a real key-auth api.openai.com provider under its own name.
    const config = keyAuthProviderConfig("openai-api", "https://api.openai.com/v1");
    expect(destinationAcceptsOpenAiReasoningCiphertext("openai-api/gpt-5.5", config)).toBe(false);
    // Bare openai-family slug with no canonical openai provider configured fails closed.
    expect(destinationAcceptsOpenAiReasoningCiphertext("gpt-5.5", config)).toBe(false);
  });

  test("false for key-auth third-party gateways (llm-gw.jd.local style)", () => {
    const config = keyAuthProviderConfig("Joybuilder", "http://llm-gw.jd.local/v1");
    expect(destinationAcceptsOpenAiReasoningCiphertext("Joybuilder/GPT-5.6-Sol-joybuilder", config)).toBe(false);
    expect(destinationAcceptsOpenAiReasoningCiphertext("gpt-5.5", config)).toBe(false);
  });

  test("false for missing or non-string model ids (fail closed)", () => {
    const config = canonicalOpenAiConfig();
    expect(destinationAcceptsOpenAiReasoningCiphertext(undefined, config)).toBe(false);
    expect(destinationAcceptsOpenAiReasoningCiphertext("", config)).toBe(false);
    expect(destinationAcceptsOpenAiReasoningCiphertext(42, config)).toBe(false);
  });
});

describe("combo child request strips foreign reasoning ciphertext", () => {
  test("reasoning encrypted_content is removed before a combo/joy-openai-style upstream", async () => {
    const forwardedBodies: string[] = [];
    globalThis.fetch = (async (input, init) => {
      const url = String(input);
      if (url.includes("responses-upstream.test")) {
        forwardedBodies.push(typeof init?.body === "string" ? init.body : "");
      }
      return completedResponse();
    }) as typeof fetch;

    const response = await post(comboResponsesConfig(), "combo/routed", reasoningReplayInput());
    expect(response.status).toBe(200);

    expect(forwardedBodies.length).toBeGreaterThan(0);
    const body = JSON.parse(forwardedBodies[0]!) as { input?: unknown[] };
    const items = body.input ?? [];
    const reasoning = items.find(
      item => (item as { type?: string } | null)?.type === "reasoning",
    ) as Record<string, unknown> | undefined;
    expect(reasoning).toBeDefined();
    expect(reasoning!.id).toBe("rs_foreign");
    expect(reasoning!.summary).toBeDefined();
    // The foreign blob must not reach the combo upstream (was the 2026-09-03 400).
    expect(reasoning!.encrypted_content).toBeUndefined();
    const userMessage = items.find(
      item => (item as { type?: string } | null)?.type === "message",
    ) as { content?: unknown[] } | undefined;
    expect(userMessage?.content).toEqual([{ type: "input_text", text: "hi" }]);
  });
});

describe("combo child request repairs an orphan function output", () => {
  test("a key-auth combo upstream never receives function_call_output without call_id", async () => {
    const forwardedBodies: string[] = [];
    globalThis.fetch = (async (input, init) => {
      if (String(input).includes("responses-upstream.test")) {
        forwardedBodies.push(typeof init?.body === "string" ? init.body : "");
      }
      return completedResponse();
    }) as typeof fetch;

    const response = await post(comboResponsesConfig(), "combo/routed", [{
      type: "function_call_output",
      name: "automation_update",
      output: "status updated",
    }]);
    expect(response.status).toBe(200);

    const input = (JSON.parse(forwardedBodies[0]!) as { input?: unknown[] }).input ?? [];
    expect(input.some(item => (item as { type?: string }).type === "function_call_output")).toBe(false);
    expect(input).toContainEqual({
      type: "message",
      role: "user",
      content: [{ type: "input_text", text: expect.stringContaining("status updated") }],
    });
  });
});

describe("canonical OpenAI destination keeps reasoning ciphertext", () => {
  test("native chatgpt.com forward request retains encrypted_content", async () => {
    const forwardedBodies: string[] = [];
    globalThis.fetch = (async (input, init) => {
      const url = String(input);
      if (url.includes("chatgpt.com")) {
        forwardedBodies.push(typeof init?.body === "string" ? init.body : "");
      }
      return completedResponse();
    }) as typeof fetch;

    const response = await post(
      canonicalOpenAiConfig(),
      "gpt-5.5",
      reasoningReplayInput(),
      codexHeaders(),
    );
    expect(response.status).toBe(200);

    expect(forwardedBodies.length).toBeGreaterThan(0);
    const body = JSON.parse(forwardedBodies[0]!) as { input?: unknown[] };
    const items = body.input ?? [];
    const reasoning = items.find(
      item => (item as { type?: string } | null)?.type === "reasoning",
    ) as Record<string, unknown> | undefined;
    expect(reasoning).toBeDefined();
    // Canonical OpenAI can decrypt the Codex Fernet blob — it must NOT be stripped.
    expect(reasoning!.encrypted_content).toBe(FERNET_TASK);
    expect(reasoning!.summary).toBeDefined();
    const userMessage = items.find(
      item => (item as { type?: string } | null)?.type === "message",
    ) as { content?: unknown[] } | undefined;
    expect(userMessage?.content).toEqual([{ type: "input_text", text: "hi" }]);
  });
});
