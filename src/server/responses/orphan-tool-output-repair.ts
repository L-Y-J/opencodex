/**
 * TEMPORARY PATCH — workaround for openai/codex#41799.
 *
 * Codex (Desktop app-server 0.151.x) persists and replays codex_app tool outputs
 * (e.g. `automation_update`, `send_message_to_thread`) as `function_call_output`
 * items WITHOUT a `call_id`. Strict Responses providers reject the request with
 *   400: "Invalid Value: 'input.call_id'. Function call output requires call_id."
 *
 * Until Codex fixes the writer, convert any orphan `function_call_output` (no
 * usable call_id) into an equivalent plain user message BEFORE parseRequest, so
 * both the parsed view and the native passthrough `_rawBody` carry the fix.
 *
 * Revert: delete this file and its call site in core.ts (search "codex#41799").
 */

import { isCanonicalOpenAiForwardProvider } from "../../providers/openai-tiers";
import { routeConcreteModel } from "../../router";
import type { OcxConfig } from "../../types";

function outputToText(output: unknown): string {
  if (typeof output === "string") return output;
  if (Array.isArray(output)) {
    return output
      .map(part => {
        if (typeof part === "string") return part;
        if (part && typeof part === "object") {
          const text = (part as { text?: unknown }).text;
          if (typeof text === "string") return text;
        }
        return "";
      })
      .filter(Boolean)
      .join("\n");
  }
  return JSON.stringify(output) ?? "";
}

/**
 * In-place rewrite of a Responses API `input` array. Returns the number of
 * converted items. Mirrors the sanitizeEncryptedContentInPlace contract.
 */
export function sanitizeOrphanFunctionCallOutputsInPlace(input: unknown): number {
  if (!Array.isArray(input)) return 0;
  let rewritten = 0;
  for (let index = 0; index < input.length; index += 1) {
    const item = input[index] as unknown;
    if (!item || typeof item !== "object" || Array.isArray(item)) continue;
    const record = item as Record<string, unknown>;
    if (record.type !== "function_call_output") continue;
    const callId = record.call_id;
    if (typeof callId === "string" && callId.length > 0) continue;
    const name = typeof record.name === "string" ? record.name : "unknown_tool";
    const text = `[${name} 工具输出（原始 function_call_output 缺失 call_id，已由 opencodex 临时补丁转换，见 codex#41799）]\n${outputToText(record.output)}`;
    const message: Record<string, unknown> = {
      type: "message",
      role: "user",
      content: [{ type: "input_text", text }],
    };
    if (typeof record.id === "string") message.id = record.id;
    input[index] = message;
    rewritten += 1;
  }
  return rewritten;
}

/**
 * TEMP PATCH (same family as above): reasoning items carry `encrypted_content`
 * bound to the provider/key that produced them. Replaying them to a DIFFERENT
 * provider fails upstream with 400 "encrypted content could not be verified"
 * (invalid_encrypted_content), which surfaces to the client as a bare
 * `adapter_eof` incomplete stream.
 *
 * Strip `encrypted_content` from reasoning items (keeping id/summary). The
 * caller in core.ts invokes this only when the routed destination cannot
 * decrypt the OpenAI-bound ciphertext (see
 * `destinationAcceptsOpenAiReasoningCiphertext` below). Originally the caller
 * gated on `!options.comboAttempt` so same-route ciphertext replay inside
 * combos kept working, but combo children carry no per-item route provenance
 * and Codex Desktop replays OpenAI-keyed reasoning blobs through combo targets
 * — observed 2026-09-03 on combo/joy-openai: upstream rejected with
 * invalid_encrypted_content ("The encrypted content ... could not be
 * verified"). Reasoning items are optional in the Responses input and upstream
 * accepts them without encrypted_content (verified 2026-09-01 against the
 * OpenAI account backend, and 2026-09-03 against llm-gw.jd.local).
 */
export function stripForeignReasoningEncryptedContentInPlace(input: unknown): number {
  if (!Array.isArray(input)) return 0;
  let stripped = 0;
  for (const item of input) {
    if (!item || typeof item !== "object" || Array.isArray(item)) continue;
    const record = item as Record<string, unknown>;
    if (record.type !== "reasoning") continue;
    if (typeof record.encrypted_content !== "string") continue;
    delete record.encrypted_content;
    stripped += 1;
  }
  return stripped;
}

/**
 * Whether the destination for `modelId` can decrypt OpenAI-bound reasoning
 * ciphertext (the Fernet blobs Codex Desktop mints). Only the canonical
 * ChatGPT forward provider holds the session key; every key-auth gateway
 * (llm-gw.jd.local, xAI, deepseek, api.openai.com, ...) cannot, so the caller
 * strips for them. Fail-closed: unknown/unroutable models strip (never 400
 * upstream with an undecryptable blob), while canonical OpenAI keeps the blob
 * so prompt caching / reasoning fidelity is preserved.
 */
export function destinationAcceptsOpenAiReasoningCiphertext(
  modelId: unknown,
  config: OcxConfig,
): boolean {
  if (typeof modelId !== "string" || modelId.length === 0) return false;
  try {
    const route = routeConcreteModel(config, modelId);
    return isCanonicalOpenAiForwardProvider(route.provider);
  } catch {
    return false;
  }
}
