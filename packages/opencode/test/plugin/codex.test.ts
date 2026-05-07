import { describe, expect, test } from "bun:test"
import {
  parseJwtClaims,
  extractAccountIdFromClaims,
  extractAccountId,
  normalizeCodexRequestBody,
  normalizeCodexRequestPayload,
  type IdTokenClaims,
} from "../../src/plugin/codex"

function createTestJwt(payload: object): string {
  const header = Buffer.from(JSON.stringify({ alg: "none" })).toString("base64url")
  const body = Buffer.from(JSON.stringify(payload)).toString("base64url")
  return `${header}.${body}.sig`
}

describe("plugin.codex", () => {
  describe("normalizeCodexRequestPayload", () => {
    test("promotes developer input to instructions for Codex responses", () => {
      const payload = normalizeCodexRequestPayload({
        model: "gpt-5.5",
        input: [
          {
            role: "developer",
            content: "You are a title generator.",
          },
          {
            role: "user",
            content: [{ type: "input_text", text: "Hello" }],
          },
        ],
        store: true,
        reasoning: { effort: "low" },
      }) as Record<string, any>

      expect(payload.instructions).toBe("You are a title generator.")
      expect(payload.store).toBe(false)
      expect(payload.input).toHaveLength(1)
      expect(payload.input[0].role).toBe("user")
      expect(payload.reasoning.summary).toBe("auto")
      expect(payload.include).toContain("reasoning.encrypted_content")
    })

    test("maps fast aliases to base model plus priority service tier", () => {
      const payload = normalizeCodexRequestPayload({
        model: "gpt-5.5-fast",
        instructions: "Test",
        input: [{ role: "user", content: "Hello" }],
      }) as Record<string, any>

      expect(payload.model).toBe("gpt-5.5")
      expect(payload.service_tier).toBe("priority")
    })

    test("omits parameters unsupported by ChatGPT Codex backend", () => {
      const payload = normalizeCodexRequestPayload({
        model: "gpt-5.5",
        instructions: "Test",
        input: [{ role: "user", content: "Hello" }],
        max_output_tokens: 4096,
        max_tokens: 4096,
        max_completion_tokens: 4096,
        temperature: 0.2,
      }) as Record<string, any>

      expect(payload.max_output_tokens).toBeUndefined()
      expect(payload.max_tokens).toBeUndefined()
      expect(payload.max_completion_tokens).toBeUndefined()
      expect(payload.temperature).toBeUndefined()
    })

    test("normalizes serialized request bodies", () => {
      const body = normalizeCodexRequestBody(
        JSON.stringify({
          model: "gpt-5.5",
          input: [{ role: "developer", content: [{ type: "input_text", text: "System" }] }],
        }),
      ) as string
      const payload = JSON.parse(body)

      expect(payload.instructions).toBe("System")
      expect(payload.input).toEqual([{ role: "user", content: "" }])
    })
  })

  describe("parseJwtClaims", () => {
    test("parses valid JWT with claims", () => {
      const payload = { email: "test@example.com", chatgpt_account_id: "acc-123" }
      const jwt = createTestJwt(payload)
      const claims = parseJwtClaims(jwt)
      expect(claims).toEqual(payload)
    })

    test("returns undefined for JWT with less than 3 parts", () => {
      expect(parseJwtClaims("invalid")).toBeUndefined()
      expect(parseJwtClaims("only.two")).toBeUndefined()
    })

    test("returns undefined for invalid base64", () => {
      expect(parseJwtClaims("a.!!!invalid!!!.b")).toBeUndefined()
    })

    test("returns undefined for invalid JSON payload", () => {
      const header = Buffer.from("{}").toString("base64url")
      const invalidJson = Buffer.from("not json").toString("base64url")
      expect(parseJwtClaims(`${header}.${invalidJson}.sig`)).toBeUndefined()
    })
  })

  describe("extractAccountIdFromClaims", () => {
    test("extracts chatgpt_account_id from root", () => {
      const claims: IdTokenClaims = { chatgpt_account_id: "acc-root" }
      expect(extractAccountIdFromClaims(claims)).toBe("acc-root")
    })

    test("extracts chatgpt_account_id from nested https://api.openai.com/auth", () => {
      const claims: IdTokenClaims = {
        "https://api.openai.com/auth": { chatgpt_account_id: "acc-nested" },
      }
      expect(extractAccountIdFromClaims(claims)).toBe("acc-nested")
    })

    test("prefers root over nested", () => {
      const claims: IdTokenClaims = {
        chatgpt_account_id: "acc-root",
        "https://api.openai.com/auth": { chatgpt_account_id: "acc-nested" },
      }
      expect(extractAccountIdFromClaims(claims)).toBe("acc-root")
    })

    test("extracts from organizations array as fallback", () => {
      const claims: IdTokenClaims = {
        organizations: [{ id: "org-123" }, { id: "org-456" }],
      }
      expect(extractAccountIdFromClaims(claims)).toBe("org-123")
    })

    test("returns undefined when no accountId found", () => {
      const claims: IdTokenClaims = { email: "test@example.com" }
      expect(extractAccountIdFromClaims(claims)).toBeUndefined()
    })
  })

  describe("extractAccountId", () => {
    test("extracts from id_token first", () => {
      const idToken = createTestJwt({ chatgpt_account_id: "from-id-token" })
      const accessToken = createTestJwt({ chatgpt_account_id: "from-access-token" })
      expect(
        extractAccountId({
          id_token: idToken,
          access_token: accessToken,
          refresh_token: "rt",
        }),
      ).toBe("from-id-token")
    })

    test("falls back to access_token when id_token has no accountId", () => {
      const idToken = createTestJwt({ email: "test@example.com" })
      const accessToken = createTestJwt({
        "https://api.openai.com/auth": { chatgpt_account_id: "from-access" },
      })
      expect(
        extractAccountId({
          id_token: idToken,
          access_token: accessToken,
          refresh_token: "rt",
        }),
      ).toBe("from-access")
    })

    test("returns undefined when no tokens have accountId", () => {
      const token = createTestJwt({ email: "test@example.com" })
      expect(
        extractAccountId({
          id_token: token,
          access_token: token,
          refresh_token: "rt",
        }),
      ).toBeUndefined()
    })

    test("handles missing id_token", () => {
      const accessToken = createTestJwt({ chatgpt_account_id: "acc-123" })
      expect(
        extractAccountId({
          id_token: "",
          access_token: accessToken,
          refresh_token: "rt",
        }),
      ).toBe("acc-123")
    })
  })
})
