import { Config } from "@/config/config"
import { InstanceState } from "@/effect/instance-state"
import { Provider } from "@/provider/provider"
import { ProviderTransform } from "@/provider/transform"
import * as Log from "@opencode-ai/core/util/log"
import { streamText, type ModelMessage, wrapLanguageModel } from "ai"
import { Context, Effect, Layer } from "effect"
import { accessSync, constants } from "node:fs"
import type { Agent } from "@/agent/agent"
import type { MessageV2 } from "./message-v2"

const log = Log.create({ service: "session.debate" })

const DEFAULT_REVIEWED_TOOLS = ["edit", "write", "apply_patch", "bash"]
const DEFAULT_REVIEWER_MODEL = "anthropic/claude-opus-4-7"
const CLAUDE_SDK_RETRY_DELAYS = ["20 seconds", "60 seconds", "120 seconds"] as const
const APPROVED = "<debate:approved>"
const CONTINUE = "<debate:continue>"
const TOOL_APPROVED = "<tool_review:approved>"
const TOOL_REJECTED = "<tool_review:rejected>"

export interface ToolReview {
  approved: boolean
  reason: string
  transcript: string
  displayText: string
}

export interface DebateResult {
  systemContext: string
  displayText: string
  turns: DebateTurn[]
}

export interface DebateTurn {
  role: string
  model: string
  text: string
}

export interface DebateTurnEvent {
  title: string
  status?: string
  turn: DebateTurn
  turns: DebateTurn[]
  tool?: string
}

export interface Interface {
  readonly beforeResponse: (input: {
    sessionID: string
    agent: Agent.Info
    model: Provider.Model
    system: string[]
    messages: ModelMessage[]
    onTurn?: (event: DebateTurnEvent) => Effect.Effect<void>
  }) => Effect.Effect<DebateResult | undefined>
  readonly reviewTool: (input: {
    sessionID: string
    agent: Agent.Info
    model: Provider.Model
    tool: string
    args: unknown
    messages: MessageV2.WithParts[]
    onTurn?: (event: DebateTurnEvent) => Effect.Effect<void>
  }) => Effect.Effect<ToolReview | undefined>
}

export class Service extends Context.Service<Service, Interface>()("@opencode/SessionDebate") {}

type Settings = NonNullable<NonNullable<Config.Info["experimental"]>["ai_debate"]>

const capTurns = (turns: number | undefined, fallback: number) => Math.max(1, Math.min(turns ?? fallback, 100))

function isEnabled(settings: Settings | undefined): settings is Settings {
  return settings?.enabled === true
}

function requiresClaudeSDK(model: Provider.Model) {
  return (
    isClaudeModelRef(model.providerID, model.id) ||
    isClaudeModelRef(model.providerID, model.api.id) ||
    model.api.npm.includes("@anthropic-ai/claude-agent-sdk")
  )
}

function shouldUseClaudeSDK(model: Provider.Model, _configured: boolean | undefined) {
  return requiresClaudeSDK(model)
}

function executable(path: string | undefined) {
  if (!path) return undefined
  try {
    accessSync(path, constants.X_OK)
    return path
  } catch {
    return undefined
  }
}

function executableFromPath(command: string) {
  for (const dir of (process.env.PATH ?? "").split(":")) {
    const found = executable(dir ? `${dir}/${command}` : undefined)
    if (found) return found
  }
  return undefined
}

function claudeExecutable() {
  return (
    executable(process.env.CLAUDE_CODE_EXECUTABLE) ??
    executable(process.env.CLAUDE_PATH) ??
    executableFromPath("claude") ??
    executable(`${process.env.HOME}/.local/bin/claude`) ??
    executable("/Users/a/.local/bin/claude") ??
    executable("/opt/homebrew/bin/claude") ??
    executable("/usr/local/bin/claude")
  )
}

function isClaudeModelRef(providerID: string, modelID: string) {
  const id = `${providerID}/${modelID}`.toLowerCase()
  return providerID.toLowerCase() === "anthropic" || id.includes("claude")
}

function claudeSDKModel(modelID: string): Provider.Model {
  const textOnly = {
    text: true,
    audio: false,
    image: false,
    video: false,
    pdf: false,
  }
  return {
    id: modelID,
    providerID: "anthropic",
    api: {
      id: modelID,
      url: "",
      npm: "@anthropic-ai/claude-agent-sdk",
    },
    name: modelID,
    family: "claude",
    capabilities: {
      temperature: true,
      reasoning: true,
      attachment: false,
      toolcall: false,
      input: textOnly,
      output: textOnly,
      interleaved: false,
    },
    cost: {
      input: 0,
      output: 0,
      cache: {
        read: 0,
        write: 0,
      },
    },
    limit: {
      context: 200_000,
      output: 4096,
    },
    status: "active",
    options: {},
    headers: {},
    release_date: "",
  } as Provider.Model
}

function textFromContent(content: ModelMessage["content"]): string {
  if (typeof content === "string") return content
  if (!Array.isArray(content)) return JSON.stringify(content)
  return content
    .map((part) => {
      if (part.type === "text") return part.text
      if (part.type === "reasoning") return `[reasoning]\n${part.text}`
      if (part.type === "tool-call") return `[tool-call:${part.toolName}]\n${JSON.stringify(part.input)}`
      if (part.type === "tool-result") return `[tool-result:${part.toolName}]\n${JSON.stringify(part.output)}`
      if (part.type === "file") return `[file:${part.filename ?? part.mediaType}]`
      if (part.type === "image") return "[image]"
      return JSON.stringify(part)
    })
    .join("\n")
}

function formatModelMessages(messages: ModelMessage[]) {
  const text = messages
    .slice(-16)
    .map((message) => `${message.role.toUpperCase()}:\n${textFromContent(message.content)}`)
    .join("\n\n")
  if (text.length <= 60_000) return text
  return text.slice(text.length - 60_000)
}

function formatSessionMessages(messages: MessageV2.WithParts[]) {
  const text = messages
    .slice(-16)
    .map((message) => {
      const body = message.parts
        .flatMap((part) => {
          if (part.type === "text" && !part.ignored) return [part.text]
          if (part.type === "tool") return [`[tool:${part.tool}] ${JSON.stringify(part.state)}`]
          if (part.type === "file") return [`[file:${part.filename ?? part.mime}]`]
          return []
        })
        .join("\n")
      return `${message.info.role.toUpperCase()}:\n${body}`
    })
    .join("\n\n")
  if (text.length <= 60_000) return text
  return text.slice(text.length - 60_000)
}

export function stripMarkers(text: string) {
  return text
    .replaceAll(APPROVED, "")
    .replaceAll(CONTINUE, "")
    .replaceAll(TOOL_APPROVED, "")
    .replaceAll(TOOL_REJECTED, "")
    .trim()
}

function modelLabel(model: Provider.Model) {
  const id = `${model.providerID}/${model.id}`
  if (model.name && model.name !== model.id) return `${id} (${model.name})`
  return id
}

function transcript(turns: DebateTurn[]) {
  return turns.map((turn) => `### ${turn.role} - ${turn.model}\n${stripMarkers(turn.text)}`).join("\n\n")
}

function displayTranscript(title: string, turns: DebateTurn[], status?: string) {
  return [
    `### ${title}`,
    status ? `Status: ${status}` : undefined,
    "",
    ...turns.map((turn, index) =>
      [`**${index + 1}. ${turn.role} - ${turn.model}**`, "", stripMarkers(turn.text)].join("\n"),
    ),
  ]
    .filter((line) => line !== undefined)
    .join("\n\n")
}

const emitTurn = Effect.fn("SessionDebate.emitTurn")(function* (
  onTurn: ((event: DebateTurnEvent) => Effect.Effect<void>) | undefined,
  event: DebateTurnEvent,
) {
  if (!onTurn) return
  yield* onTurn(event).pipe(
    Effect.catch((error) =>
      Effect.sync(() => {
        log.warn("failed to publish AI debate turn", { error })
      }),
    ),
  )
})

function isMutatingShell(args: unknown) {
  if (!args || typeof args !== "object") return true
  const command = "command" in args && typeof args.command === "string" ? args.command : ""
  if (!command.trim()) return true
  return /\b(apply_patch|rm|mv|cp|mkdir|touch|chmod|chown|sed\s+-i|perl\s+-pi|tee)\b|(^|[^>])>>?[^&]/.test(command)
}

function shouldReviewTool(settings: Settings, tool: string, args: unknown) {
  const reviewedTools = new Set(settings.tools ?? DEFAULT_REVIEWED_TOOLS)
  if (!reviewedTools.has(tool)) return false
  if (tool === "bash" && !settings.tools) return isMutatingShell(args)
  return true
}

const live: Layer.Layer<Service, never, Config.Service | Provider.Service> = Layer.effect(
  Service,
  Effect.gen(function* () {
    const config = yield* Config.Service
    const provider = yield* Provider.Service

    const reviewerModel = Effect.fn("SessionDebate.reviewerModel")(function* (
      settings: Settings,
      _fallback: Provider.Model,
    ) {
      const parsed = Provider.parseModel(settings.reviewer_model ?? DEFAULT_REVIEWER_MODEL)
      if (settings.use_claude_sdk !== false && isClaudeModelRef(parsed.providerID, parsed.modelID)) {
        return claudeSDKModel(parsed.modelID)
      }
      return yield* provider.getModel(parsed.providerID, parsed.modelID).pipe(
        Effect.catch((error) => {
          if (settings.use_claude_sdk !== false && isClaudeModelRef(parsed.providerID, parsed.modelID)) {
            return Effect.succeed(claudeSDKModel(parsed.modelID))
          }
          return Effect.fail(error)
        }),
      )
    })

    const completeWithAISDK = Effect.fn("SessionDebate.completeWithAISDK")(function* (input: {
      sessionID: string
      model: Provider.Model
      system: string
      prompt: string
    }) {
      const language = yield* provider.getLanguage(input.model)
      const info = yield* provider.getProvider(input.model.providerID)
      const base = ProviderTransform.options({
        model: input.model,
        sessionID: input.sessionID,
        providerOptions: info.options,
      })
      const options = { ...base, ...input.model.options }
      const result = yield* Effect.promise(async () => {
        const stream = streamText({
          model: wrapLanguageModel({
            model: language,
            middleware: [
              {
                specificationVersion: "v3" as const,
                async transformParams(args) {
                  if (args.type === "stream") {
                    // @ts-expect-error AI SDK v6 exposes the normalized prompt as a compatible runtime shape.
                    args.params.prompt = ProviderTransform.message(args.params.prompt, input.model, options)
                  }
                  return args.params
                },
              },
            ],
          }),
          messages: [
            { role: "system", content: input.system },
            { role: "user", content: input.prompt },
          ],
          allowSystemInMessages: true,
          providerOptions: ProviderTransform.providerOptions(input.model, options),
        })
        let text = ""
        for await (const chunk of stream.textStream) text += chunk
        return text.trim()
      })
      return result
    })

    const completeWithClaudeSDK = Effect.fn("SessionDebate.completeWithClaudeSDK")(function* (input: {
      model: Provider.Model
      system: string
      prompt: string
    }) {
      const ctx = yield* InstanceState.context
      return yield* Effect.promise(async () => {
        const mod = await import("@anthropic-ai/claude-agent-sdk")
        const options: Record<string, unknown> = {
          cwd: ctx.directory,
          model: input.model.api.id,
          allowedTools: [],
          disallowedTools: ["Bash", "Write", "Edit", "MultiEdit", "NotebookEdit", "WebFetch", "WebSearch", "Task"],
          permissionMode: "bypassPermissions",
          allowDangerouslySkipPermissions: true,
        }
        const cli = claudeExecutable()
        if (cli) options.pathToClaudeCodeExecutable = cli
        let text = ""
        for await (const message of mod.query({
          prompt: `${input.system}\n\n${input.prompt}`,
          options: options as never,
        })) {
          if (message.type === "assistant" && Array.isArray(message.message?.content)) {
            const content = message.message.content as Array<{ type?: string; text?: string }>
            text += content
              .filter((part: { type?: string }) => part.type === "text")
              .map((part) => part.text ?? "")
              .join("")
          }
          if (message.type === "result" && "result" in message && typeof message.result === "string") {
            text += message.result
          }
        }
        return text.trim()
      })
    })

    const completeWithClaudeSDKRetry = Effect.fn("SessionDebate.completeWithClaudeSDKRetry")(function* (input: {
      model: Provider.Model
      system: string
      prompt: string
    }) {
      for (let attempt = 0; ; attempt++) {
        const result = yield* completeWithClaudeSDK(input).pipe(
          Effect.map((text) => ({ text: text.trim() }) as { text: string; error?: undefined }),
          Effect.catch((error) => Effect.succeed({ error }) as Effect.Effect<{ text?: undefined; error: unknown }>),
        )
        if (result.text) return result.text

        const delay = CLAUDE_SDK_RETRY_DELAYS[attempt]
        if (!delay) {
          if (result.error) return yield* Effect.fail(result.error)
          return yield* Effect.fail(new Error(`Claude Agent SDK returned an empty response for ${modelLabel(input.model)}`))
        }

        log.warn("Claude Agent SDK debate call did not return text; retrying", {
          model: modelLabel(input.model),
          attempt: attempt + 1,
          delay,
          error: result.error,
          empty: !result.error,
        })
        yield* Effect.sleep(delay)
      }
    })

    const complete = Effect.fn("SessionDebate.complete")(function* (input: {
      sessionID: string
      model: Provider.Model
      system: string
      prompt: string
      useClaudeSDK: boolean | undefined
    }) {
      if (shouldUseClaudeSDK(input.model, input.useClaudeSDK)) {
        return yield* completeWithClaudeSDKRetry(input)
      }
      return yield* completeWithAISDK(input)
    })

    const beforeResponse: Interface["beforeResponse"] = (input) =>
      Effect.gen(function* () {
        const cfg = yield* config.get()
        const settings = cfg.experimental?.ai_debate
        if (!isEnabled(settings)) return undefined
        const reviewer = yield* reviewerModel(settings, input.model)
        const maxTurns = capTurns(settings.max_turns, 8)
        const turns: DebateTurn[] = []
        const context = formatModelMessages(input.messages)
        const mainSystem = [
          "You are the main model in an internal AI debate before coding.",
          "Give the user-facing answer and proposed implementation strategy first.",
          "Do not call tools. Keep it concise and concrete.",
        ].join("\n")
        const reviewerSystem = [
          "You are the reviewer model in an internal AI debate before coding.",
          `Your configured reviewer model is ${modelLabel(reviewer)}. Do not identify yourself as Critic or as any other model.`,
          `End with ${APPROVED} only when the main proposal is safe and ready to execute.`,
          `End with ${CONTINUE} when the main model should revise the proposal.`,
        ].join("\n")

        const firstTurn = {
          role: "Main",
          model: modelLabel(input.model),
          text: yield* complete({
            sessionID: input.sessionID,
            model: input.model,
            system: [mainSystem, ...input.system].join("\n\n"),
            prompt: `Conversation context:\n${context}\n\nWrite the initial answer and plan.`,
            useClaudeSDK: settings.use_claude_sdk,
          }),
        }
        turns.push(firstTurn)
        yield* emitTurn(input.onTurn, {
          title: "AI debate before response",
          status: "running",
          turn: firstTurn,
          turns: [...turns],
        })

        for (let i = 1; i < maxTurns; i++) {
          const isReviewer = i % 2 === 1
          const model = isReviewer ? reviewer : input.model
          const role = isReviewer ? "Reviewer" : "Main"
          const system = isReviewer ? reviewerSystem : mainSystem
          const text = yield* complete({
            sessionID: input.sessionID,
            model,
            system: [system, ...input.system].join("\n\n"),
            prompt: [
              `Conversation context:\n${context}`,
              "",
              "Debate so far:",
              transcript(turns),
              "",
              isReviewer
                ? "Review the proposal for correctness, missing risks, and whether it is ready to execute."
                : "Respond to the reviewer and revise the proposal.",
            ].join("\n"),
            useClaudeSDK: settings.use_claude_sdk,
          })
          const turn = { role, model: modelLabel(model), text }
          turns.push(turn)
          const approved = isReviewer && text.includes(APPROVED)
          yield* emitTurn(input.onTurn, {
            title: "AI debate before response",
            status: approved ? "approved" : "running",
            turn,
            turns: [...turns],
          })
          if (approved) break
        }

        const systemContext = [
          "<ai_debate>",
          "The following internal main/reviewer debate happened before coding. Use it when answering and acting.",
          transcript(turns),
          "</ai_debate>",
        ].join("\n")
        return {
          systemContext,
          displayText: displayTranscript("AI debate before response", turns),
          turns,
        }
      }).pipe(
        Effect.catch((error) =>
          Effect.sync(() => {
            log.warn("initial AI debate failed", { error })
            return undefined
          }),
        ),
      )

    const reviewTool: Interface["reviewTool"] = (input) =>
      Effect.gen(function* () {
        const cfg = yield* config.get()
        const settings = cfg.experimental?.ai_debate
        if (!isEnabled(settings)) return undefined
        if (!shouldReviewTool(settings, input.tool, input.args)) return undefined

        const reviewer = yield* reviewerModel(settings, input.model)
        const maxTurns = capTurns(settings.tool_max_turns ?? settings.max_turns, 4)
        const turns: DebateTurn[] = []
        const context = formatSessionMessages(input.messages)
        const toolInput = JSON.stringify(input.args, null, 2)
        const mainSystem = [
          "You are the main model justifying one proposed code modification before it executes.",
          "Do not propose unrelated changes. Explain why this exact tool call is correct.",
        ].join("\n")
        const reviewerSystem = [
          "You are the reviewer model deciding whether one proposed code modification may execute.",
          `Your configured reviewer model is ${modelLabel(reviewer)}. Do not identify yourself as Critic or as any other model.`,
          `End with ${TOOL_APPROVED} when the exact tool call should execute.`,
          `End with ${TOOL_REJECTED} when it should not execute yet.`,
        ].join("\n")

        const firstTurn = {
          role: "Main",
          model: modelLabel(input.model),
          text: yield* complete({
            sessionID: input.sessionID,
            model: input.model,
            system: mainSystem,
            prompt: [
              `Conversation context:\n${context}`,
              "",
              `Proposed tool: ${input.tool}`,
              "Proposed input:",
              toolInput,
              "",
              "Justify this proposed modification.",
            ].join("\n"),
            useClaudeSDK: settings.use_claude_sdk,
          }),
        }
        turns.push(firstTurn)
        yield* emitTurn(input.onTurn, {
          title: `AI debate for ${input.tool}`,
          status: "running",
          tool: input.tool,
          turn: firstTurn,
          turns: [...turns],
        })

        for (let i = 1; i < maxTurns; i++) {
          const isReviewer = i % 2 === 1
          const text = yield* complete({
            sessionID: input.sessionID,
            model: isReviewer ? reviewer : input.model,
            system: isReviewer ? reviewerSystem : mainSystem,
            prompt: [
              `Conversation context:\n${context}`,
              "",
              `Proposed tool: ${input.tool}`,
              "Proposed input:",
              toolInput,
              "",
              "Debate so far:",
              transcript(turns),
            ].join("\n"),
            useClaudeSDK: settings.use_claude_sdk,
          })
          const role = isReviewer ? "Reviewer" : "Main"
          const model = isReviewer ? reviewer : input.model
          const turn = { role, model: modelLabel(model), text }
          turns.push(turn)
          const approved = isReviewer && text.includes(TOOL_APPROVED)
          const rejected = isReviewer && text.includes(TOOL_REJECTED)
          yield* emitTurn(input.onTurn, {
            title: `AI debate for ${input.tool}`,
            status: approved ? "approved" : rejected ? "rejected" : "running",
            tool: input.tool,
            turn,
            turns: [...turns],
          })
          if (isReviewer && text.includes(TOOL_APPROVED)) {
            return {
              approved: true,
              reason: stripMarkers(text),
              transcript: transcript(turns),
              displayText: displayTranscript(`AI debate for ${input.tool}`, turns, "approved"),
            }
          }
          if (isReviewer && text.includes(TOOL_REJECTED)) {
            return {
              approved: false,
              reason: stripMarkers(text),
              transcript: transcript(turns),
              displayText: displayTranscript(`AI debate for ${input.tool}`, turns, "rejected"),
            }
          }
        }

        return {
          approved: false,
          reason: "Reviewer did not explicitly approve the modification within the configured debate turn limit.",
          transcript: transcript(turns),
          displayText: displayTranscript(`AI debate for ${input.tool}`, turns, "no explicit approval"),
        }
      }).pipe(
        Effect.catch((error) =>
          Effect.sync(() => {
            log.warn("tool AI debate failed", { error })
            return undefined
          }),
        ),
      )

    return Service.of({ beforeResponse, reviewTool })
  }),
)

export const layer = live

export const defaultLayer = Layer.suspend(() =>
  layer.pipe(Layer.provide(Config.defaultLayer), Layer.provide(Provider.defaultLayer)),
)

export * as SessionDebate from "./debate"
