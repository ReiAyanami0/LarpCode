export * as LarpcodeProviderFallback from "./larpcode-provider-fallback.js"

import {
  abortableSleep,
  isTransportError,
  parseRetryAfter,
  readTextBounded,
  send,
  TransportError,
  type FetchLike,
} from "./larpcode-http.js"

// Provider failover for OpenAI-compatible chat requests.
//
// When the primary provider fails (network fault, timeout, 429, 5xx, or a
// caller-defined refusal), the request is replayed against an ordered list of
// fallback providers. Each provider gets bounded retries with exponential
// backoff and jitter; Retry-After is honored up to a cap, and a provider that
// asks for a longer wait is skipped instead of blocking the user. The served
// response is tagged with a header and published to an indicator so the UI
// can show "Fallback in use".
//
// The module only depends on the standard fetch interface, so every piece is
// testable with an injected fetch, clock, sleep and random source.

export const FALLBACK_NOTICE = "Fallback in use"
export const FALLBACK_HEADER = "x-larpcode-fallback"
export const FALLBACK_NOTICE_HEADER = "x-larpcode-fallback-notice"

export const DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
export const POLLINATIONS_URL = "https://text.pollinations.ai/openai"
export const OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
export const OLLAMA_BASE_URL = "http://127.0.0.1:11434"
export const LMSTUDIO_BASE_URL = "http://127.0.0.1:1234"

export type FallbackProviderId = "deepseek" | "pollinations" | "openrouter" | "ollama" | "lmstudio"

export type FallbackProvider = {
  id: FallbackProviderId
  url: string
  model: string
  apiKey?: string
  // Deadline for response headers on one attempt.
  timeoutMs: number
  // Concurrent requests this install may have open against the provider.
  // Pollinations' anonymous endpoint serves one generation at a time.
  maxConcurrent?: number
  acceptsImages: boolean
}

// ---------------------------------------------------------------------------
// Configuration

export type ProviderEnv = Record<string, string | undefined>

export type ProviderSelection = "auto" | "deepseek" | "pollinations" | "openrouter" | "ollama" | "lmstudio"

// Selections that pick one explicit provider instead of the auto chain. Each
// is an OpenAI-compatible endpoint: a personal key (OpenRouter) or a local
// server (Ollama, LM Studio). Pollinations stays appended as the last-resort
// free net unless the selection is "pollinations" alone.
const NAMED_SELECTIONS = ["openrouter", "ollama", "lmstudio"] as const
type NamedSelection = (typeof NAMED_SELECTIONS)[number]

export type ResolvedProviders = {
  selection: ProviderSelection
  providers: FallbackProvider[]
  // Configuration problems that did not stop resolution (bad URL, unknown
  // selection, DeepSeek requested without a key). Surface them in diagnostics.
  issues: string[]
}

const DEFAULT_TIMEOUT_MS = 90_000

function validUrl(value: string): boolean {
  try {
    const url = new URL(value)
    return url.protocol === "https:" || url.protocol === "http:"
  } catch {
    return false
  }
}

function positiveInt(value: string | undefined): number | undefined {
  if (value === undefined || value.trim() === "") return undefined
  const parsed = Number(value)
  return Number.isInteger(parsed) && parsed > 0 ? parsed : undefined
}

// Join a base URL with the chat-completions path, tolerating a trailing slash
// and a base that already ends in /v1 or the full path.
function chatCompletionsUrl(base: string): string {
  const trimmed = base.replace(/\/+$/, "")
  if (/\/chat\/completions$/.test(trimmed)) return trimmed
  if (/\/v\d+$/.test(trimmed)) return `${trimmed}/chat/completions`
  return `${trimmed}/v1/chat/completions`
}

// Resolve one explicitly selected OpenAI-compatible provider. Missing
// required config is reported as an issue and the provider is skipped, never
// guessed, so a misconfigured key or model fails loudly instead of silently
// sending a broken request.
function resolveNamedProvider(
  selection: NamedSelection,
  env: ProviderEnv,
  timeoutMs: number,
  issues: string[],
): FallbackProvider | undefined {
  const model = env.LARPCODE_FREE_FALLBACK_MODEL?.trim()
  if (selection === "openrouter") {
    const url = env.LARPCODE_FREE_FALLBACK_OPENROUTER_URL?.trim() || OPENROUTER_URL
    const key = env.OPENROUTER_API_KEY?.trim() || env.LARPCODE_FREE_FALLBACK_KEY?.trim()
    if (!validUrl(url)) return void issues.push(`invalid OpenRouter URL "${url}", OpenRouter skipped`)
    if (!key) return void issues.push("OpenRouter fallback selected but no OPENROUTER_API_KEY is configured")
    if (!model) return void issues.push("OpenRouter fallback selected but no LARPCODE_FREE_FALLBACK_MODEL is set")
    return { id: "openrouter", url, model, apiKey: key, timeoutMs, acceptsImages: false }
  }
  // Local providers: Ollama and LM Studio. No key, one base URL env, a model
  // the user must name (the loaded/pulled model id).
  const isOllama = selection === "ollama"
  const base =
    (isOllama ? env.OLLAMA_BASE_URL : env.LMSTUDIO_BASE_URL)?.trim() || (isOllama ? OLLAMA_BASE_URL : LMSTUDIO_BASE_URL)
  if (!validUrl(base)) return void issues.push(`invalid ${selection} base URL "${base}", ${selection} skipped`)
  if (!model) return void issues.push(`${selection} fallback selected but no LARPCODE_FREE_FALLBACK_MODEL is set`)
  return { id: selection, url: chatCompletionsUrl(base), model, timeoutMs, acceptsImages: false }
}

// Builds the ordered fallback list. `deepseekKey` is passed in rather than read
// here so the caller decides where credentials come from (env, credential DB).
export function resolveFallbackProviders(env: ProviderEnv, deepseekKey?: string): ResolvedProviders {
  const issues: string[] = []
  const raw = (env.LARPCODE_FREE_FALLBACK_PROVIDER ?? "auto").trim().toLowerCase() || "auto"
  let selection: ProviderSelection = "auto"
  if (
    raw === "auto" ||
    raw === "deepseek" ||
    raw === "pollinations" ||
    (NAMED_SELECTIONS as readonly string[]).includes(raw)
  )
    selection = raw as ProviderSelection
  else issues.push(`unknown LARPCODE_FREE_FALLBACK_PROVIDER "${raw}", using auto`)

  const timeoutMs = positiveInt(env.LARPCODE_FREE_FALLBACK_TIMEOUT_MS) ?? DEFAULT_TIMEOUT_MS
  if (env.LARPCODE_FREE_FALLBACK_TIMEOUT_MS && timeoutMs === DEFAULT_TIMEOUT_MS) {
    issues.push(
      `invalid LARPCODE_FREE_FALLBACK_TIMEOUT_MS "${env.LARPCODE_FREE_FALLBACK_TIMEOUT_MS}", using ${DEFAULT_TIMEOUT_MS}`,
    )
  }

  const providers: FallbackProvider[] = []
  const key = deepseekKey?.trim() || undefined
  const named = (NAMED_SELECTIONS as readonly string[]).includes(selection) ? (selection as NamedSelection) : undefined

  if (selection === "auto" || selection === "deepseek") {
    const url = env.LARPCODE_FREE_FALLBACK_DEEPSEEK_URL?.trim() || DEEPSEEK_URL
    if (!key) {
      if (selection === "deepseek") issues.push("DeepSeek fallback selected but no DeepSeek key is configured")
    } else if (!validUrl(url)) {
      issues.push(`invalid DeepSeek fallback URL "${url}", DeepSeek skipped`)
    } else {
      providers.push({
        id: "deepseek",
        url,
        model: env.LARPCODE_FREE_FALLBACK_DEEPSEEK_MODEL?.trim() || "deepseek-chat",
        apiKey: key,
        timeoutMs,
        acceptsImages: true,
      })
    }
  }

  if (named) {
    const provider = resolveNamedProvider(named, env, timeoutMs, issues)
    if (provider) providers.push(provider)
  }

  const pollinationsUrl = env.LARPCODE_FREE_FALLBACK_URL?.trim() || POLLINATIONS_URL
  if (!validUrl(pollinationsUrl)) {
    issues.push(`invalid LARPCODE_FREE_FALLBACK_URL "${pollinationsUrl}", Pollinations skipped`)
  } else {
    providers.push({
      id: "pollinations",
      url: pollinationsUrl,
      model: env.LARPCODE_FREE_FALLBACK_MODEL?.trim() || "openai",
      apiKey: env.LARPCODE_FREE_FALLBACK_KEY?.trim() || undefined,
      timeoutMs,
      maxConcurrent: 1,
      acceptsImages: false,
    })
  }

  return { selection, providers, issues }
}

// ---------------------------------------------------------------------------
// Retry policy

export type RetryPolicy = {
  // Total attempts per provider, including the first.
  attempts: number
  baseDelayMs: number
  factor: number
  maxDelayMs: number
  // A Retry-After longer than this means "come back much later": skip the
  // provider instead of waiting.
  maxRetryAfterMs: number
}

export const DEFAULT_RETRY_POLICY: RetryPolicy = {
  attempts: 3,
  baseDelayMs: 500,
  factor: 2,
  maxDelayMs: 8_000,
  maxRetryAfterMs: 15_000,
}

// Exponential backoff with "equal jitter": half the exponential delay is
// fixed, half is random, so retries spread out but never collapse to zero.
// `attempt` is the 0-based index of the attempt that just failed.
export function backoffDelay(attempt: number, policy: RetryPolicy, random: () => number = Math.random): number {
  const exp = Math.min(policy.maxDelayMs, policy.baseDelayMs * Math.pow(policy.factor, Math.max(0, attempt)))
  const r = Math.min(1, Math.max(0, random()))
  return Math.round(exp / 2 + (exp / 2) * r)
}

// ---------------------------------------------------------------------------
// Classification

export type AttemptVerdict =
  | { kind: "success" }
  // Transient: worth another attempt on the same provider.
  | { kind: "retry"; reason: string; retryAfterMs?: number }
  // This provider cannot serve the request: move to the next one.
  | { kind: "next"; reason: string }

const RETRYABLE_STATUS = new Set([408, 425, 429, 500, 502, 503, 504, 529])

export function classifyStatus(status: number, headers: Headers, now = Date.now()): AttemptVerdict {
  if (status >= 200 && status < 300) return { kind: "success" }
  if (RETRYABLE_STATUS.has(status)) {
    return { kind: "retry", reason: `HTTP ${status}`, retryAfterMs: parseRetryAfter(headers.get("retry-after"), now) }
  }
  return { kind: "next", reason: `HTTP ${status}` }
}

export function classifyError(error: unknown): AttemptVerdict | "abort" {
  if (isTransportError(error)) {
    if (error.kind === "aborted") return "abort"
    return { kind: "retry", reason: error.kind === "timeout" ? "timeout" : error.message }
  }
  return { kind: "next", reason: error instanceof Error ? error.message : String(error) }
}

// Default rule for "the primary provider failed": a transport failure (not a
// caller abort) or a retryable HTTP status. Client errors such as 400/401 are
// not failover reasons: the same request would be wrong everywhere, or the
// user's own configuration needs fixing.
export function defaultPrimaryFailure(outcome: Response | unknown): string | undefined {
  if (outcome instanceof Response) {
    return RETRYABLE_STATUS.has(outcome.status) ? `HTTP ${outcome.status}` : undefined
  }
  if (isTransportError(outcome)) return outcome.kind === "aborted" ? undefined : outcome.kind
  return outcome instanceof Error ? outcome.message : String(outcome)
}

// ---------------------------------------------------------------------------
// Indicator

export type FallbackEvent = {
  provider: FallbackProviderId
  at: number
  reason: string
  attempts: number
  notice: typeof FALLBACK_NOTICE
}

export class FallbackIndicator {
  private listeners = new Set<(event: FallbackEvent) => void>()
  private last: FallbackEvent | undefined

  subscribe(listener: (event: FallbackEvent) => void): () => void {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  publish(event: FallbackEvent): void {
    this.last = event
    for (const listener of this.listeners) {
      try {
        listener({ ...event })
      } catch {
        // A broken listener must not turn a served fallback into a failure.
      }
    }
  }

  lastEvent(): FallbackEvent | undefined {
    return this.last ? { ...this.last } : undefined
  }

  clear(): void {
    this.last = undefined
  }
}

export function tagResponse(response: Response, provider: FallbackProviderId): Response {
  const headers = new Headers(response.headers)
  headers.set(FALLBACK_HEADER, provider)
  headers.set(FALLBACK_NOTICE_HEADER, FALLBACK_NOTICE)
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers })
}

// ---------------------------------------------------------------------------
// Concurrency slots

export type SlotPool = {
  acquire(key: string, limit: number, signal?: AbortSignal): Promise<() => void>
}

// A per-key counting semaphore. Waiters are served in FIFO order. A waiter
// whose signal aborts leaves the queue without taking a slot.
export function createSlotPool(): SlotPool {
  const state = new Map<string, { active: number; waiters: Array<{ grant: () => void }> }>()
  const entry = (key: string) => {
    let value = state.get(key)
    if (!value) {
      value = { active: 0, waiters: [] }
      state.set(key, value)
    }
    return value
  }
  return {
    acquire(key, limit, signal) {
      const slot = entry(key)
      const makeRelease = () => {
        let released = false
        return () => {
          if (released) return
          released = true
          const next = slot.waiters.shift()
          if (next) next.grant()
          else slot.active--
        }
      }
      if (signal?.aborted) return Promise.reject(new TransportError("aborted", key, "aborted while queued"))
      if (slot.active < limit) {
        slot.active++
        return Promise.resolve(makeRelease())
      }
      return new Promise((resolve, reject) => {
        const waiter = {
          grant: () => {
            signal?.removeEventListener("abort", onAbort)
            resolve(makeRelease())
          },
        }
        const onAbort = () => {
          const index = slot.waiters.indexOf(waiter)
          if (index !== -1) slot.waiters.splice(index, 1)
          reject(new TransportError("aborted", key, "aborted while queued"))
        }
        slot.waiters.push(waiter)
        signal?.addEventListener("abort", onAbort, { once: true })
      })
    },
  }
}

// Keep `release` pending until the body is fully read, cancelled, or errors,
// with a hard ceiling so a consumer that never reads the body cannot hold the
// slot forever.
export function releaseWhenConsumed(response: Response, release: () => void, maxHoldMs = 10 * 60_000): Response {
  if (!response.body) {
    release()
    return response
  }
  const ceiling = setTimeout(release, maxHoldMs)
  const done = () => {
    clearTimeout(ceiling)
    release()
  }
  const reader = response.body.getReader()
  const body = new ReadableStream<Uint8Array>({
    async pull(controller) {
      try {
        const next = await reader.read()
        if (next.done) {
          done()
          controller.close()
          return
        }
        controller.enqueue(next.value)
      } catch (cause) {
        done()
        controller.error(cause)
      }
    },
    cancel(reason) {
      done()
      return reader.cancel(reason)
    },
  })
  return new Response(body, { status: response.status, statusText: response.statusText, headers: response.headers })
}

// ---------------------------------------------------------------------------
// Chain

export type ProviderFailure = { provider: FallbackProviderId; attempts: number; reason: string }

export type FallbackResult =
  | { kind: "served"; provider: FallbackProviderId; attempts: number; response: Response; failures: ProviderFailure[] }
  | { kind: "exhausted"; failures: ProviderFailure[] }

export type FallbackChainOptions = {
  providers: FallbackProvider[]
  fetch: FetchLike
  // Rewrite the original body for a provider. Return null to skip the
  // provider (for example a request it cannot serve). Default: replace `model`.
  prepareBody?: (body: Uint8Array, provider: FallbackProvider) => Promise<Uint8Array | null> | Uint8Array | null
  retry?: Partial<RetryPolicy>
  slots?: SlotPool
  indicator?: FallbackIndicator
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>
  random?: () => number
  now?: () => number
  log?: (line: string) => void
}

export type FallbackRequest = {
  body: Uint8Array
  // Why the primary was abandoned; carried into the indicator event.
  reason: string
  signal?: AbortSignal
}

const encoder = new TextEncoder()
const decoder = new TextDecoder()

export function replaceModel(body: Uint8Array, provider: FallbackProvider): Uint8Array | null {
  try {
    const parsed = JSON.parse(decoder.decode(body)) as unknown
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null
    return encoder.encode(JSON.stringify({ ...(parsed as Record<string, unknown>), model: provider.model }))
  } catch {
    return null
  }
}

function headersFor(provider: FallbackProvider): Headers {
  const headers = new Headers({ "content-type": "application/json", accept: "application/json, text/event-stream" })
  if (provider.apiKey) headers.set("authorization", `Bearer ${provider.apiKey}`)
  return headers
}

export async function runFallbackChain(
  request: FallbackRequest,
  options: FallbackChainOptions,
): Promise<FallbackResult> {
  const policy: RetryPolicy = { ...DEFAULT_RETRY_POLICY, ...options.retry }
  const attemptsPerProvider = Math.max(1, Math.floor(policy.attempts))
  const sleep = options.sleep ?? ((ms: number, signal?: AbortSignal) => abortableSleep(ms, signal))
  const random = options.random ?? Math.random
  const now = options.now ?? Date.now
  const prepare = options.prepareBody ?? replaceModel
  const log = options.log ?? (() => undefined)
  const failures: ProviderFailure[] = []

  for (const provider of options.providers) {
    // A caller signal that aborts between providers stops the chain; otherwise
    // one slow provider could be followed by work the caller no longer wants.
    if (request.signal?.aborted) throw new TransportError("aborted", provider.url, "aborted between providers")
    let body: Uint8Array | null
    try {
      body = await prepare(request.body, provider)
    } catch (error) {
      // A rewrite that throws must not sink the whole chain: record it and try
      // the next provider instead of rejecting with an opaque error.
      const reason = `body rewrite failed: ${error instanceof Error ? error.message : String(error)}`
      log(`[fallback] ${provider.id} skipped: ${reason}`)
      failures.push({ provider: provider.id, attempts: 0, reason })
      continue
    }
    if (body === null) {
      log(`[fallback] ${provider.id} skipped: request not eligible`)
      continue
    }

    const release = options.slots
      ? await options.slots.acquire(
          `${provider.id} ${provider.url}`,
          provider.maxConcurrent ?? Infinity,
          request.signal,
        )
      : () => undefined

    let attempts = 0
    let reason = "no attempt"
    let served: Response | undefined
    try {
      for (let attempt = 0; attempt < attemptsPerProvider; attempt++) {
        attempts = attempt + 1
        let verdict: AttemptVerdict
        let response: Response | undefined
        try {
          response = await send(options.fetch, {
            url: provider.url,
            method: "POST",
            headers: headersFor(provider),
            body,
            timeoutMs: provider.timeoutMs,
            signal: request.signal,
          })
          verdict = classifyStatus(response.status, response.headers, now())
        } catch (error) {
          const classified = classifyError(error)
          if (classified === "abort") throw error
          verdict = classified
        }

        if (verdict.kind === "success" && response) {
          served = response
          break
        }

        reason = verdict.kind === "success" ? "empty response" : verdict.reason
        if (response) {
          const detail = await readTextBounded(response, 512)
          if (detail) reason = `${reason}: ${detail.replace(/\s+/g, " ").slice(0, 200)}`
        }
        log(`[fallback] ${provider.id} attempt ${attempts}/${attemptsPerProvider} failed: ${reason}`)

        if (verdict.kind !== "retry" || attempt === attemptsPerProvider - 1) break
        if (verdict.retryAfterMs !== undefined && verdict.retryAfterMs > policy.maxRetryAfterMs) {
          reason = `${reason} (Retry-After ${Math.round(verdict.retryAfterMs / 1000)}s exceeds cap)`
          break
        }
        const delay = Math.max(backoffDelay(attempt, policy, random), verdict.retryAfterMs ?? 0)
        await sleep(delay, request.signal)
      }
    } catch (error) {
      release()
      throw error
    }

    if (!served) {
      release()
      failures.push({ provider: provider.id, attempts, reason })
      continue
    }

    const event: FallbackEvent = {
      provider: provider.id,
      at: now(),
      reason: request.reason,
      attempts,
      notice: FALLBACK_NOTICE,
    }
    options.indicator?.publish(event)
    log(`[fallback] served by ${provider.id} after ${attempts} attempt(s); primary: ${request.reason}`)
    return {
      kind: "served",
      provider: provider.id,
      attempts,
      response: tagResponse(releaseWhenConsumed(served, release), provider.id),
      failures,
    }
  }

  return { kind: "exhausted", failures }
}

// ---------------------------------------------------------------------------
// Fetch wrapper

export type FallbackFetchOptions = FallbackChainOptions & {
  primary: FetchLike
  // Which requests may fail over. Default: POST to an OpenAI chat-completions path.
  isEligible?: (url: URL, method: string) => boolean
  // Returns a reason when the primary outcome (a Response or a thrown error)
  // should trigger failover, otherwise undefined. May read a clone of the body.
  isPrimaryFailure?: (outcome: Response | unknown) => Promise<string | undefined> | string | undefined
  // Retries on the primary before failing over. Default: a single attempt.
  primaryRetry?: Partial<RetryPolicy>
}

const CHAT_COMPLETIONS = /\/chat\/completions\/?$/

export function createFallbackFetch(options: FallbackFetchOptions): FetchLike {
  const isEligible = options.isEligible ?? ((url, method) => method === "POST" && CHAT_COMPLETIONS.test(url.pathname))
  const isPrimaryFailure = options.isPrimaryFailure ?? defaultPrimaryFailure
  const primaryPolicy: RetryPolicy = { ...DEFAULT_RETRY_POLICY, attempts: 1, ...options.primaryRetry }
  const sleep = options.sleep ?? ((ms: number, signal?: AbortSignal) => abortableSleep(ms, signal))
  const random = options.random ?? Math.random
  const log = options.log ?? (() => undefined)

  return async (input, init) => {
    const source = typeof input === "string" || input instanceof URL ? undefined : input
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url
    const method = (init?.method ?? source?.method ?? "GET").toUpperCase()
    if (!isEligible(new URL(url), method)) return options.primary(input, init)

    // Buffer the body once so it can be replayed to the primary (on retries)
    // and to every fallback provider.
    const body = new Uint8Array(
      init?.body !== undefined && init.body !== null
        ? await new Response(init.body).arrayBuffer()
        : source
          ? await source.clone().arrayBuffer()
          : new ArrayBuffer(0),
    )
    const signal = init?.signal ?? source?.signal ?? undefined
    const headers = init?.headers ?? source?.headers
    const replay = (): RequestInit => ({ ...init, method, headers, body, signal })

    let lastResponse: Response | undefined
    let lastError: unknown
    let reason: string | undefined
    const attempts = Math.max(1, Math.floor(primaryPolicy.attempts))
    for (let attempt = 0; attempt < attempts; attempt++) {
      lastResponse = undefined
      lastError = undefined
      try {
        lastResponse = await options.primary(url, replay())
      } catch (error) {
        lastError = error
      }
      if (signal?.aborted) {
        if (lastResponse) return lastResponse
        throw lastError ?? new TransportError("aborted", url, "aborted")
      }
      reason = await isPrimaryFailure(lastResponse ?? lastError)
      if (reason === undefined) {
        if (lastResponse) return lastResponse
        throw lastError
      }
      log(`[fallback] primary attempt ${attempt + 1}/${attempts} failed: ${reason}`)
      if (attempt < attempts - 1) {
        await lastResponse?.body?.cancel().catch(() => undefined)
        await sleep(backoffDelay(attempt, primaryPolicy, random), signal)
      }
    }

    const result = await runFallbackChain({ body, reason: reason ?? "primary failed", signal }, options)
    if (result.kind === "served") {
      await lastResponse?.body?.cancel().catch(() => undefined)
      return result.response
    }
    log(
      `[fallback] all providers failed (${result.failures.map((f) => `${f.provider}: ${f.reason}`).join("; ") || "none eligible"}); returning primary outcome`,
    )
    if (lastResponse) return lastResponse
    throw lastError
  }
}
