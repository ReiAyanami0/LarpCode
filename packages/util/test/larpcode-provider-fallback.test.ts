import { afterAll, beforeAll, describe, expect, test } from "bun:test"
import type { FetchLike } from "../src/larpcode-http.js"
import { TransportError } from "../src/larpcode-http.js"
import {
  backoffDelay,
  classifyStatus,
  createFallbackFetch,
  createSlotPool,
  DEEPSEEK_URL,
  DEFAULT_RETRY_POLICY,
  defaultPrimaryFailure,
  FALLBACK_HEADER,
  FALLBACK_NOTICE,
  FALLBACK_NOTICE_HEADER,
  FallbackIndicator,
  POLLINATIONS_URL,
  resolveFallbackProviders,
  runFallbackChain,
  type FallbackEvent,
  type FallbackProvider,
} from "../src/larpcode-provider-fallback.js"

const enc = new TextEncoder()
const dec = new TextDecoder()
const chatBody = enc.encode(JSON.stringify({ model: "primary-model", messages: [{ role: "user", content: "hi" }] }))

const provider = (
  id: FallbackProvider["id"],
  url: string,
  extra: Partial<FallbackProvider> = {},
): FallbackProvider => ({
  id,
  url,
  model: `${id}-model`,
  timeoutMs: 1_000,
  acceptsImages: false,
  ...extra,
})

// Scripted fetch: each URL gets a queue of outcomes, consumed in order.
type Outcome = Response | Error | (() => Response | Promise<Response>)
function scripted(script: Record<string, Outcome[]>) {
  const calls: { url: string; body: string; auth: string | null }[] = []
  const fetchImpl: FetchLike = async (input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url
    const raw = init?.body
    calls.push({
      url,
      body: raw ? dec.decode(raw as Uint8Array) : "",
      auth: new Headers(init?.headers).get("authorization"),
    })
    const next = script[url]?.shift()
    if (next === undefined) throw new Error(`unscripted call to ${url}`)
    if (next instanceof Error) throw next
    return typeof next === "function" ? next() : next
  }
  return { fetchImpl, calls }
}

const noSleep = { sleep: async () => undefined, random: () => 0 }

describe("resolveFallbackProviders", () => {
  test("auto with a DeepSeek key: DeepSeek first, then Pollinations", () => {
    const { providers, issues, selection } = resolveFallbackProviders({}, "sk-test")
    expect(selection).toBe("auto")
    expect(issues).toEqual([])
    expect(providers.map((p) => p.id)).toEqual(["deepseek", "pollinations"])
    expect(providers[0]).toMatchObject({
      url: DEEPSEEK_URL,
      model: "deepseek-chat",
      apiKey: "sk-test",
      acceptsImages: true,
    })
    expect(providers[1]).toMatchObject({ url: POLLINATIONS_URL, model: "openai", maxConcurrent: 1 })
    expect(providers[1]?.apiKey).toBeUndefined()
  })

  test("auto without a key: Pollinations only, no issue", () => {
    const { providers, issues } = resolveFallbackProviders({}, undefined)
    expect(providers.map((p) => p.id)).toEqual(["pollinations"])
    expect(issues).toEqual([])
  })

  test("explicit deepseek without a key reports the problem", () => {
    const { providers, issues } = resolveFallbackProviders({ LARPCODE_FREE_FALLBACK_PROVIDER: "deepseek" }, "  ")
    expect(providers.map((p) => p.id)).toEqual(["pollinations"])
    expect(issues[0]).toContain("no DeepSeek key")
  })

  test("pollinations selection ignores the DeepSeek key", () => {
    const { providers } = resolveFallbackProviders({ LARPCODE_FREE_FALLBACK_PROVIDER: "Pollinations" }, "sk-test")
    expect(providers.map((p) => p.id)).toEqual(["pollinations"])
  })

  test("env overrides for URLs, models, key and timeout", () => {
    const { providers, issues } = resolveFallbackProviders(
      {
        LARPCODE_FREE_FALLBACK_DEEPSEEK_URL: "http://127.0.0.1:9/ds",
        LARPCODE_FREE_FALLBACK_DEEPSEEK_MODEL: "deepseek-reasoner",
        LARPCODE_FREE_FALLBACK_URL: "https://proxy.test/openai",
        LARPCODE_FREE_FALLBACK_MODEL: "mistral",
        LARPCODE_FREE_FALLBACK_KEY: "pk",
        LARPCODE_FREE_FALLBACK_TIMEOUT_MS: "5000",
      },
      "sk",
    )
    expect(issues).toEqual([])
    expect(providers[0]).toMatchObject({ url: "http://127.0.0.1:9/ds", model: "deepseek-reasoner", timeoutMs: 5000 })
    expect(providers[1]).toMatchObject({
      url: "https://proxy.test/openai",
      model: "mistral",
      apiKey: "pk",
      timeoutMs: 5000,
    })
  })

  test("invalid values are reported and skipped, never thrown", () => {
    const { providers, issues, selection } = resolveFallbackProviders(
      {
        LARPCODE_FREE_FALLBACK_PROVIDER: "gpt4all",
        LARPCODE_FREE_FALLBACK_URL: "not a url",
        LARPCODE_FREE_FALLBACK_DEEPSEEK_URL: "ftp://x",
        LARPCODE_FREE_FALLBACK_TIMEOUT_MS: "-3",
      },
      "sk",
    )
    expect(selection).toBe("auto")
    expect(providers).toEqual([])
    expect(issues).toHaveLength(4)
  })
})

describe("resolveFallbackProviders named providers", () => {
  test("openrouter: key from OPENROUTER_API_KEY, model required, no Pollinations prepend of deepseek", () => {
    const { providers, issues, selection } = resolveFallbackProviders(
      {
        LARPCODE_FREE_FALLBACK_PROVIDER: "openrouter",
        OPENROUTER_API_KEY: "or-key",
        LARPCODE_FREE_FALLBACK_MODEL: "anthropic/claude-3.5-sonnet",
      },
      "sk-deepseek-should-be-ignored",
    )
    expect(selection).toBe("openrouter")
    expect(issues).toEqual([])
    // deepseek is skipped for a named selection; openrouter first, pollinations as net.
    expect(providers.map((p) => p.id)).toEqual(["openrouter", "pollinations"])
    expect(providers[0]).toMatchObject({
      url: "https://openrouter.ai/api/v1/chat/completions",
      model: "anthropic/claude-3.5-sonnet",
      apiKey: "or-key",
    })
  })

  test("openrouter without a key or model is reported and skipped", () => {
    const noKey = resolveFallbackProviders({
      LARPCODE_FREE_FALLBACK_PROVIDER: "openrouter",
      LARPCODE_FREE_FALLBACK_MODEL: "m",
    })
    expect(noKey.providers.map((p) => p.id)).toEqual(["pollinations"])
    expect(noKey.issues[0]).toContain("OPENROUTER_API_KEY")
    const noModel = resolveFallbackProviders({ LARPCODE_FREE_FALLBACK_PROVIDER: "openrouter", OPENROUTER_API_KEY: "k" })
    expect(noModel.issues[0]).toContain("LARPCODE_FREE_FALLBACK_MODEL")
  })

  test("ollama: default local base URL, chat/completions path, no key", () => {
    const { providers, issues } = resolveFallbackProviders({
      LARPCODE_FREE_FALLBACK_PROVIDER: "ollama",
      LARPCODE_FREE_FALLBACK_MODEL: "qwen2.5-coder:14b",
    })
    expect(issues).toEqual([])
    expect(providers[0]).toMatchObject({
      id: "ollama",
      url: "http://127.0.0.1:11434/v1/chat/completions",
      model: "qwen2.5-coder:14b",
    })
    expect(providers[0]?.apiKey).toBeUndefined()
  })

  test("lmstudio: custom base URL already ending in /v1 is not doubled", () => {
    const { providers } = resolveFallbackProviders({
      LARPCODE_FREE_FALLBACK_PROVIDER: "lmstudio",
      LMSTUDIO_BASE_URL: "http://192.168.1.10:1234/v1/",
      LARPCODE_FREE_FALLBACK_MODEL: "local-model",
    })
    expect(providers[0]?.url).toBe("http://192.168.1.10:1234/v1/chat/completions")
  })

  test("a local provider selected without a model is reported, Pollinations remains the net", () => {
    const { providers, issues } = resolveFallbackProviders({ LARPCODE_FREE_FALLBACK_PROVIDER: "ollama" })
    expect(providers.map((p) => p.id)).toEqual(["pollinations"])
    expect(issues[0]).toContain("no LARPCODE_FREE_FALLBACK_MODEL")
  })
})

describe("backoff and classification", () => {
  test("exponential growth with equal jitter, capped", () => {
    const policy = { ...DEFAULT_RETRY_POLICY, baseDelayMs: 100, factor: 2, maxDelayMs: 1_000 }
    expect([0, 1, 2, 3].map((a) => backoffDelay(a, policy, () => 0))).toEqual([50, 100, 200, 400])
    expect([0, 1, 2, 3].map((a) => backoffDelay(a, policy, () => 1))).toEqual([100, 200, 400, 800])
    expect(backoffDelay(10, policy, () => 1)).toBe(1_000)
    expect(backoffDelay(10, policy, () => 0)).toBe(500)
  })

  test("status classes", () => {
    const h = new Headers()
    expect(classifyStatus(200, h).kind).toBe("success")
    for (const status of [408, 425, 429, 500, 502, 503, 504, 529]) expect(classifyStatus(status, h).kind).toBe("retry")
    for (const status of [400, 401, 403, 404, 413, 422]) expect(classifyStatus(status, h).kind).toBe("next")
    expect(classifyStatus(429, new Headers({ "retry-after": "3" }))).toEqual({
      kind: "retry",
      reason: "HTTP 429",
      retryAfterMs: 3000,
    })
  })

  test("default primary-failure rule", () => {
    expect(defaultPrimaryFailure(new Response("", { status: 503 }))).toBe("HTTP 503")
    expect(defaultPrimaryFailure(new Response("", { status: 429 }))).toBe("HTTP 429")
    expect(defaultPrimaryFailure(new Response("", { status: 200 }))).toBeUndefined()
    expect(defaultPrimaryFailure(new Response("", { status: 401 }))).toBeUndefined()
    expect(defaultPrimaryFailure(new TransportError("timeout", "u", "t"))).toBe("timeout")
    expect(defaultPrimaryFailure(new TransportError("aborted", "u", "a"))).toBeUndefined()
  })
})

describe("runFallbackChain", () => {
  const ds = provider("deepseek", "https://ds.test/chat/completions", { apiKey: "sk" })
  const po = provider("pollinations", "https://po.test/openai", { maxConcurrent: 1 })

  test("serves from the first provider, rewrites the model, sends the key, tags and publishes", async () => {
    const { fetchImpl, calls } = scripted({ [ds.url]: [new Response("ok-ds")] })
    const indicator = new FallbackIndicator()
    const events: FallbackEvent[] = []
    indicator.subscribe((e) => events.push(e))
    const result = await runFallbackChain(
      { body: chatBody, reason: "HTTP 503" },
      { providers: [ds, po], fetch: fetchImpl, indicator, now: () => 42, ...noSleep },
    )
    expect(result.kind).toBe("served")
    if (result.kind !== "served") return
    expect(result.provider).toBe("deepseek")
    expect(result.response.headers.get(FALLBACK_HEADER)).toBe("deepseek")
    expect(result.response.headers.get(FALLBACK_NOTICE_HEADER)).toBe(FALLBACK_NOTICE)
    expect(await result.response.text()).toBe("ok-ds")
    expect(JSON.parse(calls[0]!.body).model).toBe("deepseek-model")
    expect(calls[0]!.auth).toBe("Bearer sk")
    expect(events).toEqual([{ provider: "deepseek", at: 42, reason: "HTTP 503", attempts: 1, notice: FALLBACK_NOTICE }])
    expect(indicator.lastEvent()?.provider).toBe("deepseek")
  })

  test("retries transient failures with backoff, then succeeds on the same provider", async () => {
    const { fetchImpl, calls } = scripted({
      [ds.url]: [new Response("x", { status: 503 }), new TypeError("fetch failed"), new Response("ok")],
    })
    const sleeps: number[] = []
    const result = await runFallbackChain(
      { body: chatBody, reason: "r" },
      {
        providers: [ds],
        fetch: fetchImpl,
        retry: { baseDelayMs: 100, factor: 2 },
        sleep: async (ms) => void sleeps.push(ms),
        random: () => 1,
      },
    )
    expect(result.kind === "served" && result.attempts).toBe(3)
    expect(calls).toHaveLength(3)
    expect(sleeps).toEqual([100, 200])
  })

  test("honors a short Retry-After over a shorter backoff", async () => {
    const { fetchImpl } = scripted({
      [ds.url]: [new Response("", { status: 429, headers: { "retry-after": "2" } }), new Response("ok")],
    })
    const sleeps: number[] = []
    await runFallbackChain(
      { body: chatBody, reason: "r" },
      { providers: [ds], fetch: fetchImpl, sleep: async (ms) => void sleeps.push(ms), random: () => 0 },
    )
    expect(sleeps).toEqual([2000])
  })

  test("a Retry-After above the cap moves to the next provider without waiting", async () => {
    const { fetchImpl, calls } = scripted({
      [ds.url]: [new Response("", { status: 429, headers: { "retry-after": "1800" } })],
      [po.url]: [new Response("ok-po")],
    })
    const sleeps: number[] = []
    const result = await runFallbackChain(
      { body: chatBody, reason: "r" },
      { providers: [ds, po], fetch: fetchImpl, sleep: async (ms) => void sleeps.push(ms) },
    )
    expect(sleeps).toEqual([])
    expect(calls.map((c) => c.url)).toEqual([ds.url, po.url])
    expect(result.kind === "served" && result.provider).toBe("pollinations")
    expect(result.kind === "served" && result.failures[0]?.reason).toContain("exceeds cap")
  })

  test("a non-retryable error (401) goes to the next provider after one attempt", async () => {
    const { fetchImpl, calls } = scripted({
      [ds.url]: [new Response('{"error":"bad key"}', { status: 401 })],
      [po.url]: [new Response("ok-po")],
    })
    const result = await runFallbackChain(
      { body: chatBody, reason: "r" },
      { providers: [ds, po], fetch: fetchImpl, ...noSleep },
    )
    expect(calls).toHaveLength(2)
    expect(result.kind === "served" && result.failures).toEqual([
      { provider: "deepseek", attempts: 1, reason: 'HTTP 401: {"error":"bad key"}' },
    ])
  })

  test("all providers exhausted reports every failure", async () => {
    const { fetchImpl } = scripted({
      [ds.url]: [new Response("", { status: 500 }), new Response("", { status: 500 })],
      [po.url]: [new Response("", { status: 502 }), new Response("", { status: 502 })],
    })
    const result = await runFallbackChain(
      { body: chatBody, reason: "r" },
      { providers: [ds, po], fetch: fetchImpl, retry: { attempts: 2 }, ...noSleep },
    )
    expect(result).toEqual({
      kind: "exhausted",
      failures: [
        { provider: "deepseek", attempts: 2, reason: "HTTP 500" },
        { provider: "pollinations", attempts: 2, reason: "HTTP 502" },
      ],
    })
  })

  test("prepareBody returning null skips the provider", async () => {
    const { fetchImpl, calls } = scripted({ [po.url]: [new Response("ok")] })
    const result = await runFallbackChain(
      { body: chatBody, reason: "r" },
      { providers: [ds, po], fetch: fetchImpl, prepareBody: (b, p) => (p.id === "deepseek" ? null : b), ...noSleep },
    )
    expect(calls.map((c) => c.url)).toEqual([po.url])
    expect(result.kind === "served" && result.failures).toEqual([])
  })

  test("a prepareBody that throws skips to the next provider and records the failure", async () => {
    const { fetchImpl, calls } = scripted({ [po.url]: [new Response("ok")] })
    const result = await runFallbackChain(
      { body: chatBody, reason: "r" },
      {
        providers: [ds, po],
        fetch: fetchImpl,
        prepareBody: (b, p) => {
          if (p.id === "deepseek") throw new Error("rewrite boom")
          return b
        },
        ...noSleep,
      },
    )
    expect(calls.map((c) => c.url)).toEqual([po.url])
    expect(result.kind === "served" && result.provider).toBe("pollinations")
    expect(result.kind === "served" && result.failures).toEqual([
      { provider: "deepseek", attempts: 0, reason: "body rewrite failed: rewrite boom" },
    ])
  })

  test("a non-JSON body is not eligible for the default rewrite", async () => {
    const { fetchImpl, calls } = scripted({})
    const result = await runFallbackChain(
      { body: enc.encode("nope"), reason: "r" },
      { providers: [ds], fetch: fetchImpl },
    )
    expect(result).toEqual({ kind: "exhausted", failures: [] })
    expect(calls).toEqual([])
  })

  test("caller abort stops the chain instead of failing over", async () => {
    const controller = new AbortController()
    const { fetchImpl, calls } = scripted({ [ds.url]: [new Response("", { status: 503 })] })
    const error = await runFallbackChain(
      { body: chatBody, reason: "r", signal: controller.signal },
      {
        providers: [ds, po],
        fetch: fetchImpl,
        sleep: async () => {
          controller.abort()
          throw new TransportError("aborted", "", "aborted during backoff")
        },
      },
    ).catch((e) => e)
    expect((error as TransportError).kind).toBe("aborted")
    expect(calls.map((c) => c.url)).toEqual([ds.url])
  })

  test("a throwing listener does not break a served fallback", async () => {
    const { fetchImpl } = scripted({ [ds.url]: [new Response("ok")] })
    const indicator = new FallbackIndicator()
    indicator.subscribe(() => {
      throw new Error("listener bug")
    })
    const result = await runFallbackChain(
      { body: chatBody, reason: "r" },
      { providers: [ds], fetch: fetchImpl, indicator },
    )
    expect(result.kind).toBe("served")
  })

  test("maxConcurrent=1 serializes requests until the body is consumed", async () => {
    const slots = createSlotPool()
    let calls = 0
    const fetchImpl: FetchLike = async () => {
      calls++
      return new Response("chunk")
    }
    const options = { providers: [po], fetch: fetchImpl, slots, ...noSleep }
    const first = await runFallbackChain({ body: chatBody, reason: "r" }, options)
    const secondPending = runFallbackChain({ body: chatBody, reason: "r" }, options)
    await Bun.sleep(20)
    expect(calls).toBe(1) // second is queued behind the unread first body
    expect(first.kind === "served" && (await first.response.text())).toBe("chunk")
    const second = await secondPending
    expect(calls).toBe(2)
    expect(second.kind === "served" && (await second.response.text())).toBe("chunk")
  })

  test("cancelling the served body also releases the slot", async () => {
    const slots = createSlotPool()
    const fetchImpl: FetchLike = async () => new Response("chunk")
    const options = { providers: [po], fetch: fetchImpl, slots, ...noSleep }
    const first = await runFallbackChain({ body: chatBody, reason: "r" }, options)
    if (first.kind === "served") await first.response.body?.cancel()
    const second = await runFallbackChain({ body: chatBody, reason: "r" }, options)
    expect(second.kind).toBe("served")
  })
})

describe("createSlotPool", () => {
  test("an aborted waiter leaves the queue without taking the slot", async () => {
    const pool = createSlotPool()
    const release = await pool.acquire("k", 1)
    const controller = new AbortController()
    const waiting = pool.acquire("k", 1, controller.signal)
    controller.abort()
    expect(((await waiting.catch((e) => e)) as TransportError).kind).toBe("aborted")
    release()
    const again = await pool.acquire("k", 1)
    again()
  })
})

describe("createFallbackFetch", () => {
  const ds = provider("deepseek", "https://ds.test/chat/completions", { apiKey: "sk" })
  const primaryUrl = "https://primary.test/v1/chat/completions"
  const post = (body = chatBody) => ({ method: "POST", headers: { "content-type": "application/json" }, body })

  test("passes through a healthy primary untouched", async () => {
    const { fetchImpl: primary, calls } = scripted({ [primaryUrl]: [new Response("primary-ok")] })
    const fetchWithFallback = createFallbackFetch({ primary, providers: [ds], fetch: primary, ...noSleep })
    const response = await fetchWithFallback(primaryUrl, post())
    expect(await response.text()).toBe("primary-ok")
    expect(response.headers.get(FALLBACK_HEADER)).toBeNull()
    expect(calls).toHaveLength(1)
  })

  test("fails over on a primary 503 and replays the original body", async () => {
    const primary = scripted({ [primaryUrl]: [new Response("down", { status: 503 })] })
    const fallback = scripted({ [ds.url]: [new Response("from-ds")] })
    const fetchWithFallback = createFallbackFetch({
      primary: primary.fetchImpl,
      providers: [ds],
      fetch: fallback.fetchImpl,
      ...noSleep,
    })
    const response = await fetchWithFallback(primaryUrl, post())
    expect(await response.text()).toBe("from-ds")
    expect(response.headers.get(FALLBACK_HEADER)).toBe("deepseek")
    expect(JSON.parse(fallback.calls[0]!.body).messages).toEqual([{ role: "user", content: "hi" }])
  })

  test("accepts a Request object as input and replays its body", async () => {
    const primary = scripted({ [primaryUrl]: [new Response("down", { status: 502 })] })
    const fallback = scripted({ [ds.url]: [new Response("from-ds")] })
    const fetchWithFallback = createFallbackFetch({
      primary: primary.fetchImpl,
      providers: [ds],
      fetch: fallback.fetchImpl,
      ...noSleep,
    })
    const response = await fetchWithFallback(new Request(primaryUrl, post()))
    expect(await response.text()).toBe("from-ds")
    expect(JSON.parse(primary.calls[0]!.body).model).toBe("primary-model")
    expect(JSON.parse(fallback.calls[0]!.body).model).toBe("deepseek-model")
  })

  test("fails over on a primary network error", async () => {
    const primary = scripted({ [primaryUrl]: [new TypeError("fetch failed")] })
    const fallback = scripted({ [ds.url]: [new Response("from-ds")] })
    const fetchWithFallback = createFallbackFetch({
      primary: primary.fetchImpl,
      providers: [ds],
      fetch: fallback.fetchImpl,
      ...noSleep,
    })
    expect(await (await fetchWithFallback(primaryUrl, post())).text()).toBe("from-ds")
  })

  test("retries the primary first when primaryRetry allows it", async () => {
    const primary = scripted({ [primaryUrl]: [new Response("", { status: 502 }), new Response("primary-ok")] })
    const fetchWithFallback = createFallbackFetch({
      primary: primary.fetchImpl,
      primaryRetry: { attempts: 2 },
      providers: [ds],
      fetch: async () => {
        throw new Error("fallback must not be called")
      },
      ...noSleep,
    })
    expect(await (await fetchWithFallback(primaryUrl, post())).text()).toBe("primary-ok")
    expect(primary.calls).toHaveLength(2)
  })

  test("does not fail over on a client error (400)", async () => {
    const primary = scripted({ [primaryUrl]: [new Response("bad request", { status: 400 })] })
    const fallback = scripted({})
    const fetchWithFallback = createFallbackFetch({
      primary: primary.fetchImpl,
      providers: [ds],
      fetch: fallback.fetchImpl,
    })
    expect((await fetchWithFallback(primaryUrl, post())).status).toBe(400)
    expect(fallback.calls).toEqual([])
  })

  test("custom primary-failure rule can read the error body", async () => {
    const primary = scripted({
      [primaryUrl]: [new Response('{"error":{"type":"FreeUsageLimitError"}}', { status: 403 })],
    })
    const fallback = scripted({ [ds.url]: [new Response("from-ds")] })
    const fetchWithFallback = createFallbackFetch({
      primary: primary.fetchImpl,
      providers: [ds],
      fetch: fallback.fetchImpl,
      isPrimaryFailure: async (outcome) =>
        outcome instanceof Response && /FreeUsageLimit/.test(await outcome.clone().text()) ? "free limit" : undefined,
      ...noSleep,
    })
    expect(await (await fetchWithFallback(primaryUrl, post())).text()).toBe("from-ds")
  })

  test("returns the primary failure when every fallback fails", async () => {
    const primary = scripted({ [primaryUrl]: [new Response("primary-503", { status: 503 })] })
    const fallback = scripted({ [ds.url]: [new Response("", { status: 401 })] })
    const fetchWithFallback = createFallbackFetch({
      primary: primary.fetchImpl,
      providers: [ds],
      fetch: fallback.fetchImpl,
      ...noSleep,
    })
    const response = await fetchWithFallback(primaryUrl, post())
    expect(response.status).toBe(503)
    expect(await response.text()).toBe("primary-503")
  })

  test("rethrows the primary error when every fallback fails", async () => {
    const boom = new TypeError("fetch failed")
    const primary = scripted({ [primaryUrl]: [boom] })
    const fetchWithFallback = createFallbackFetch({
      primary: primary.fetchImpl,
      providers: [],
      fetch: primary.fetchImpl,
    })
    expect(await fetchWithFallback(primaryUrl, post()).catch((e) => e)).toBe(boom)
  })

  test("ineligible requests (GET, other paths) never fail over", async () => {
    const other = "https://primary.test/v1/models"
    const primary = scripted({ [other]: [new Response("", { status: 503 })] })
    const fallback = scripted({})
    const fetchWithFallback = createFallbackFetch({
      primary: primary.fetchImpl,
      providers: [ds],
      fetch: fallback.fetchImpl,
    })
    expect((await fetchWithFallback(other)).status).toBe(503)
    expect(fallback.calls).toEqual([])
  })
})

// Integration: real HTTP over loopback with Bun.serve. Exercises the standard
// fetch, streaming bodies, real timeouts and the slot release on stream end.
describe("integration over loopback HTTP", () => {
  let server: ReturnType<typeof Bun.serve>
  let base = ""
  const hits: Record<string, number> = {}

  beforeAll(() => {
    server = Bun.serve({
      port: 0,
      async fetch(req) {
        const path = new URL(req.url).pathname
        hits[path] = (hits[path] ?? 0) + 1
        if (path === "/primary/v1/chat/completions") {
          return Response.json({ error: { type: "overloaded" } }, { status: 503 })
        }
        if (path === "/slow/chat/completions") {
          await Bun.sleep(500)
          return new Response("too late")
        }
        if (path === "/flaky/chat/completions") {
          if (hits[path] === 1) return new Response("", { status: 429, headers: { "retry-after": "0" } })
        }
        if (path === "/flaky/chat/completions" || path === "/stream/openai") {
          const body = (await req.json()) as { model: string }
          const stream = new ReadableStream<Uint8Array>({
            async start(controller) {
              for (const part of ["data: ", JSON.stringify({ model: body.model }), "\n\ndata: [DONE]\n\n"]) {
                controller.enqueue(new TextEncoder().encode(part))
                await Bun.sleep(5)
              }
              controller.close()
            },
          })
          return new Response(stream, { headers: { "content-type": "text/event-stream" } })
        }
        return new Response("not found", { status: 404 })
      },
    })
    base = `http://127.0.0.1:${server.port}`
  })

  afterAll(() => server.stop(true))

  test("primary 503 -> slow provider times out -> flaky provider retries then streams", async () => {
    const { providers, issues } = resolveFallbackProviders(
      {
        LARPCODE_FREE_FALLBACK_DEEPSEEK_URL: `${base}/slow/chat/completions`,
        LARPCODE_FREE_FALLBACK_URL: `${base}/flaky/chat/completions`,
        LARPCODE_FREE_FALLBACK_TIMEOUT_MS: "100",
      },
      "sk-local",
    )
    expect(issues).toEqual([])
    const indicator = new FallbackIndicator()
    const log: string[] = []
    const fetchWithFallback = createFallbackFetch({
      primary: fetch,
      fetch,
      providers,
      indicator,
      slots: createSlotPool(),
      retry: { attempts: 2, baseDelayMs: 10 },
      log: (line) => log.push(line),
    })
    const response = await fetchWithFallback(`${base}/primary/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "free", messages: [{ role: "user", content: "hi" }], stream: true }),
    })
    expect(response.status).toBe(200)
    expect(response.headers.get("content-type")).toBe("text/event-stream")
    expect(response.headers.get(FALLBACK_HEADER)).toBe("pollinations")
    expect(response.headers.get(FALLBACK_NOTICE_HEADER)).toBe(FALLBACK_NOTICE)
    expect(await response.text()).toBe('data: {"model":"openai"}\n\ndata: [DONE]\n\n')
    expect(hits["/primary/v1/chat/completions"]).toBe(1)
    expect(hits["/slow/chat/completions"]).toBe(2)
    expect(hits["/flaky/chat/completions"]).toBe(2)
    expect(indicator.lastEvent()).toMatchObject({ provider: "pollinations", reason: "HTTP 503", attempts: 2 })
    expect(log.some((line) => line.includes("deepseek attempt 2/2 failed: timeout"))).toBe(true)
  })

  test("serialized provider: two concurrent requests both complete, one at a time", async () => {
    const providers = [provider("pollinations", `${base}/stream/openai`, { maxConcurrent: 1 })]
    const slots = createSlotPool()
    const run = () => runFallbackChain({ body: chatBody, reason: "r" }, { providers, fetch, slots })
    const [a, b] = await Promise.all([
      run().then(async (r) => (r.kind === "served" ? r.response.text() : "")),
      run().then(async (r) => (r.kind === "served" ? r.response.text() : "")),
    ])
    expect(a).toContain('"model":"pollinations-model"')
    expect(b).toContain('"model":"pollinations-model"')
  })
})
