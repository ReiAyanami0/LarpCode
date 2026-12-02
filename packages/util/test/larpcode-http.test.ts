import { describe, expect, test } from "bun:test"
import {
  abortableSleep,
  parseRetryAfter,
  readTextBounded,
  send,
  TransportError,
  type FetchLike,
} from "../src/larpcode-http.js"

const hangingFetch: FetchLike = (_input, init) =>
  new Promise((_resolve, reject) => {
    init?.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")), { once: true })
  })

describe("send", () => {
  test("returns HTTP error statuses instead of throwing", async () => {
    const response = await send(async () => new Response("busy", { status: 503 }), { url: "https://x.test/a" })
    expect(response.status).toBe(503)
  })

  test("passes method, headers and body to fetch", async () => {
    let seen: { method?: string; auth?: string | null; body?: string } = {}
    await send(
      async (_input, init) => {
        seen = {
          method: init?.method,
          auth: new Headers(init?.headers).get("authorization"),
          body: new TextDecoder().decode(init?.body as Uint8Array),
        }
        return new Response("ok")
      },
      {
        url: "https://x.test/a",
        method: "POST",
        headers: { authorization: "Bearer k" },
        body: new TextEncoder().encode("{}"),
      },
    )
    expect(seen).toEqual({ method: "POST", auth: "Bearer k", body: "{}" })
  })

  test("reports a header timeout as kind=timeout", async () => {
    const error = await send(hangingFetch, { url: "https://x.test/slow", timeoutMs: 20 }).catch((e) => e)
    expect(error).toBeInstanceOf(TransportError)
    expect((error as TransportError).kind).toBe("timeout")
  })

  test("reports caller cancellation as kind=aborted, not timeout", async () => {
    const controller = new AbortController()
    const pending = send(hangingFetch, { url: "https://x.test/slow", timeoutMs: 5_000, signal: controller.signal })
    setTimeout(() => controller.abort(), 10)
    const error = await pending.catch((e) => e)
    expect((error as TransportError).kind).toBe("aborted")
  })

  test("rejects immediately when the signal is already aborted", async () => {
    let called = false
    const error = await send(
      async () => {
        called = true
        return new Response()
      },
      { url: "https://x.test", signal: AbortSignal.abort() },
    ).catch((e) => e)
    expect((error as TransportError).kind).toBe("aborted")
    expect(called).toBe(false)
  })

  test("wraps connection failures as kind=network with the cause", async () => {
    const cause = Object.assign(new Error("connect ECONNREFUSED"), { code: "ECONNREFUSED" })
    const error = await send(
      async () => {
        throw cause
      },
      { url: "https://x.test" },
    ).catch((e) => e)
    expect((error as TransportError).kind).toBe("network")
    expect((error as TransportError).cause).toBe(cause)
  })

  test("the header timeout does not cut a body that streams after headers", async () => {
    const fetchImpl: FetchLike = async () => {
      const stream = new ReadableStream<Uint8Array>({
        async start(controller) {
          await Bun.sleep(60)
          controller.enqueue(new TextEncoder().encode("late"))
          controller.close()
        },
      })
      return new Response(stream)
    }
    const response = await send(fetchImpl, { url: "https://x.test", timeoutMs: 20 })
    expect(await response.text()).toBe("late")
  })
})

describe("parseRetryAfter", () => {
  test("delta seconds", () => {
    expect(parseRetryAfter("2")).toBe(2000)
    expect(parseRetryAfter("1.5")).toBe(1500)
  })

  test("HTTP date relative to now, clamped at zero", () => {
    const now = Date.parse("Wed, 02 Dec 2026 10:00:00 GMT")
    expect(parseRetryAfter("Wed, 02 Dec 2026 10:00:30 GMT", now)).toBe(30_000)
    expect(parseRetryAfter("Wed, 02 Dec 2026 09:00:00 GMT", now)).toBe(0)
  })

  test("absent or garbage is undefined", () => {
    expect(parseRetryAfter(null)).toBeUndefined()
    expect(parseRetryAfter("")).toBeUndefined()
    expect(parseRetryAfter("soon")).toBeUndefined()
    expect(parseRetryAfter("-5")).toBeUndefined()
  })
})

describe("readTextBounded", () => {
  test("stops at the byte limit", async () => {
    expect(await readTextBounded(new Response("abcdefghij"), 4)).toBe("abcd")
  })

  test("empty body", async () => {
    expect(await readTextBounded(new Response(null))).toBe("")
  })
})

describe("abortableSleep", () => {
  test("rejects early on abort", async () => {
    const controller = new AbortController()
    const started = Date.now()
    const pending = abortableSleep(5_000, controller.signal)
    setTimeout(() => controller.abort(), 10)
    const error = await pending.catch((e) => e)
    expect((error as TransportError).kind).toBe("aborted")
    expect(Date.now() - started).toBeLessThan(1_000)
  })
})
