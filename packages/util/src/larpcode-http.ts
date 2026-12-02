export * as LarpcodeHttp from "./larpcode-http.js"

// Small transport layer over the standard fetch interface. Every outbound
// provider call goes through `send`, which gives it:
//   - a timeout that covers connect + response headers only, so a long
//     streamed answer is never cut by the header deadline;
//   - caller cancellation that keeps working while the body streams;
//   - one error type (`TransportError`) that says whether the failure was a
//     timeout, a caller abort, or a network fault.
// HTTP error statuses are NOT thrown: a 429 or 503 is a valid response that
// the caller classifies.

export type FetchLike = (input: string | URL | Request, init?: RequestInit) => Promise<Response>

export type TransportErrorKind = "timeout" | "aborted" | "network"

export class TransportError extends Error {
  readonly kind: TransportErrorKind
  readonly url: string

  constructor(kind: TransportErrorKind, url: string, message: string, options?: { cause?: unknown }) {
    super(message, options)
    this.name = "TransportError"
    this.kind = kind
    this.url = url
  }
}

export function isTransportError(error: unknown): error is TransportError {
  return error instanceof TransportError
}

export type HttpRequest = {
  url: string
  method?: string
  headers?: ConstructorParameters<typeof Headers>[0]
  body?: Uint8Array | string | null
  // Deadline for the response headers, in milliseconds. 0 or undefined = none.
  timeoutMs?: number
  signal?: AbortSignal
}

export async function send(fetchImpl: FetchLike, request: HttpRequest): Promise<Response> {
  const { url } = request
  if (request.signal?.aborted) throw new TransportError("aborted", url, `request to ${url} was aborted`)

  const timeout = new AbortController()
  const signals = request.signal ? [request.signal, timeout.signal] : [timeout.signal]
  const signal = signals.length === 1 ? timeout.signal : AbortSignal.any(signals)
  const timeoutMs = request.timeoutMs ?? 0
  let timedOut = false
  const timer =
    timeoutMs > 0
      ? setTimeout(() => {
          timedOut = true
          timeout.abort()
        }, timeoutMs)
      : undefined

  try {
    return await fetchImpl(url, {
      method: request.method ?? "GET",
      headers: request.headers,
      // Uint8Array<ArrayBufferLike> is a valid fetch body at runtime; TS lib types want ArrayBuffer.
      body: (request.body ?? undefined) as RequestInit["body"],
      signal,
    })
  } catch (cause) {
    if (request.signal?.aborted) {
      throw new TransportError("aborted", url, `request to ${url} was aborted`, { cause })
    }
    if (timedOut) {
      throw new TransportError("timeout", url, `no response from ${url} within ${timeoutMs} ms`, { cause })
    }
    const detail = cause instanceof Error ? cause.message : String(cause)
    throw new TransportError("network", url, `network error calling ${url}: ${detail}`, { cause })
  } finally {
    if (timer !== undefined) clearTimeout(timer)
  }
}

// Retry-After is either delta-seconds or an HTTP date. Returns milliseconds
// from `now`, or undefined when absent or unparseable. Negative values clamp to 0.
export function parseRetryAfter(value: string | null | undefined, now = Date.now()): number | undefined {
  if (value === null || value === undefined) return undefined
  const trimmed = value.trim()
  if (trimmed === "") return undefined
  if (/^\d+(\.\d+)?$/.test(trimmed)) return Math.round(Number(trimmed) * 1000)
  // An HTTP-date always names a weekday/month. Without this guard Date.parse
  // reads "-5" or "2026" as a year and turns garbage into a real wait.
  if (!/[a-z]/i.test(trimmed)) return undefined
  const date = Date.parse(trimmed)
  if (!Number.isFinite(date)) return undefined
  return Math.max(0, date - now)
}

// Read at most `maxBytes` of a response body as UTF-8 and cancel the rest.
// Used for error bodies, which are only needed for classification and logs.
export async function readTextBounded(response: Response, maxBytes = 16_384): Promise<string> {
  if (!response.body) return ""
  const reader = response.body.getReader()
  const chunks: Uint8Array[] = []
  let total = 0
  try {
    while (total < maxBytes) {
      const next = await reader.read()
      if (next.done) break
      const room = maxBytes - total
      const chunk = next.value.length > room ? next.value.subarray(0, room) : next.value
      chunks.push(chunk)
      total += chunk.length
    }
  } catch {
    // A body that fails mid-read still yields what arrived.
  } finally {
    await reader.cancel().catch(() => undefined)
  }
  return new TextDecoder().decode(Buffer.concat(chunks))
}

// Sleep that wakes early (rejecting with an "aborted" TransportError) when the
// signal fires, so a cancelled request never waits out a backoff.
export function abortableSleep(ms: number, signal?: AbortSignal, url = ""): Promise<void> {
  if (signal?.aborted) return Promise.reject(new TransportError("aborted", url, "aborted during backoff"))
  if (ms <= 0) return Promise.resolve()
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer)
      reject(new TransportError("aborted", url, "aborted during backoff"))
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort)
      resolve()
    }, ms)
    signal?.addEventListener("abort", onAbort, { once: true })
  })
}
