import { NextRequest } from 'next/server'

import { isEnterprise } from '@/lib/edition-name'
import { forwardedSession } from '@/lib/enterprise/server-session'

export const runtime = 'nodejs'
export const dynamic = 'force-dynamic'

/**
 * PRD-277 US-503 — enterprise: the API is called as the browser's person, with their session
 * cookie, the cross-site header and Origin and the workspace (lib/enterprise/server-session.ts),
 * and no API key or Authorization, which would stop the API reading the cookie.
 */
function enterpriseHeaders(request: NextRequest, method: string, base: Record<string, string>): Record<string, string> {
  return { ...base, ...forwardedSession(request, method) }
}

function isJson(text: string): boolean {
  try {
    JSON.parse(text)
    return true
  } catch {
    return false
  }
}

/**
 * What the browser gets when the API does not take the request. A refusal (4xx) goes back in the API's own words, so
 * the chat can say why: the agent is paused, the role may not use it, the session ended. A failure of the server (5xx),
 * or a body that is not the API's JSON, stays in this server's log.
 */
async function refusedResponse(backendResponse: Response, what: string): Promise<Response> {
  const { status } = backendResponse
  const errorText = await backendResponse.text()
  console.error(`${what}:`, status, errorText)
  const saysWhy = status >= 400 && status < 500 && isJson(errorText)
  return new Response(saysWhy ? errorText : JSON.stringify({ error: 'Chat proxy failed' }), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

const BACKEND_URL = // Server-side: BACKEND_INTERNAL_URL (container DNS, local edition) beats the
// browser-facing NEXT_PUBLIC_API_URL — inside the frontend container 'localhost'
// is the frontend itself. Unset in SaaS ⇒ identical to before. (PRD-209)
process.env.BACKEND_INTERNAL_URL || process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

// SECURITY: Allowlist of safe path patterns for PATCH proxy (OWASP A10:2021 - SSRF)
// Only allows paths like /history/{uuid}, /vote/{uuid}, /{uuid}
// Blocks path traversal (..), encoded sequences (%2e), and arbitrary destinations
const SAFE_CHAT_PATH_REGEX = /^\/[a-z][\w-]{0,30}\/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

function isValidChatPath(path: string): boolean {
  if (!path || path === '') return true // Empty path is fine (PATCH to /api/chat itself)
  if (path.includes('..') || path.includes('%') || path.includes('\\')) return false
  return SAFE_CHAT_PATH_REGEX.test(path)
}

// Get API key helper — uses server-side API_KEY (not NEXT_PUBLIC_ since this is a server route)
function getApiKey(request: NextRequest): string | null {
  return process.env.API_KEY ||
         process.env.ORCHESTRATOR_API_KEY ||
         request.headers.get('x-api-key') ||
         null
}

export async function POST(request: NextRequest) {
  try {
    const body = await request.json()
    const apiKey = getApiKey(request)
    const authHeader = request.headers.get('authorization')
    const workspaceId =
      request.headers.get('x-workspace-id') ||
      request.headers.get('x-workspace') ||
      request.headers.get('X-Workspace-ID') ||
      request.headers.get('X-Workspace')

    // Enterprise sends neither: the session cookie travels instead (forwardedSession).
    if (!isEnterprise && !process.env.API_KEY && !authHeader) {
      console.warn('[Chat Proxy] No API_KEY env var and no Authorization header')
    }

    // Build auth headers — send both JWT and API key (backend checks both independently)
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      'Accept': 'text/plain',
    }
    if (authHeader) {
      headers['Authorization'] = authHeader
    }
    if (apiKey) {
      // Only when a key exists — an absent key must not become the literal
      // string 'undefined' (the backend would then reject it as a bad API key).
      if (apiKey) headers['x-api-key'] = apiKey
    }
    if (workspaceId) {
      headers['X-Workspace-ID'] = workspaceId
    }

    // Forward to Python backend
    const backendResponse = await fetch(`${BACKEND_URL}/api/chat`, {
      method: 'POST',
      headers: isEnterprise
        ? enterpriseHeaders(request, 'POST', { 'Content-Type': 'application/json', 'Accept': 'text/plain' })
        : headers,
      body: JSON.stringify(body),
      signal: request.signal,
    })

    if (!backendResponse.ok) {
      return await refusedResponse(backendResponse, 'Backend error')
    }

    // Forward routing headers from backend for frontend consumption
    // Omit hop-by-hop `Connection` header on Edge/HTTP2 streaming responses to avoid ECONNRESET aborts.
    const responseHeaders: Record<string, string> = {
      'Content-Type': 'text/plain; charset=utf-8',
      'Cache-Control': 'no-cache, no-store, must-revalidate',
      'X-Accel-Buffering': 'no',
      'x-vercel-ai-data-stream': 'v1',
    }
    const routingHeaderNames = ['x-routing-agent-id', 'x-routing-confidence', 'x-routing-type', 'x-routing-reasoning', 'x-routing-request-id']
    for (const name of routingHeaderNames) {
      const value = backendResponse.headers.get(name)
      if (value) responseHeaders[name] = value
    }

    // Stream the response through via TransformStream so upstream/client aborts close cleanly without uncaught ECONNRESET.
    if (!backendResponse.body) {
      return new Response(null, { status: 200, headers: responseHeaders })
    }
    const { readable, writable } = new TransformStream()
    void backendResponse.body.pipeTo(writable, { signal: request.signal }).catch(() => {
      // Client disconnected or upstream ended mid-stream; avoid uncaughtException in Next dev/edge server.
    })

    return new Response(readable, {
      status: 200,
      headers: responseHeaders,
    })
  } catch (error: any) {
    if (request.signal.aborted || error?.name === 'AbortError') {
      return new Response(null, { status: 499 })
    }
    console.error('Chat proxy error:', error)
    return new Response(
      JSON.stringify({ error: 'Chat proxy failed' }),
      { status: 500, headers: { 'Content-Type': 'application/json' } }
    )
  }
}

// Handle PATCH requests (for chat updates, voting, etc.)
export async function PATCH(request: NextRequest) {
  try {
    const body = await request.json()
    const apiKey = getApiKey(request)
    const authHeader = request.headers.get('authorization')
    const workspaceId =
      request.headers.get('x-workspace-id') ||
      request.headers.get('x-workspace') ||
      request.headers.get('X-Workspace-ID') ||
      request.headers.get('X-Workspace')

    // Get the path from the request URL to forward to correct backend endpoint
    const url = new URL(request.url)
    const path = url.pathname.replace('/api/chat', '') // Remove /api/chat prefix

    // SECURITY: Validate path to prevent SSRF / path traversal (OWASP A10:2021 - SSRF)
    if (!isValidChatPath(path)) {
      return new Response(
        JSON.stringify({ error: 'Invalid request path' }),
        { status: 400, headers: { 'Content-Type': 'application/json' } }
      )
    }

    // Build auth headers — send both JWT and API key (backend checks both independently)
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
    }
    if (authHeader) {
      headers['Authorization'] = authHeader
    }
    if (apiKey) {
      // Only when a key exists — an absent key must not become the literal
      // string 'undefined' (the backend would then reject it as a bad API key).
      if (apiKey) headers['x-api-key'] = apiKey
    }
    if (workspaceId) {
      headers['X-Workspace-ID'] = workspaceId
    }

    // Forward to Python backend with the same path
    const backendResponse = await fetch(`${BACKEND_URL}/api/chat${path}`, {
      method: 'PATCH',
      headers: isEnterprise ? enterpriseHeaders(request, 'PATCH', { 'Content-Type': 'application/json' }) : headers,
      body: JSON.stringify(body),
    })

    if (!backendResponse.ok) {
      return await refusedResponse(backendResponse, 'Backend PATCH error')
    }

    return new Response(backendResponse.body, {
      status: backendResponse.status,
      headers: {
        'Content-Type': 'application/json',
      },
    })
  } catch (error: any) {
    console.error('Chat PATCH proxy error:', error)
    return new Response(
      JSON.stringify({ error: 'Chat proxy failed' }),
      { status: 500, headers: { 'Content-Type': 'application/json' } }
    )
  }
}
