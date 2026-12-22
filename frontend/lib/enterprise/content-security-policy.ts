/**
 * PRD-279 US-402 — the enterprise image's Content-Security-Policy, with the media origins the
 * running server was given.
 *
 * Next evaluates next.config.js's `headers()` in `next build`, so a policy written there is fixed
 * in the image. In the enterprise edition the middleware (session-middleware.ts) sets the policy
 * on every response it runs for instead, built by the function next.config.js uses for this
 * edition (enterpriseContentSecurityPolicy, csp-policy.mjs: no Clerk, Automatos or payment host,
 * PRD-277 D-12), with the media origins read from MEDIA_ORIGINS, Automatos Cloud's screenshot path
 * in img-src while ENTERPRISE_CALLS_CLOUD_SYNC is on (cloud-sync-setting.ts), and Composio's app
 * logos in img-src while ENTERPRISE_CALLS_COMPOSIO is on (composio-setting.ts). With no media
 * origin, Cloud sync off and Composio off it is exactly the policy the build put on the paths the
 * middleware never runs for (enterprise-build.js), so it is never looser than the build-time
 * policy, only wider by what the operator named or switched on.
 *
 * The settings are read on each response, as the Edge runtime gives the server's environment, but
 * parsed once per distinct tuple of values: the policy for the last tuple seen is kept, and built
 * again only when any differs. start-up.ts stops the server before it serves anything when a value
 * is bad; should one get here anyway, the policy omits the corresponding source (the strictest
 * answer) and the server log says so once per setting and process, without the value.
 */
import { enterpriseContentSecurityPolicy } from '@/csp-policy.mjs'

import { CLOUD_SYNC_SETTING, parseCloudSync } from './cloud-sync-setting'
import { COMPOSIO_SETTING, parseComposio } from './composio-setting'
import { MEDIA_ORIGINS_SETTING, parseMediaOrigins } from './media-origins'

export const CSP_HEADER = 'Content-Security-Policy'

/** The enterprise policy with `mediaOrigins` in img-src and media-src, Cloud's screenshots while `cloudSync` is on, and Composio's logos while `composio` is on. */
export function enterprisePolicy(mediaOrigins: readonly string[], cloudSync = false, composio = false): string {
  return enterpriseContentSecurityPolicy({
    mediaSources: mediaOrigins.join(' '),
    cloudImages: cloudSync,
    composioLogos: composio,
  })
}

/** The last values seen and their policy (a cache), and the settings whose bad value has been logged. */
let lastPolicy: { readonly raw: string; readonly cloudSync: string; readonly composio: string; readonly policy: string } | null = null
const refusalsLogged = new Set<string>()

function logRefusalOnce(setting: string, message: string): void {
  if (refusalsLogged.has(setting)) return
  refusalsLogged.add(setting)
  console.error(`[content-security-policy] ${message}`)
}

function mediaOriginsFor(raw: string): readonly string[] {
  const parsed = parseMediaOrigins(raw)
  if (parsed.ok) return parsed.origins
  logRefusalOnce(MEDIA_ORIGINS_SETTING, `${parsed.error} The policy names no media origin.`)
  return []
}

function cloudSyncFor(raw: string): boolean {
  const parsed = parseCloudSync(raw)
  if (parsed.ok) return parsed.on
  logRefusalOnce(CLOUD_SYNC_SETTING, `${parsed.error} The policy names no Automatos Cloud screenshot.`)
  return false
}

function composioFor(raw: string): boolean {
  const parsed = parseComposio(raw)
  if (parsed.ok) return parsed.on
  logRefusalOnce(COMPOSIO_SETTING, `${parsed.error} The policy names no Composio app logo.`)
  return false
}

/**
 * The policy for the running server: its MEDIA_ORIGINS (or none if invalid), Automatos Cloud's
 * screenshots only while ENTERPRISE_CALLS_CLOUD_SYNC is on, and Composio app logos only while
 * ENTERPRISE_CALLS_COMPOSIO is on (none for a bad value).
 */
export function runningPolicy(
  raw: string | undefined = process.env.MEDIA_ORIGINS,
  cloudSync: string | undefined = process.env.ENTERPRISE_CALLS_CLOUD_SYNC,
  composio: string | undefined = process.env.ENTERPRISE_CALLS_COMPOSIO,
): string {
  const value = raw ?? ''
  const cloud = cloudSync ?? ''
  const comp = composio ?? ''
  if (lastPolicy === null || lastPolicy.raw !== value || lastPolicy.cloudSync !== cloud || lastPolicy.composio !== comp) {
    lastPolicy = {
      raw: value,
      cloudSync: cloud,
      composio: comp,
      policy: enterprisePolicy(mediaOriginsFor(value), cloudSyncFor(cloud), composioFor(comp)),
    }
  }
  return lastPolicy.policy
}

/** `response`, carrying the running server's policy (the header is set on the response the middleware returns). */
export function withRunningPolicy<T extends Response>(
  response: T,
  raw: string | undefined = process.env.MEDIA_ORIGINS,
  cloudSync: string | undefined = process.env.ENTERPRISE_CALLS_CLOUD_SYNC,
  composio: string | undefined = process.env.ENTERPRISE_CALLS_COMPOSIO,
): T {
  response.headers.set(CSP_HEADER, runningPolicy(raw, cloudSync, composio))
  return response
}
