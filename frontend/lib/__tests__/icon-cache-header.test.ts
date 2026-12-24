/**
 * The icons a workspace can choose are files in public/, which Next serves with max-age=0. next.config.js lets a
 * browser keep them for a day, in every edition, and says nothing about caching any other path.
 */
import { createRequire } from 'module'
import { afterEach, describe, expect, it, vi } from 'vitest'

type Rule = { source: string; headers: Array<{ key: string; value: string }> }

const load = createRequire(import.meta.url)
const CONFIG = load.resolve('../../next.config.js')

async function cacheRules(edition: string): Promise<Array<[string, string]>> {
  vi.stubEnv('NEXT_PUBLIC_AUTH_EDITION', edition)
  // An enterprise build refuses an address of its own (enterprise-build.js).
  vi.stubEnv('NEXT_PUBLIC_API_URL', undefined)
  vi.stubEnv('NEXT_PUBLIC_WS_URL', undefined)
  delete load.cache[CONFIG]
  const rules = await (load(CONFIG) as { headers: () => Promise<Rule[]> }).headers()
  return rules.flatMap(({ source, headers }) =>
    headers.filter((header) => header.key === 'Cache-Control').map((header): [string, string] => [source, header.value]))
}

afterEach(() => {
  vi.unstubAllEnvs()
  delete load.cache[CONFIG]
})

describe('the icon files a workspace can choose', () => {
  it.each(['saas', 'local', 'enterprise'])('are kept by the browser for a day, and nothing else is (%s)', async (edition) => {
    expect(await cacheRules(edition)).toEqual([
      ['/assets/icons/:path*', 'public, max-age=86400, stale-while-revalidate=604800'],
    ])
  })
})
