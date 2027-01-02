/**
 * Where the addresses of the old PDLC page now go. It was one page with tabs (`?tab=`), a form it opened
 * (`?open=connect`) and parts it scrolled to (`#blueprints-<app>`); each is a page of its own now. Links already sent
 * in chat and in notices keep the old form.
 */
export const PDLC_HREF = {
  apps: '/pdlc',
  connect: '/pdlc/connect',
  check: '/pdlc/check',
  build: '/pdlc/build',
  settings: '/pdlc/settings',
  hosting: '/pdlc/targets',
  reviews: '/pdlc/reviews',
  lessons: '/pdlc/compound',
  trajectories: '/pdlc/trajectories',
} as const

const PAGE_OF_TAB = new Map<string, string>([
  ['targets', PDLC_HREF.hosting],
  ['clusters', PDLC_HREF.hosting],
  ['reviews', PDLC_HREF.reviews],
  ['compound', PDLC_HREF.lessons],
  ['learnings', PDLC_HREF.lessons],
])
const BLUEPRINTS_HASH = /^#blueprints-(.+)$/

export function pdlcAppHref(appId: string): string {
  return `/pdlc/apps/${encodeURIComponent(appId)}`
}

export function pdlcChangeHref(runId: string): string {
  return `/pdlc/changes/${encodeURIComponent(runId)}`
}

function decoded(text: string): string {
  try {
    return decodeURIComponent(text)
  } catch {
    return text
  }
}

function withRest(page: string, params: URLSearchParams, hash: string): string {
  const query = params.toString()
  return `${page}${query ? `?${query}` : ''}${hash}`
}

/** The new address of `/pdlc<search><hash>`, or null when the front page is what it asked for. */
export function movedPdlcAddress(search: string, hash: string): string | null {
  const params = new URLSearchParams(search)
  const page = params.get('open') === 'connect' ? PDLC_HREF.connect : PAGE_OF_TAB.get(params.get('tab') ?? '')
  params.delete('open')
  params.delete('tab')
  if (page) return withRest(page, params, hash)
  if (hash === '#learnings') return withRest(PDLC_HREF.lessons, params, '')
  const app = BLUEPRINTS_HASH.exec(hash)?.[1]
  return app ? withRest(pdlcAppHref(decoded(app)), params, hash) : null
}
