/**
 * PRD-293 US-409 — where Settings → Widget lives and how a site is opened in place: a query parameter on the
 * section's own address (`/settings/widget?open=<site id>`), never a deeper path.
 *
 * A workspace with exactly one site opens it at `/settings/widget`, with no click; its list is still at
 * `/settings/widget?sites=all`, where the open site's way back goes.
 */
import type { Site } from '@/lib/sites/types'
import { settingsSectionHref } from '@/lib/settings/sections'

/** The query parameter that names the open site. */
export const OPEN_SITE_PARAM = 'open'

/** The query parameter that asks for the list, even when the workspace has one site. */
export const SITE_LIST_PARAM = 'sites'
const SITE_LIST_VALUE = 'all'

/** The list of sites. */
export const SITE_LIST_HREF = settingsSectionHref('widget', { params: { [SITE_LIST_PARAM]: SITE_LIST_VALUE } })

/**
 * The site drawn open: the one the address names (null when the workspace has no such site), else the
 * workspace's only site unless the address asks for the list, else none.
 */
export function openSiteOf(
  sites: readonly Site[] | undefined, openId: string | null, listAsked: boolean,
): Site | null {
  if (sites === undefined) return null
  if (openId !== null) return sites.find((site) => site.id === openId) ?? null
  return !listAsked && sites.length === 1 ? sites[0] : null
}

/** Where the widget's public key is made: Settings → API keys. */
export const WIDGET_KEY_HREF = settingsSectionHref('api-keys')

/** Where a channel is connected or activated: Settings → Channels. */
export const CHANNELS_HREF = settingsSectionHref('channels')

export function siteHref(siteId: string): string {
  return settingsSectionHref('widget', { params: { [OPEN_SITE_PARAM]: siteId } })
}
