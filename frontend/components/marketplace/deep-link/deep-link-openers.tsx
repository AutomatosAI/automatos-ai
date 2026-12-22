'use client'

/**
 * PRD-270 US-270-09b (K22) — one opener per tab: it reads the link's item (deep-link-loaders.ts)
 * and, once found, renders that tab's own detail modal on it, open. An item that isn't found renders
 * nothing; a failed read says so in a toast and renders nothing.
 *
 * The modals are the tabs' own, unchanged. Opening one adds nothing: an add runs only on the
 * person's click, through the route, permission, who-adds and step-up rules it runs through from its
 * tab (the agent, Playbook and package adds inside their modals; the plugin's here, its tab's one
 * request). Applications left the Marketplace (PRD-286 W2), and
 * LLMs left it for Settings → Models (PRD-287 D4).
 *
 * The plugin modal opens for adding: its tab's remove and admin approval stay on the tab. The
 * Plugins tab keeps which plugins are added in its own state (read as it mounts), so a plugin added
 * here still offers Add on that grid until the tab is next opened; adding it again answers
 * Already added.
 */
import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import type { QueryKey } from '@tanstack/react-query'
import { toast } from 'sonner'

import type { ApiHttpError } from '@/lib/api-client'

import { MarketplaceItemModal } from '../marketplace-item-modal'
import { MarketplacePluginDetailModal } from '../marketplace-plugin-detail-modal'
import { PackageDetailModal } from '../package-detail-modal'
import { addedToast, alreadyAddedToast } from '../words'
import { enablePlugin, enabledPluginIds, loadMarketplaceItem, loadPackage, loadPlugin } from './deep-link-loaders'
import type { DeepLinkItemType, FoundPlugin } from './deep-link-loaders'

export interface OpenerProps {
  /** The link's item: the key its tab's public read answers. */
  readonly item: string
  /** The workspace the Marketplace installs into (the homepage's, an admin's override first). */
  readonly workspaceId: string
  readonly onClose: () => void
}

const DEEP_LINK_KEY = 'marketplace-deep-link'
const CONFLICT = 409
const LOG_PREFIX = '[marketplace]'
export const COULD_NOT_OPEN = 'That Marketplace item could not be opened. Try again from its tab.'

function reportUnopened(error: unknown) {
  console.error(LOG_PREFIX, 'a Marketplace link could not be opened', error)
  toast.error(COULD_NOT_OPEN)
}

/** The link's item, read once; null while it loads, when it isn't found and when the read fails. */
function useLinkedItem<T>(queryKey: QueryKey, load: () => Promise<T | null>): T | null {
  const found = useQuery({ queryKey, queryFn: load, retry: false, refetchOnWindowFocus: false, onError: reportUnopened })
  return found.data ?? null
}

function MarketplaceItemOpener({ item, type, onClose }: OpenerProps & { readonly type: DeepLinkItemType }) {
  const found = useLinkedItem([DEEP_LINK_KEY, type, item], () => loadMarketplaceItem(item, type))
  if (found === null) return null
  return <MarketplaceItemModal itemId={found.id} itemType={type} onClose={onClose} />
}

export function AgentOpener(props: OpenerProps) {
  return <MarketplaceItemOpener {...props} type="agent" />
}

export function PlaybookOpener(props: OpenerProps) {
  return <MarketplaceItemOpener {...props} type="recipe" />
}

export function PackageOpener({ item, onClose }: OpenerProps) {
  const found = useLinkedItem([DEEP_LINK_KEY, 'package', item], () => loadPackage(item))
  if (found === null) return null
  return <PackageDetailModal pkg={found} onClose={onClose} />
}

/** The Plugins tab's add, with its words; true once the plugin is in this workspace. */
async function enableWithToast(workspaceId: string, plugin: FoundPlugin): Promise<boolean> {
  if (!workspaceId) {
    toast.error('No workspace', { description: 'No active workspace found. Please select a workspace.' })
    return false
  }
  try {
    await enablePlugin(workspaceId, plugin.id)
    const added = addedToast('Plugin', plugin.name)
    toast(added.title, { description: added.description })
    return true
  } catch (error) {
    if ((error as ApiHttpError | null)?.status === CONFLICT) {
      const already = alreadyAddedToast(plugin.name)
      toast(already.title, { description: already.description })
      return true
    }
    console.error(LOG_PREFIX, 'adding a plugin failed', error)
    toast.error('The plugin was not added', { description: `${plugin.name} could not be added. Try again in a moment.` })
    return false
  }
}

export function PluginOpener({ item, workspaceId, onClose }: OpenerProps) {
  const found = useLinkedItem([DEEP_LINK_KEY, 'plugin', item], () => loadPlugin(item))
  const enabledHere = useQuery({
    queryKey: [DEEP_LINK_KEY, 'enabled-plugins', workspaceId],
    queryFn: () => enabledPluginIds(workspaceId),
    enabled: found !== null && Boolean(workspaceId),
    retry: false,
    onError: (error: unknown) => console.error(LOG_PREFIX, 'the enabled plugins could not be read', error),
  })
  const [enabling, setEnabling] = useState(false)
  const [enabledNow, setEnabledNow] = useState(false)
  if (found === null) return null
  const enable = () => {
    setEnabling(true)
    void enableWithToast(workspaceId, found)
      .then((enabled) => setEnabledNow((was) => was || enabled))
      .finally(() => setEnabling(false))
  }
  return (
    <MarketplacePluginDetailModal
      open
      pluginId={found.id}
      onClose={onClose}
      isEnabled={enabledNow || Boolean(enabledHere.data?.has(found.id))}
      isEnabling={enabling}
      onEnable={enable}
    />
  )
}
