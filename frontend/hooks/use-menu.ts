/**
 * PRD-288 §9.4 — the menu core serves (`GET /api/menu`), through react-query.
 *
 * Only MenuLoader (components/layout/menu-loader.tsx) calls this hook; it puts the answer in the
 * menu store (lib/menu/store.ts), which every menu reads. The key is scoped by workspace id, and
 * anything that changes the menu (a module switched on or off) invalidates the `['menu']` prefix.
 * The answer is checked before it is used (lib/menu/parse.ts): a document of the wrong shape is a
 * failed load, never a half-drawn menu.
 */
import { useQuery } from '@tanstack/react-query'

import { apiClient } from '@/lib/api-client'
import { parseMenuDocument } from '@/lib/menu/parse'
import type { MenuDocument } from '@/lib/menu/types'

export const menuQueryKeys = {
  all: ['menu'] as const,
  workspace: (workspaceId: string | null) => ['menu', workspaceId] as const,
}

export const MENU_REFUSED = 'The server sent a menu this page cannot read.'

/** The served menu, checked; throws when it is not an `automatos-menu/v1` document. */
export async function fetchMenu(): Promise<MenuDocument> {
  const menu = parseMenuDocument(await apiClient.getMenu())
  if (menu === null) throw new Error(MENU_REFUSED)
  return menu
}

/** The menu for this workspace; asks nothing until a workspace is known. */
export function useMenuQuery(workspaceId: string | null) {
  return useQuery<MenuDocument>({
    queryKey: menuQueryKeys.workspace(workspaceId),
    enabled: workspaceId !== null,
    queryFn: fetchMenu,
  })
}
