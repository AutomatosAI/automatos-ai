'use client'

/**
 * PRD-315 8.1 — the browser tab says the page's name, then the product's (lib/page-title.ts).
 *
 * Mounted once, inside WorkspaceProvider and the query client (components/providers.tsx). The menu is served for
 * each workspace and may be renamed there, so the name is read in the browser, in this one place, and follows it.
 * The server's title stays as the first paint, wherever no name is known (signed out, a public page), and on a page
 * the server gave a title of its own (the 404, a Marketplace item's share card). It draws nothing.
 */
import { Suspense, useEffect, useRef } from 'react'

import { useWorkspaceOptional } from '@/components/workspace-provider'
import { usePageName } from '@/hooks/use-page-name'
import { isSharedTitle, tabTitle } from '@/lib/page-title'

/**
 * Keeps the document's title at `name`'s. Next writes the server's title again when the page changes: whatever was
 * not written here is taken as the server's, and the name is put back over it.
 */
function useTabTitle(name: string | null): void {
  const served = useRef('')
  const written = useRef<string | null>(null)
  useEffect(() => {
    const apply = () => {
      if (document.title !== written.current) served.current = document.title
      const wanted = name !== null && isSharedTitle(served.current) ? tabTitle(name) : served.current
      if (document.title !== wanted) document.title = wanted
      written.current = document.title
    }
    apply()
    const observer = new MutationObserver(apply)
    observer.observe(document.head, { childList: true, characterData: true, subtree: true })
    return () => observer.disconnect()
  }, [name])
  useEffect(() => () => {
    document.title = served.current
  }, [])
}

function NamedTab(): null {
  const signedIn = Boolean(useWorkspaceOptional()?.workspace?.id)
  const name = usePageName()
  useTabTitle(signedIn ? name : null)
  return null
}

export function PageTitle() {
  return (
    <Suspense fallback={null}>
      <NamedTab />
    </Suspense>
  )
}
