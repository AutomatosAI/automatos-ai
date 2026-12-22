'use client'

import { useCallback } from 'react'
import { useRouter } from 'next/navigation'

/** The browser's own answer to "is there an earlier page of this app?", where it has one. */
type WindowWithNavigation = Window & { navigation?: { readonly canGoBack: boolean } }

function hasEarlierPage(): boolean {
  const { navigation } = window as WindowWithNavigation
  return navigation ? navigation.canGoBack : window.history.length > 1
}

/** Back to the page you came from, or to `fallback` when this page was opened on its own. */
export function useGoBack(fallback: string): () => void {
  const router = useRouter()
  return useCallback(() => {
    if (hasEarlierPage()) router.back()
    else router.push(fallback)
  }, [router, fallback])
}
