'use client'

/**
 * PRD-300 §5.14 (US-210) — a tile's feed state, read from the surface's data at `/feeds/<key>` and kept current as
 * the `/data` message replaces `/feeds`. The library's data model tells a subscriber when the path or any parent of
 * it changes. The state is read by Data's parser: one it does not know reads as no state, and the tile waits for
 * its first figures.
 */
import { useEffect, useState } from 'react'
import { useA2uiSurface } from '@a2ui/react'

import { FEEDS_ROOT } from '@/lib/a2ui/limits'
import { parseFeedState } from '@/lib/dashboards/parse'
import type { FeedState } from '@/lib/dashboards/types'

function feedPath(key: string): string {
  return `/${FEEDS_ROOT}/${key}`
}

/** The state of the feed `key` on the enclosing surface; undefined with no key, no surface or no readable state. */
export function useFeedState(key: string | null): FeedState | undefined {
  const surface = useA2uiSurface()
  const [state, setState] = useState<FeedState | undefined>(() =>
    key === null || surface === undefined ? undefined : parseFeedState(surface.dataModel.get(feedPath(key))) ?? undefined,
  )

  useEffect(() => {
    if (key === null || surface === undefined) {
      setState(undefined)
      return undefined
    }
    const subscription = surface.dataModel.subscribe<unknown>(feedPath(key), (value) => {
      setState(parseFeedState(value) ?? undefined)
    })
    setState(parseFeedState(subscription.value) ?? undefined)
    return () => subscription.unsubscribe()
  }, [key, surface])

  return state
}
