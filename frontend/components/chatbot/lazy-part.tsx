'use client'

/**
 * A part of the page whose code is fetched apart from it, when it is first drawn or ahead of that with `preload`.
 *
 * Used where next/dynamic falls short: a part fetched ahead is drawn on its first render, with no placeholder in
 * between; and when the code cannot be fetched (offline, or a new release replaced the files) the part says so in its
 * own place and can try again, where next/dynamic would take the whole page down.
 */
import { useCallback, useEffect, useState, type ComponentType } from 'react'

import { Button } from '@/components/ui/button'

/** Where a browser cannot say it is idle: long enough for the page's own first requests. */
const IDLE_FALLBACK_MS = 2_000

export interface LazyPart<P> {
  (props: P): JSX.Element
  /** Fetches the code now. A failure is left to the part itself, which fetches again when it is drawn. */
  preload: () => void
}

function PartNotLoaded({ onRetry, onClose }: { readonly onRetry: () => void; readonly onClose?: () => void }) {
  return (
    <div
      role="alert"
      className="flex h-full min-h-[8rem] flex-col items-center justify-center gap-3 rounded-xl bg-background p-4 text-center text-sm text-muted-foreground"
    >
      <p>This part of the page could not be loaded. Try again, or reload the page.</p>
      <div className="flex gap-2">
        <Button type="button" variant="outline" size="sm" onClick={onRetry}>
          Try again
        </Button>
        {onClose && (
          <Button type="button" variant="ghost" size="sm" onClick={onClose}>
            Close
          </Button>
        )}
      </div>
    </div>
  )
}

/**
 * `Waiting` holds the part's place while its code is on the way: give it the part's own size. A part that holds its own
 * way out needs `close`, what its close button does: without its code the message in its place offers it instead.
 */
export function lazyPart<P extends object>(
  load: () => Promise<ComponentType<P>>,
  Waiting?: ComponentType,
  close?: (props: P) => void,
): LazyPart<P> {
  // The part's code, the same for everyone; never what it shows.
  let loaded: ComponentType<P> | null = null
  const fetchPart = async (): Promise<ComponentType<P>> => {
    const part = await load()
    loaded = part
    return part
  }

  function Part(props: P) {
    const [Loaded, setLoaded] = useState<ComponentType<P> | null>(() => loaded)
    const [failed, setFailed] = useState(false)
    const [closed, setClosed] = useState(false)

    const fetchNow = useCallback(() => {
      setFailed(false)
      fetchPart().then(
        (part) => setLoaded(() => part),
        (error: unknown) => {
          console.error('A part of the page could not be loaded:', error)
          setFailed(true)
        },
      )
    }, [])
    useEffect(() => {
      if (!Loaded) fetchNow()
    }, [Loaded, fetchNow])

    if (Loaded) return <Loaded {...props} />
    if (closed) return <></>
    if (failed) {
      const closePart = () => {
        setClosed(true)
        close?.(props)
      }
      return <PartNotLoaded onRetry={fetchNow} onClose={close && closePart} />
    }
    return <>{Waiting && <Waiting />}</>
  }

  const preload = () => {
    if (loaded) return
    fetchPart().catch((error: unknown) => console.warn('A part of the page could not be fetched ahead:', error))
  }
  return Object.assign(Part, { preload })
}

/** Runs `preload` once the browser has nothing better to do, while `wanted`. */
export function usePreloadWhenIdle(preload: () => void, wanted: boolean): void {
  useEffect(() => {
    if (!wanted) return
    if (typeof window.requestIdleCallback !== 'function') {
      const timer = window.setTimeout(preload, IDLE_FALLBACK_MS)
      return () => window.clearTimeout(timer)
    }
    const idle = window.requestIdleCallback(preload)
    return () => window.cancelIdleCallback(idle)
  }, [preload, wanted])
}
