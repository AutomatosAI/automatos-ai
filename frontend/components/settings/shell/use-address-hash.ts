'use client'

/**
 * PRD-293 §4.3, §4.8 — the hash of the Settings address, followed while a section is open.
 *
 * Next's router moves to an address on the same path without a `hashchange` and draws nothing again, and a
 * section's parts mount before the router has written the new address. So the hash is read once the section has
 * mounted, again on the browser's Back and Forward, and whenever a search result is opened (`announceHash`, called
 * by the result's own click, which the leave question stops first when it asks). Each reading is new, so a result
 * opened twice opens its row twice.
 */
import { useEffect, useState } from 'react'

/** The event a search result sends with the hash of the address it opens. */
export const SETTINGS_HASH_EVENT = 'settings:hash'

export interface AddressHash {
  /** With its `#`, or '' for none. */
  readonly hash: string
  /** Which reading this is: a new one for every move, the same hash included. */
  readonly reading: number
}

/** Says that the page is moving to `href`, so an open section can follow its hash. */
export function announceHash(href: string): void {
  const hash = new URL(href, window.location.href).hash
  window.dispatchEvent(new CustomEvent<string>(SETTINGS_HASH_EVENT, { detail: hash }))
}

/** The address's hash: null until the caller has mounted, then each reading in turn. */
export function useAddressHash(): AddressHash | null {
  const [address, setAddress] = useState<AddressHash | null>(null)
  useEffect(() => {
    let reading = 0
    const take = (hash: string) => {
      reading += 1
      setAddress({ hash, reading })
    }
    const fromAddress = () => take(window.location.hash)
    const fromResult = (event: Event) => take((event as CustomEvent<string>).detail ?? '')
    fromAddress()
    window.addEventListener('popstate', fromAddress)
    window.addEventListener('hashchange', fromAddress)
    window.addEventListener(SETTINGS_HASH_EVENT, fromResult)
    return () => {
      window.removeEventListener('popstate', fromAddress)
      window.removeEventListener('hashchange', fromAddress)
      window.removeEventListener(SETTINGS_HASH_EVENT, fromResult)
    }
  }, [])
  return address
}
