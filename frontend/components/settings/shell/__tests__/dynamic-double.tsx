/**
 * `next/dynamic` as React.lazy, for a test of a part that loads when it is opened: its code is fetched when it is
 * first drawn, and its `loading` part is drawn until then. As in Next, a part with no `loading` gets no Suspense
 * boundary of its own, so what is drawn around it waits for it too. A test mocks the module with
 * `vi.mock('next/dynamic', async () => ({ default: (await import('…/dynamic-double')).dynamicDouble }))`.
 */
import { Suspense, createElement, lazy, type ComponentType } from 'react'

type Loaded = ComponentType<Record<string, unknown>>

export function dynamicDouble(load: () => Promise<Loaded | { readonly default: Loaded }>, options?: { readonly loading?: ComponentType }) {
  const Lazy = lazy(async () => {
    const loaded = await load()
    return { default: typeof loaded === 'function' ? loaded : loaded.default }
  })
  const Loading = options?.loading
  return function Dynamic(props: Record<string, unknown>) {
    const part = createElement(Lazy, props)
    return Loading ? createElement(Suspense, { fallback: createElement(Loading) }, part) : part
  }
}
