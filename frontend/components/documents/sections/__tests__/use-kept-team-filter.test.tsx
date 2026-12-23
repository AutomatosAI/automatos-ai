/**
 * PRD-291 §4.10, D6 — the Knowledge Base's team filter survives a move between its sections. Each section is its
 * own address, so the page mounts again on every move; the chosen team is kept per workspace, in memory, for as
 * long as the app is open. A mount in another workspace never sees it, and the server render never does either.
 *
 * Each case uses workspace ids of its own, so what one case keeps cannot reach another.
 */
import React from 'react'
import { act, cleanup, renderHook } from '@testing-library/react'
import { renderToString } from 'react-dom/server'
import { afterEach, describe, expect, it } from 'vitest'

import { useKeptTeamFilter } from '../use-kept-team-filter'

function mountIn(workspaceId: string | null | undefined) {
  return renderHook(() => useKeptTeamFilter(workspaceId))
}

afterEach(cleanup)

describe('useKeptTeamFilter', () => {
  it('starts on all teams', () => {
    expect(mountIn('ws-fresh').result.current[0]).toBeNull()
  })

  it('keeps the chosen team when the page mounts again in the same workspace (a move between sections)', () => {
    const first = mountIn('ws-move')
    act(() => first.result.current[1]('finance'))
    expect(first.result.current[0]).toBe('finance')
    first.unmount()

    const next = mountIn('ws-move')
    expect(next.result.current[0]).toBe('finance')
  })

  it('goes back to all teams when the person picks all teams, and stays there on the next mount', () => {
    const first = mountIn('ws-clear')
    act(() => first.result.current[1]('legal'))
    act(() => first.result.current[1](null))
    expect(first.result.current[0]).toBeNull()
    first.unmount()

    expect(mountIn('ws-clear').result.current[0]).toBeNull()
  })

  it("never shows one workspace's team in another, and keeps each workspace's own", () => {
    const one = mountIn('ws-one')
    act(() => one.result.current[1]('finance'))
    const other = mountIn('ws-other')
    expect(other.result.current[0]).toBeNull()
    act(() => other.result.current[1]('support'))
    expect(one.result.current[0]).toBe('finance')
    expect(other.result.current[0]).toBe('support')
  })

  it('follows the workspace when it changes under a mounted page', () => {
    const mounted = renderHook(({ id }: { id: string }) => useKeptTeamFilter(id), { initialProps: { id: 'ws-a' } })
    act(() => mounted.result.current[1]('finance'))
    mounted.rerender({ id: 'ws-b' })
    expect(mounted.result.current[0]).toBeNull()
    mounted.rerender({ id: 'ws-a' })
    expect(mounted.result.current[0]).toBe('finance')
  })

  it('tells every mounted reader of the same workspace', () => {
    const first = mountIn('ws-shared')
    const second = mountIn('ws-shared')
    act(() => first.result.current[1]('ops'))
    expect(second.result.current[0]).toBe('ops')
  })

  it('keeps a pick made before the workspace is known apart from every workspace', () => {
    const unknown = mountIn(undefined)
    act(() => unknown.result.current[1]('early'))
    expect(mountIn(null).result.current[0]).toBe('early')
    expect(mountIn('ws-known').result.current[0]).toBeNull()
    act(() => unknown.result.current[1](null))
  })

  it('draws all teams on the server, whatever was kept in this module', () => {
    const picked = mountIn('ws-server')
    act(() => picked.result.current[1]('finance'))
    function Probe() {
      const [team] = useKeptTeamFilter('ws-server')
      return <span>{team ?? 'all teams'}</span>
    }
    expect(renderToString(<Probe />)).toContain('all teams')
  })
})
