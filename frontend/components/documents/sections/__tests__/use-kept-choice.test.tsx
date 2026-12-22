/**
 * PRD-291 §4.10, D6 — the one small store behind the Knowledge Base's kept choices (use-kept-choice.ts): the team
 * filter, the database source, and the open tab inside Database and inside Documents. Each is kept per choice and per
 * workspace, in memory, for as long as the app is open; the server render never sees one. `keptOneOf` sends a kept
 * tab that is not one of the tabs back to the default.
 *
 * Each case uses workspace ids of its own, so what one case keeps cannot reach another.
 */
import React from 'react'
import { act, cleanup, renderHook } from '@testing-library/react'
import { renderToString } from 'react-dom/server'
import { afterEach, describe, expect, it } from 'vitest'

import { keptOneOf, useKeptChoice, type KeptChoice } from '../use-kept-choice'
import { useKeptTeamFilter } from '../use-kept-team-filter'

function mount(choice: KeptChoice, workspaceId: string | null | undefined) {
  return renderHook(() => useKeptChoice(choice, workspaceId))
}

afterEach(cleanup)

describe('useKeptChoice', () => {
  it.each<KeptChoice>(['database-source', 'database-tab', 'documents-tab'])(
    'keeps %s when the page mounts again in the same workspace, and starts at the default elsewhere',
    (choice) => {
      const first = mount(choice, `ws-move-${choice}`)
      expect(first.result.current[0]).toBeNull()
      act(() => first.result.current[1]('picked'))
      first.unmount()
      expect(mount(choice, `ws-move-${choice}`).result.current[0]).toBe('picked')
      expect(mount(choice, `ws-other-${choice}`).result.current[0]).toBeNull()
    },
  )

  it('keeps each choice apart from the others in one workspace, the team filter included', () => {
    const team = renderHook(() => useKeptTeamFilter('ws-apart'))
    const source = mount('database-source', 'ws-apart')
    const databaseTab = mount('database-tab', 'ws-apart')
    const documentsTab = mount('documents-tab', 'ws-apart')
    act(() => team.result.current[1]('finance'))
    act(() => source.result.current[1]('7'))
    act(() => databaseTab.result.current[1]('schema'))
    act(() => documentsTab.result.current[1]('search'))
    expect([
      team.result.current[0], source.result.current[0], databaseTab.result.current[0], documentsTab.result.current[0],
    ]).toEqual(['finance', '7', 'schema', 'search'])
    expect(mount('team', 'ws-apart').result.current[0]).toBe('finance')
  })

  it('goes back to the default when set to null, and stays there on the next mount', () => {
    const first = mount('documents-tab', 'ws-reset')
    act(() => first.result.current[1]('upload'))
    act(() => first.result.current[1](null))
    expect(first.result.current[0]).toBeNull()
    first.unmount()
    expect(mount('documents-tab', 'ws-reset').result.current[0]).toBeNull()
  })

  it('draws the default on the server, whatever was kept in this module', () => {
    const picked = mount('database-tab', 'ws-server')
    act(() => picked.result.current[1]('audit'))
    function Probe() {
      const [tab] = useKeptChoice('database-tab', 'ws-server')
      return <span>{tab ?? 'the default tab'}</span>
    }
    expect(renderToString(<Probe />)).toContain('the default tab')
  })
})

describe('keptOneOf', () => {
  const TABS = ['library', 'search', 'upload']

  it('gives the kept value when it is one of the allowed ones', () => {
    expect(keptOneOf('search', TABS, 'library')).toBe('search')
  })

  it.each<[string, string | null]>([
    ['none kept', null],
    ['a tab that is not one of them', 'businessgraph'],
    ['an empty id', ''],
  ])('falls back to the default with %s', (_label, value) => {
    expect(keptOneOf(value, TABS, 'library')).toBe('library')
  })
})
