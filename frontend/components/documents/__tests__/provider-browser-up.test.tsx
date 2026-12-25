/** A drive opened on its chosen folder shows where that folder is, and Up leads out of it. */
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const read = vi.hoisted(() => vi.fn())
vi.mock('@/hooks/use-cloud-storage', () => {
  const answer = { data: [], isLoading: false, error: null, refetch: vi.fn() }
  return { useCloudFolders: (_id: number, path: string) => { read(path); return answer }, useCloudFiles: () => answer }
})

import { trailTo } from '../folder-trail'
import { ProviderBrowser } from '../provider-browser'

const open = (rootFolder?: string) =>
  render(
    <ProviderBrowser
      providerName="Dropbox" state="Not synced yet" connectionId={7} rootFolder={rootFolder}
      onSync={async () => {}} onSelectRootFolder={async () => {}}
    />,
  )
const lastRead = () => read.mock.lastCall?.[0]

beforeEach(() => read.mockReset())
afterEach(cleanup)

describe('the way to a folder', () => {
  it('names each folder of a path, and stands an id under the root', () => {
    expect(trailTo('/Reports/2026').map(({ path }) => path)).toEqual(['/', '/Reports', '/Reports/2026'])
    expect(trailTo('1AbC')).toEqual([{ name: 'Root', path: '/' }, { name: 'Chosen folder', path: '1AbC' }])
    expect(trailTo('/')).toEqual([{ name: 'Root', path: '/' }])
    expect(trailTo(undefined)).toEqual([{ name: 'Root', path: '/' }])
  })
})

describe('a drive with a chosen folder', () => {
  it('opens on that folder, and Up goes to the folder it is in, then to the root', () => {
    open('/Reports/2026')
    expect(lastRead()).toBe('/Reports/2026')
    expect(screen.getByRole('button', { name: '2026' })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Up' }))
    expect(lastRead()).toBe('/Reports')
    fireEvent.click(screen.getByRole('button', { name: 'Up' }))
    expect(lastRead()).toBe('/')
    expect(screen.queryByRole('button', { name: 'Up' })).toBeNull()
  })

  it('goes up to the root from a folder known only by its id', () => {
    open('1AbC')
    expect(lastRead()).toBe('1AbC')
    fireEvent.click(screen.getByRole('button', { name: 'Up' }))
    expect(lastRead()).toBe('/')
  })
})
