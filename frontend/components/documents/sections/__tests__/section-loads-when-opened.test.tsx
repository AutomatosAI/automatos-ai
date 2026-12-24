/**
 * The Knowledge Base draws one of five sections: Documents comes with the page, and each of the others is fetched when
 * it is opened, with a list's shape in its place until then. Each stand-in below notes that its module was loaded.
 */
import type { ComponentProps } from 'react'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const loaded = vi.hoisted(() => [] as string[])

vi.mock('next/dynamic', async () => ({
  default: (await import('@/components/settings/shell/__tests__/dynamic-double')).dynamicDouble,
}))
vi.mock('../documents-section', () => ({ DocumentsSection: () => <p>The documents</p> }))
vi.mock('../codegraph-section', () => {
  loaded.push('codegraph')
  return { CodeGraphSection: ({ adding }: { adding: boolean }) => <p>{adding ? 'Index a repository' : 'The code'}</p> }
})
vi.mock('../database-section', () => {
  loaded.push('database')
  return { DatabaseSection: () => <p>The databases</p> }
})
vi.mock('../knowledge-graph-section', () => {
  loaded.push('knowledge-graph')
  return { KnowledgeGraphSection: () => <p>The graph</p> }
})
vi.mock('../memory-section', () => {
  loaded.push('memory')
  return { MemorySection: () => <p>The memories</p> }
})

import { KnowledgeSectionBody } from '../knowledge-section-body'

type BodyProps = ComponentProps<typeof KnowledgeSectionBody>

function open(section: BodyProps['section'], adding = false) {
  render(
    <KnowledgeSectionBody section={section} adding={adding} onAddingChange={vi.fn()} documents={[]} team={null}
      teamFilterBar={null} canEdit />,
  )
}

afterEach(cleanup)

describe('a Knowledge Base section loads when it is opened', () => {
  it('Documents is there at once and brings none of the others', () => {
    open('documents')
    expect(screen.getByText('The documents')).toBeInTheDocument()
    expect(loaded).toEqual([])
  })

  it('CodeGraph holds its place while its code is on the way, and brings no other section', async () => {
    open('codegraph', true)
    expect(screen.getByRole('status')).toBeInTheDocument()
    // The head's button was pressed before the section was there: its dialog opens with it.
    expect(await screen.findByText('Index a repository')).toBeInTheDocument()
    expect(screen.queryByRole('status')).toBeNull()
    expect(loaded).toEqual(['codegraph'])
  })
})
