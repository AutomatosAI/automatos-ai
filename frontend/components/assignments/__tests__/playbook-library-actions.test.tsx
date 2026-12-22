/**
 * The Studio Playbook library gets the actions Classic's card has: Details,
 * the latest run, Edit, Delete and Run, on the grid's card and on the list's
 * row. Before, a card was one button that only opened the Run dialog, so under
 * the Studio style and every theme a Playbook could not be viewed, edited or
 * deleted.
 *
 * The dialogs are the shared `PlaybookDialogs`, loaded through next/dynamic
 * only when one opens; here they are a stub that shows the state it was given.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, cleanup, fireEvent, waitFor, within } from '@testing-library/react'
import type { ComponentType } from 'react'
import type { PlaybookDialogsProps } from '@/components/workflows/playbook-dialogs'

const nav = vi.hoisted(() => ({ push: vi.fn() }))
const api = vi.hoisted(() => ({ getRecipeExecutions: vi.fn(), execute: vi.fn(), refetch: vi.fn() }))
const toasts = vi.hoisted(() => ({ shown: vi.fn(), error: vi.fn() }))
const library = vi.hoisted(() => ({ items: [] as Array<Record<string, unknown>>, failed: false }))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: nav.push }),
  usePathname: () => '/assignments',
  useSearchParams: () => new URLSearchParams('tab=playbooks'),
}))
vi.mock('@/hooks/use-mobile', () => ({ useIsMobile: () => false, useIsTabletOrBelow: () => false }))
vi.mock('@/lib/auth-hooks', () => ({ useUser: () => ({ user: { id: 'u-1' } }) }))
vi.mock('@/hooks/use-playbook-api', () => ({
  useWorkflowPlaybooks: () => ({
    data: library.failed ? undefined : { items: library.items, total: library.items.length },
    isLoading: false,
    isError: library.failed,
    refetch: api.refetch,
  }),
  useExecutePlaybook: () => ({ mutateAsync: api.execute, mutate: api.execute, isPending: false }),
}))
vi.mock('@/lib/api-client', () => ({ apiClient: { getRecipeExecutions: api.getRecipeExecutions } }))
vi.mock('sonner', () => ({ toast: Object.assign(toasts.shown, { error: toasts.error }) }))
// next/dynamic as React.lazy: the module loads when the component first renders.
vi.mock('next/dynamic', async () => {
  const React = await import('react')
  return {
    default: (load: () => Promise<ComponentType<Record<string, unknown>>>) => {
      const Lazy = React.lazy(async () => ({ default: await load() }))
      return function Dynamic(props: Record<string, unknown>) {
        return React.createElement(React.Suspense, { fallback: null }, React.createElement(Lazy, props))
      }
    },
  }
})
vi.mock('@/components/workflows/playbook-dialogs', () => ({
  PlaybookDialogs: ({ dialog, onRun, onViewExecution }: PlaybookDialogsProps) => {
    const { state } = dialog
    const playbook = state.kind === 'view' || state.kind === 'delete' ? state.playbook : null
    const shown = playbook?.name ?? (state.kind === 'edit' ? state.initialData.name : '')
    return (
      <div data-testid="playbook-dialogs" data-kind={state.kind} data-address={state.kind === 'edit' ? state.playbookId : ''}>
        <span data-testid="dialog-playbook">{shown}</span>
        {playbook && (
          <>
            <button type="button" onClick={() => onRun(playbook)}>stub execute</button>
            <button type="button" onClick={() => onViewExecution(playbook, 'exec-9')}>stub open run</button>
          </>
        )}
      </div>
    )
  },
}))

import { PlaybooksBody } from '../studio/playbooks-body'

const DIGEST = {
  id: 7,
  template_id: 'weekly-digest-1',
  name: 'Weekly digest',
  description: 'Summarise the week.',
  use_count: 4,
  steps: [{ step_id: 's1', order: 1, agent_id: 3, prompt_template: 'Summarise' }],
}
const SYSTEM = { id: 9, template_id: 'platform-health', name: 'Platform health', is_system: true, use_count: 2, steps: [] }
const FRESH = { id: 8, name: 'Fresh idea', use_count: 0, steps: [] }

const button = (name: string) => screen.getByRole('button', { name })
const noButton = (name: string) => expect(screen.queryByRole('button', { name })).toBeNull()

beforeEach(() => {
  library.items = [DIGEST, SYSTEM, FRESH]
  library.failed = false
  api.execute.mockReset()
  api.refetch.mockReset()
  nav.push.mockReset()
  api.getRecipeExecutions.mockReset()
  toasts.shown.mockReset()
  toasts.error.mockReset()
})
afterEach(cleanup)

describe('a Studio library card', () => {
  it('shows Details, the latest run, Edit, Delete and Run, each named for its Playbook', () => {
    render(<PlaybooksBody />)
    for (const name of ['Details of', 'Latest run of', 'Edit', 'Delete', 'Run']) {
      expect(button(`${name} Weekly digest`)).toHaveAttribute('type', 'button')
    }
  })

  it('offers the latest run only once the Playbook has run', () => {
    render(<PlaybooksBody />)
    noButton('Latest run of Fresh idea')
    expect(button('Edit Fresh idea')).toBeInTheDocument()
  })

  it('never offers Edit or Delete on a system Playbook', () => {
    render(<PlaybooksBody />)
    noButton('Edit Platform health')
    noButton('Delete Platform health')
    expect(button('Details of Platform health')).toBeInTheDocument()
    expect(button('Run Platform health')).toBeInTheDocument()
  })

  it("is a container: the card's body is the one button that opens the Run dialog", () => {
    const { container } = render(<PlaybooksBody />)
    const card = screen.getByText('Weekly digest').closest('.pb-card')
    expect(card?.tagName).toBe('DIV')
    expect(container.querySelector('button button')).toBeNull()

    fireEvent.click(screen.getByText('Weekly digest'))

    expect(nav.push).toHaveBeenCalledWith('/playbooks?id=weekly-digest-1')
  })

  it("Run takes the same run path, and the buttons never reach the card's body", async () => {
    render(<PlaybooksBody />)
    fireEvent.click(button('Run Weekly digest'))
    expect(nav.push).toHaveBeenCalledTimes(1)
    expect(nav.push).toHaveBeenCalledWith('/playbooks?id=weekly-digest-1')

    fireEvent.click(button('Edit Weekly digest'))
    expect(await screen.findByTestId('playbook-dialogs')).toHaveAttribute('data-kind', 'edit')
    expect(nav.push).toHaveBeenCalledTimes(1)
  })
})

describe("a card's dialogs", () => {
  it('an idle library mounts no dialog', () => {
    render(<PlaybooksBody />)
    expect(screen.queryByTestId('playbook-dialogs')).toBeNull()
  })

  it('Details opens the details for that Playbook', async () => {
    render(<PlaybooksBody />)
    fireEvent.click(button('Details of Platform health'))

    const dialogs = await screen.findByTestId('playbook-dialogs')
    expect(dialogs).toHaveAttribute('data-kind', 'view')
    expect(screen.getByTestId('dialog-playbook')).toHaveTextContent('Platform health')
  })

  it("Edit opens the editor with that Playbook's address and values", async () => {
    render(<PlaybooksBody />)
    fireEvent.click(button('Edit Weekly digest'))

    const dialogs = await screen.findByTestId('playbook-dialogs')
    expect(dialogs).toHaveAttribute('data-kind', 'edit')
    expect(dialogs).toHaveAttribute('data-address', 'weekly-digest-1')
    expect(screen.getByTestId('dialog-playbook')).toHaveTextContent('Weekly digest')
  })

  it('Delete asks to confirm for that Playbook', async () => {
    render(<PlaybooksBody />)
    fireEvent.click(button('Delete Fresh idea'))

    const dialogs = await screen.findByTestId('playbook-dialogs')
    expect(dialogs).toHaveAttribute('data-kind', 'delete')
    expect(screen.getByTestId('dialog-playbook')).toHaveTextContent('Fresh idea')
  })

  it("the details' Execute takes the run path, and a run picked there opens its page", async () => {
    render(<PlaybooksBody />)
    fireEvent.click(button('Details of Weekly digest'))
    await screen.findByTestId('playbook-dialogs')

    fireEvent.click(screen.getByText('stub execute'))
    expect(nav.push).toHaveBeenLastCalledWith('/playbooks?id=weekly-digest-1')

    fireEvent.click(screen.getByText('stub open run'))
    expect(nav.push).toHaveBeenLastCalledWith('/activity/execution?id=exec-9&recipeId=weekly-digest-1')
  })
})

describe('the latest-run button', () => {
  it('asks for nothing when the library loads', () => {
    render(<PlaybooksBody />)
    expect(api.getRecipeExecutions).not.toHaveBeenCalled()
  })

  it('opens the run page for the newest run the API answers', async () => {
    api.getRecipeExecutions.mockResolvedValue({ items: [{ id: 41, execution_id: 'exec-41' }] })
    render(<PlaybooksBody />)

    fireEvent.click(button('Latest run of Weekly digest'))

    await waitFor(() =>
      expect(nav.push).toHaveBeenCalledWith('/activity/execution?id=exec-41&recipeId=weekly-digest-1'),
    )
    expect(api.getRecipeExecutions).toHaveBeenCalledWith('weekly-digest-1', { limit: 1 })
  })

  it('reads a bare list, and a run known only by its number', async () => {
    api.getRecipeExecutions.mockResolvedValue([{ id: 42 }])
    render(<PlaybooksBody />)

    fireEvent.click(button('Latest run of Platform health'))

    await waitFor(() =>
      expect(nav.push).toHaveBeenCalledWith('/activity/execution?id=42&recipeId=platform-health'),
    )
  })

  it('says so when the Playbook has no run', async () => {
    api.getRecipeExecutions.mockResolvedValue({ items: [] })
    render(<PlaybooksBody />)

    fireEvent.click(button('Latest run of Weekly digest'))

    await waitFor(() =>
      expect(toasts.shown).toHaveBeenCalledWith('No runs yet', {
        description: '"Weekly digest" has not run yet.',
      }),
    )
    expect(nav.push).not.toHaveBeenCalled()
  })

  it('treats a run that carries no id as no run, and opens no address', async () => {
    api.getRecipeExecutions.mockResolvedValue({ items: [{ status: 'completed' }] })
    render(<PlaybooksBody />)

    fireEvent.click(button('Latest run of Weekly digest'))

    await waitFor(() => expect(toasts.shown).toHaveBeenCalledWith('No runs yet', expect.anything()))
    expect(nav.push).not.toHaveBeenCalled()
  })

  it('says so when the request fails', async () => {
    api.getRecipeExecutions.mockRejectedValue(new Error('The server is busy'))
    render(<PlaybooksBody />)

    fireEvent.click(button('Latest run of Weekly digest'))

    await waitFor(() =>
      expect(toasts.error).toHaveBeenCalledWith('Could not open the latest run', { description: 'The server is busy' }),
    )
    expect(nav.push).not.toHaveBeenCalled()
  })
})

describe('the list view', () => {
  it("each row carries the same actions, and the row's own click stays the run path", async () => {
    render(<PlaybooksBody />)
    fireEvent.click(screen.getByRole('button', { name: /List/ }))
    const row = screen.getByText('Weekly digest').closest('tr') as HTMLElement

    for (const name of ['Details of', 'Latest run of', 'Edit', 'Delete', 'Run']) {
      expect(within(row).getByRole('button', { name: `${name} Weekly digest` })).toBeInTheDocument()
    }
    const systemRow = screen.getByText('Platform health').closest('tr') as HTMLElement
    expect(within(systemRow).queryByRole('button', { name: 'Edit Platform health' })).toBeNull()

    fireEvent.click(within(row).getByRole('button', { name: 'Edit Weekly digest' }))
    expect(nav.push).not.toHaveBeenCalled()
    expect(await screen.findByTestId('playbook-dialogs')).toHaveAttribute('data-kind', 'edit')

    fireEvent.click(row)
    expect(nav.push).toHaveBeenCalledWith('/playbooks?id=weekly-digest-1')
  })
})

describe('a Featured Playbook (PRD-315 2.22)', () => {
  it('opens the Run dialog as every other card does, and starts no run', () => {
    library.items = [{ ...DIGEST, is_featured: true }, FRESH]
    const { container } = render(<PlaybooksBody />)
    const strip = container.querySelector('.mkt-strip') as HTMLElement

    fireEvent.click(within(strip).getByText('Weekly digest'))

    expect(nav.push).toHaveBeenCalledTimes(1)
    expect(nav.push).toHaveBeenCalledWith('/playbooks?id=weekly-digest-1')
    expect(api.execute).not.toHaveBeenCalled()
  })
})

describe('when a Playbook runs (PRD-315 2.21)', () => {
  const scheduled = (cron: string) => ({ ...DIGEST, schedule_config: { type: 'cron', cron_expression: cron } })

  it.each([
    ['*/15 * * * *', /^Every 15 minutes$/],
    ['0 9 * * 1-5', /^Weekdays at 09:00/],
  ])('says %s in words, on the card and in the list', (cron, words) => {
    library.items = [scheduled(cron)]
    const { container } = render(<PlaybooksBody />)
    expect(screen.getByText(words)).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /List/ }))
    expect(within(screen.getByRole('table')).getByText(words)).toBeInTheDocument()
    expect(container).not.toHaveTextContent(cron)
  })

  it('shows a schedule it cannot put in words as it was written', () => {
    library.items = [scheduled('5-20/5 9 * * 1#2')]
    render(<PlaybooksBody />)
    expect(screen.getByText('5-20/5 9 * * 1#2')).toBeInTheDocument()
  })
})

describe('a library with nothing to list (PRD-315 3.5, 3.7)', () => {
  it('with no Playbooks, is one card whose button makes the first one', () => {
    library.items = []
    const onCreate = vi.fn()
    render(<PlaybooksBody onCreate={onCreate} />)
    const card = screen.getByText('No playbooks yet').closest('.pg-panel') as HTMLElement
    fireEvent.click(within(card).getByRole('button', { name: 'New playbook' }))
    expect(onCreate).toHaveBeenCalledTimes(1)
  })

  it('that could not be read, says so and asks again', () => {
    library.failed = true
    render(<PlaybooksBody />)
    expect(screen.getByRole('alert')).toHaveTextContent('Playbooks did not load')
    expect(screen.queryByText('No playbooks yet')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(api.refetch).toHaveBeenCalledTimes(1)
  })
})
