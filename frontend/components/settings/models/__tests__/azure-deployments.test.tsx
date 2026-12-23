/**
 * PRD-287 US-304 (with US-204 and US-307) — one scope's Azure deployments (`AzureDeployments`): the list, naming
 * one, changing one, a refused removal shown in the server's own sentence, a list that may not be changed drawn
 * without actions with its notice, and the install's list read from the install's route.
 *
 * Which scopes Settings → Models draws for whom, and when a workspace's list may be changed, is the section's
 * call: its tests are in sections/models/__tests__.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), patch: vi.fn(), delete: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ({ workspace: { id: 'ws-1', role: 'owner' }, isLoading: false }),
}))
// The base model is typed in these tests; the popup has its own.
vi.mock('@/components/models/model-popup', () => ({ ModelPopup: () => null }))

import { AzureDeployments } from '../azure/azure-deployments'
import type { DeploymentScope } from '../azure/deployment-types'
import {
  CANCEL, FIELD_MODEL, FIELD_NAME, INSTALL_DEPLOYMENTS, INSTALL_DEPLOYMENTS_DESCRIPTION, NAME_A_DEPLOYMENT, NOT_ON_OWN_KEY,
  REMOVE_DEPLOYMENT_LINE, SAVE_DEPLOYMENT, YOUR_DEPLOYMENTS, YOUR_DEPLOYMENTS_DESCRIPTION,
} from '../azure/deployment-copy'
import { DEPLOYMENT, INSTALL_DEPLOYMENT, modelsRouteAnswer } from './models-world'

const WAIT = { timeout: 3000 }
const WORKSPACE_PATH = '/api/marketplace/llm/azure/deployments'
const IN_USE = 'Two agents run on prod-gpt. Move them to another model first.'

interface Setup {
  scope?: DeploymentScope
  writable?: boolean
  notice?: string | null
}

function renderList({ scope = 'workspace', writable = true, notice = null }: Setup = {}) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  const words = scope === 'install'
    ? { title: INSTALL_DEPLOYMENTS, description: INSTALL_DEPLOYMENTS_DESCRIPTION }
    : { title: YOUR_DEPLOYMENTS, description: YOUR_DEPLOYMENTS_DESCRIPTION }
  render(<AzureDeployments scope={scope} {...words} writable={writable} notice={notice} />, { wrapper })
}

async function workspaceSection(): Promise<HTMLElement> {
  const section = await waitFor(() => screen.getByTestId('azure-deployments-workspace'), WAIT)
  await waitFor(() => expect(within(section).getAllByTestId('deployment-row').length).toBe(1), WAIT)
  return section
}

function typeInto(section: HTMLElement, label: string, value: string): void {
  fireEvent.change(within(section).getByLabelText(label), { target: { value } })
}

beforeEach(() => {
  Object.values(api).forEach((fn) => fn.mockReset())
  api.get.mockImplementation(modelsRouteAnswer)
})

afterEach(cleanup)

describe('your deployments', () => {
  it('lists each deployment with the model it runs', async () => {
    renderList()
    const row = within(await workspaceSection()).getByTestId('deployment-row')
    expect(row).toHaveAttribute('data-deployment', 'prod-gpt')
    expect(row.textContent).toContain('Production GPT')
    expect(row.textContent).toContain('runs gpt-4o')
  })

  it('names a deployment with the model it runs', async () => {
    api.post.mockResolvedValue({ ...DEPLOYMENT, id: 9, model_id: 'eu-gpt', display_name: 'eu-gpt' })
    renderList()
    const section = await workspaceSection()

    fireEvent.click(within(section).getByRole('button', { name: NAME_A_DEPLOYMENT }))
    typeInto(section, FIELD_NAME, 'eu-gpt')
    typeInto(section, FIELD_MODEL, 'gpt-4o')
    fireEvent.click(within(section).getByRole('button', { name: SAVE_DEPLOYMENT }))

    await waitFor(() => expect(api.post).toHaveBeenCalledWith(WORKSPACE_PATH, {
      model_id: 'eu-gpt', base_model: 'gpt-4o', display_name: undefined, context_window: undefined,
    }), WAIT)
  })

  it('changes which model a deployment runs, sending only what changed', async () => {
    api.patch.mockResolvedValue({ ...DEPLOYMENT, model_family: 'gpt-4.1' })
    renderList()
    const section = await workspaceSection()

    fireEvent.click(within(section).getByRole('button', { name: 'Change Production GPT' }))
    expect(within(section).getByLabelText(FIELD_NAME)).toBeDisabled()
    typeInto(section, FIELD_MODEL, 'gpt-4.1')
    fireEvent.click(within(section).getByRole('button', { name: SAVE_DEPLOYMENT }))

    await waitFor(() => expect(api.patch).toHaveBeenCalledWith(`${WORKSPACE_PATH}/7`, {
      base_model: 'gpt-4.1', display_name: undefined, context_window: undefined,
    }), WAIT)
  })

  /** Presses Remove on the one deployment, and hands back the question (PRD-315 8.5). */
  async function askToRemove(): Promise<{ section: HTMLElement; question: HTMLElement }> {
    renderList()
    const section = await workspaceSection()
    fireEvent.click(within(section).getByRole('button', { name: 'Remove Production GPT' }))
    return { section, question: screen.getByRole('alertdialog', { name: 'Remove Production GPT?' }) }
  }

  it('asks before one is removed, and Cancel removes nothing', async () => {
    const { question } = await askToRemove()
    expect(question).toHaveTextContent(REMOVE_DEPLOYMENT_LINE)
    fireEvent.click(within(question).getByRole('button', { name: CANCEL }))
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
    expect(api.delete).not.toHaveBeenCalled()
  })

  it('removes it on Remove, and the question closes', async () => {
    api.delete.mockResolvedValue(undefined)
    const { question } = await askToRemove()
    fireEvent.click(within(question).getByRole('button', { name: 'Remove' }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument(), WAIT)
    expect(api.delete).toHaveBeenCalledWith(`${WORKSPACE_PATH}/7`)
  })

  it('a refused removal is shown in the server’s own sentence, in the question, and the deployment stays', async () => {
    api.delete.mockRejectedValue(new Error(IN_USE))
    const { section, question } = await askToRemove()
    fireEvent.click(within(question).getByRole('button', { name: 'Remove' }))

    await waitFor(() => expect(within(question).getByTestId('deployments-refusal').textContent).toBe(IN_USE), WAIT)
    expect(api.delete).toHaveBeenCalledWith(`${WORKSPACE_PATH}/7`)
    expect(screen.getByRole('alertdialog')).toBeInTheDocument()
    expect(within(section).getAllByTestId('deployment-row')).toHaveLength(1)
  })

  it('a list that may not be changed is drawn without actions, with its notice', async () => {
    renderList({ writable: false, notice: NOT_ON_OWN_KEY })
    const section = await workspaceSection()

    expect(within(section).getByTestId('deployments-notice').textContent).toBe(NOT_ON_OWN_KEY)
    expect(within(section).queryByRole('button', { name: NAME_A_DEPLOYMENT })).toBeNull()
    expect(within(section).queryByRole('button', { name: /^Remove / })).toBeNull()
  })
})

describe('this install’s deployments', () => {
  it('are read from the install’s route, and can be named', async () => {
    renderList({ scope: 'install' })
    const section = await waitFor(() => screen.getByTestId('azure-deployments-install'), WAIT)

    await waitFor(() => expect(within(section).getByTestId('deployment-row')).toHaveAttribute('data-deployment', INSTALL_DEPLOYMENT.model_id), WAIT)
    expect(within(section).getByRole('button', { name: NAME_A_DEPLOYMENT })).toBeInTheDocument()
    expect(api.get).toHaveBeenCalledWith('/api/models/azure/deployments')
  })

  it('tell the admin the name is shown to every workspace on the install', async () => {
    renderList({ scope: 'install' })
    const section = await waitFor(() => screen.getByTestId('azure-deployments-install'), WAIT)

    expect(section.textContent).toContain('The name is shown to every workspace on this install')
    expect(section.textContent).toContain(INSTALL_DEPLOYMENTS_DESCRIPTION)
  })
})
