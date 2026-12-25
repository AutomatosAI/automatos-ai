/** The first save of a template adds its id and nothing else to the draft on screen. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'

const api = vi.hoisted(() => ({
  listTemplates: vi.fn(),
  getVariables: vi.fn(),
  listPresets: vi.fn(),
  createTemplate: vi.fn(),
  updateTemplate: vi.fn(),
}))

vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn() }) }))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() } }))
vi.mock('../api', () => ({ templateBlocksApi: api }))
vi.mock('../PresetPicker', () => ({
  PresetPicker: ({ open, onPick }: any) => (open ? <button onClick={() => onPick(null)}>Blank</button> : null),
}))
vi.mock('../TemplateEditor', () => ({
  TemplateEditor: ({ draft, onChange, onBack, onSave }: any) => (
    <div>
      <input aria-label="Name" value={draft.name} onChange={(e) => onChange({ ...draft, name: e.target.value })} />
      <output>{draft.id ?? 'not saved'}</output>
      <button onClick={onBack}>Back</button>
      <button onClick={onSave}>Save</button>
    </div>
  ),
}))

import { TemplateStudio } from '../TemplateStudio'

// One template on file, so the gallery is not in its empty state (which has a New template button of its own).
const ON_FILE = {
  id: 'on-file', name: 'Letter', description: '', format: 'pdf', category: 'letter', tags: [], version: 1,
  has_blocks: true, is_starter: false, variable_paths: [], data_fields: [], list_fields: [],
}

let finishCreate: (created: { id: string }) => void

const startBlank = async (name: string) => {
  fireEvent.click(await screen.findByRole('button', { name: 'New template' }))
  fireEvent.click(await screen.findByRole('button', { name: 'Blank' }))
  type(name)
}
const type = (name: string) => fireEvent.change(screen.getByLabelText('Name'), { target: { value: name } })
const press = (name: string) => fireEvent.click(screen.getByRole('button', { name }))
const createdOnServer = () => act(async () => finishCreate({ id: 'tpl-1' }))

beforeEach(() => {
  vi.clearAllMocks()
  api.listTemplates.mockResolvedValue([ON_FILE])
  api.getVariables.mockResolvedValue({ variables: [] })
  api.listPresets.mockResolvedValue([])
  api.updateTemplate.mockResolvedValue({})
  api.createTemplate.mockImplementation(() => new Promise((resolve) => { finishCreate = resolve }))
})
afterEach(cleanup)

describe('saving a new template', () => {
  it('keeps what was typed while the save ran, and saves it to the same template next', async () => {
    render(<TemplateStudio />)
    await startBlank('Weekly')
    press('Save')
    type('Weekly report')
    await createdOnServer()

    expect(screen.getByText('tpl-1')).toBeInTheDocument()
    expect(screen.getByLabelText('Name')).toHaveValue('Weekly report')
    press('Save')
    await waitFor(() => expect(api.updateTemplate).toHaveBeenCalledWith('tpl-1', expect.objectContaining({ name: 'Weekly report' })))
  })

  it('does not touch another draft opened before the save finished', async () => {
    render(<TemplateStudio />)
    await startBlank('Weekly')
    press('Save')
    press('Back')
    await startBlank('Invoice')
    await createdOnServer()

    expect(screen.getByText('not saved')).toBeInTheDocument()
    expect(screen.getByLabelText('Name')).toHaveValue('Invoice')
  })
})
