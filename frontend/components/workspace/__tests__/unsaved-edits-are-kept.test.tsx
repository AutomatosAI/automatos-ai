/**
 * A file that changes on disk while someone edits it: the unsaved edits stay, and only their own
 * Reload drops them. A file with no unsaved edits shows the new version at once.
 */
import { act, renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const toastMock = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn(), warning: vi.fn() }))
const api = vi.hoisted(() => ({ saveWorkspaceFile: vi.fn() }))
vi.mock('sonner', () => ({ toast: toastMock }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import type { OpenFileTab } from '../../widgets/types'
import { useEditorTabs } from '../use-editor-tabs'

const disk = new Map<string, string>()
const fetchFile = vi.fn()

const readDisk = async (path: string): Promise<OpenFileTab | null> => {
  const content = disk.get(path)
  return content === undefined ? null : { path, name: path, language: 'plaintext', content, isLoading: false }
}

async function editorWith(...paths: string[]) {
  const hook = renderHook(() => useEditorTabs('ws-1', fetchFile))
  for (const path of paths) {
    act(() => hook.result.current.openFile(path))
    await waitFor(() => expect(tab(hook.result, path)?.content).toBeDefined())
  }
  return hook.result
}

type Editor = Awaited<ReturnType<typeof editorWith>>
const tab = (editor: { current: ReturnType<typeof useEditorTabs> }, path: string) =>
  editor.current.openTabs.find((t) => t.path === path)
const agentWrites = async (editor: Editor, path: string, content: string) => {
  disk.set(path, content)
  await act(async () => editor.current.openWrittenFile(path))
}
const chooseReload = async () => {
  const [, options] = toastMock.warning.mock.calls[0]
  await act(async () => options.action.onClick())
}

beforeEach(() => {
  vi.clearAllMocks()
  fetchFile.mockImplementation(readDisk)
  api.saveWorkspaceFile.mockResolvedValue({})
  disk.clear()
  disk.set('a.md', 'a on disk')
  disk.set('b.md', 'b on disk')
})

describe('an agent writes a file that is open', () => {
  it('keeps unsaved edits, says the file changed, and stays on the tab in use', async () => {
    const editor = await editorWith('a.md', 'b.md')
    act(() => editor.current.changeContent('a.md', 'my edit'))

    await agentWrites(editor, 'a.md', 'agent version')

    expect(tab(editor, 'a.md')).toMatchObject({ content: 'my edit', isDirty: true })
    expect(editor.current.activeTabPath).toBe('b.md')
    expect(toastMock.warning).toHaveBeenCalledTimes(1)
    expect(toastMock.warning.mock.calls[0][0]).toBe('a.md changed on disk')
  })

  it('takes the new version when the person chooses Reload', async () => {
    const editor = await editorWith('a.md')
    act(() => editor.current.changeContent('a.md', 'my edit'))
    await agentWrites(editor, 'a.md', 'agent version')

    await chooseReload()

    expect(tab(editor, 'a.md')).toMatchObject({ content: 'agent version', isDirty: false })
  })

  it('still counts the old text as unsaved after the edits are undone', async () => {
    const editor = await editorWith('a.md')
    act(() => editor.current.changeContent('a.md', 'my edit'))
    await agentWrites(editor, 'a.md', 'agent version')
    act(() => editor.current.changeContent('a.md', 'a on disk'))
    expect(tab(editor, 'a.md')).toMatchObject({ content: 'a on disk', isDirty: true })

    act(() => editor.current.changeContent('a.md', 'agent version'))
    expect(tab(editor, 'a.md')?.isDirty).toBe(false)
  })

  it('says nothing when the file on disk is still the same', async () => {
    const editor = await editorWith('a.md')
    act(() => editor.current.changeContent('a.md', 'my edit'))
    await agentWrites(editor, 'a.md', 'a on disk')

    expect(tab(editor, 'a.md')).toMatchObject({ content: 'my edit', isDirty: true })
    expect(toastMock.warning).not.toHaveBeenCalled()
  })

  it('says the file changed, and counts any text as unsaved, when the new version cannot be read', async () => {
    const editor = await editorWith('a.md')
    act(() => editor.current.changeContent('a.md', 'my edit'))
    disk.delete('a.md')
    await act(async () => editor.current.openWrittenFile('a.md'))
    expect(toastMock.warning).toHaveBeenCalledTimes(1)

    act(() => editor.current.changeContent('a.md', 'a on disk'))
    expect(tab(editor, 'a.md')?.isDirty).toBe(true)
  })

  it('keeps the edits when that reload fails', async () => {
    const editor = await editorWith('a.md')
    act(() => editor.current.changeContent('a.md', 'my edit'))
    await agentWrites(editor, 'a.md', 'agent version')
    disk.delete('a.md')

    await chooseReload()

    expect(tab(editor, 'a.md')).toMatchObject({ content: 'my edit', isDirty: true })
    expect(toastMock.error).toHaveBeenCalledWith("Couldn't reload a.md")
  })

  it('keeps what was typed while the new version was loading', async () => {
    const editor = await editorWith('a.md')
    let answer: (file: OpenFileTab) => void = () => {}
    fetchFile.mockImplementationOnce(() => new Promise((resolve) => { answer = resolve }))
    act(() => void editor.current.openWrittenFile('a.md'))
    act(() => editor.current.changeContent('a.md', 'typed meanwhile'))
    await act(async () => answer({ path: 'a.md', name: 'a.md', language: 'plaintext', content: 'agent version' }))

    expect(tab(editor, 'a.md')).toMatchObject({ content: 'typed meanwhile', isDirty: true })
    expect(toastMock.warning).toHaveBeenCalledTimes(1)
  })

  it('shows the new version at once when nothing is unsaved', async () => {
    const editor = await editorWith('a.md')
    await agentWrites(editor, 'a.md', 'agent version')

    expect(tab(editor, 'a.md')).toMatchObject({ content: 'agent version', isDirty: false })
    expect(toastMock.warning).not.toHaveBeenCalled()
  })

  it('goes back to the tab in use when the written file cannot be read', async () => {
    const editor = await editorWith('a.md')
    await act(async () => editor.current.openWrittenFile('elsewhere.md'))

    expect(editor.current.openTabs.map((t) => t.path)).toEqual(['a.md'])
    expect(editor.current.activeTabPath).toBe('a.md')
  })
})

describe('saving', () => {
  it('leaves what was typed during the save unsaved', async () => {
    const editor = await editorWith('a.md')
    let saved: () => void = () => {}
    api.saveWorkspaceFile.mockImplementationOnce(() => new Promise<void>((resolve) => { saved = resolve }))
    act(() => editor.current.changeContent('a.md', 'first'))
    act(() => void editor.current.saveFile('a.md', 'first'))
    act(() => editor.current.changeContent('a.md', 'first and more'))
    await act(async () => saved())

    expect(tab(editor, 'a.md')).toMatchObject({ content: 'first and more', isDirty: true })
  })

  it('marks the file saved', async () => {
    const editor = await editorWith('a.md')
    act(() => editor.current.changeContent('a.md', 'first'))
    await act(async () => editor.current.saveFile('a.md', 'first'))

    expect(api.saveWorkspaceFile).toHaveBeenCalledWith('ws-1', 'a.md', 'first')
    expect(tab(editor, 'a.md')).toMatchObject({ content: 'first', isDirty: false })
  })
})
