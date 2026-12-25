'use client'

/**
 * The files open in the workspace explorer's editor: loading, editing, saving and closing them.
 *
 * A file can change on disk while someone edits it here (an agent wrote it). Unsaved edits
 * always win over a load from disk: they are only dropped when the person chooses Reload.
 */

import { useCallback, useRef, useState, type Dispatch, type MutableRefObject, type SetStateAction } from 'react'
import { toast } from 'sonner'

import { apiClient } from '@/lib/api-client'
import type { OpenFileTab } from '../widgets/types'

/** Long enough to read the notice and choose Reload. */
const CHANGED_NOTICE_MS = 15_000

const nameOf = (path: string) => path.split('/').pop() || path

interface TabStore {
  openTabs: OpenFileTab[]
  activeTabPath: string | null
  /** The state of the last render, for code that carries on after a request. */
  latest: MutableRefObject<{ tabs: OpenFileTab[]; active: string | null }>
  /** What each open file holds on disk, as far as the editor knows: text that differs is unsaved. */
  onDisk: MutableRefObject<Map<string, string>>
  setOpenTabs: Dispatch<SetStateAction<OpenFileTab[]>>
  setActiveTabPath: Dispatch<SetStateAction<string | null>>
}

function useTabStore(): TabStore {
  const [openTabs, setOpenTabs] = useState<OpenFileTab[]>([])
  const [activeTabPath, setActiveTabPath] = useState<string | null>(null)
  const latest = useRef({ tabs: openTabs, active: activeTabPath })
  latest.current = { tabs: openTabs, active: activeTabPath }
  const onDisk = useRef<Map<string, string>>(new Map())
  return { openTabs, activeTabPath, latest, onDisk, setOpenTabs, setActiveTabPath }
}

function tellChangedOnDisk(path: string, reload: () => void) {
  toast.warning(`${nameOf(path)} changed on disk`, {
    id: `file-changed:${path}`,
    description: 'Your unsaved edits are kept, and saving them replaces the new version. Reload drops them.',
    duration: CHANGED_NOTICE_MS,
    action: { label: 'Reload', onClick: reload },
  })
}

type FetchFile = (path: string) => Promise<OpenFileTab | null>

/** `changed`: the disk holds a new version, and the tab kept its unsaved edits. */
type ReadOutcome = 'shown' | 'changed' | 'unreadable'

/** Reads a file into its open tab. Unsaved edits stay, and from then on are measured against what was read. */
function useDiskRead({ latest, onDisk, setOpenTabs }: TabStore, fetchFile: FetchFile) {
  return useCallback(
    async (path: string, dropEdits: boolean): Promise<ReadOutcome> => {
      const loaded = await fetchFile(path)
      if (!loaded) return 'unreadable'
      const content = loaded.content ?? ''
      const contentBefore = onDisk.current.get(path)
      onDisk.current.set(path, content)
      const tab = latest.current.tabs.find((t) => t.path === path)
      if (tab?.isDirty && !dropEdits && tab.content !== content) {
        return content === contentBefore ? 'shown' : 'changed'
      }
      setOpenTabs((prev) => prev.map((t) => (t.path === path ? { ...loaded, isDirty: false } : t)))
      return 'shown'
    },
    [latest, onDisk, setOpenTabs, fetchFile]
  )
}

function useFileLoading(store: TabStore, fetchFile: FetchFile) {
  const { latest, onDisk, setOpenTabs, setActiveTabPath } = store
  const readFromDisk = useDiskRead(store, fetchFile)

  const load = useCallback(
    async function loadFile(path: string, dropEdits = false): Promise<void> {
      const activeBefore = latest.current.active
      setOpenTabs((prev) =>
        prev.some((t) => t.path === path)
          ? prev
          : [...prev, { path, name: nameOf(path), language: 'plaintext', isLoading: true }]
      )
      setActiveTabPath(path)

      const outcome = await readFromDisk(path, dropEdits)
      // Typed while the file was loading.
      if (outcome === 'changed') tellChangedOnDisk(path, () => void loadFile(path, true))
      if (outcome !== 'unreadable') return
      if (latest.current.tabs.find((t) => t.path === path)?.content != null) {
        toast.error(`Couldn't reload ${nameOf(path)}`)
        return
      }
      setOpenTabs((prev) => prev.filter((t) => t.path !== path))
      setActiveTabPath((active) => (active === path ? activeBefore : active))
    },
    [latest, setOpenTabs, setActiveTabPath, readFromDisk]
  )

  /** Show a file: its tab when it is already open, else a new one. */
  const openFile = useCallback(
    (path: string) => {
      const open = latest.current.tabs.find((t) => t.path === path)
      if (open && !open.isLoading && open.content != null) setActiveTabPath(path)
      else void load(path)
    },
    [latest, setActiveTabPath, load]
  )

  /** Show the new version of a file an agent wrote, unless someone is editing it here. */
  const openWrittenFile = useCallback(
    async (path: string) => {
      if (!latest.current.tabs.find((t) => t.path === path)?.isDirty) return load(path)
      const outcome = await readFromDisk(path, false)
      if (outcome === 'shown') return
      // Not knowing the new version, no text counts as saved.
      if (outcome === 'unreadable') onDisk.current.delete(path)
      tellChangedOnDisk(path, () => void load(path, true))
    },
    [latest, onDisk, load, readFromDisk]
  )

  return { openFile, openWrittenFile }
}

function useFileSaving({ latest, onDisk, setOpenTabs }: TabStore, workspaceId: string) {
  const [isSaving, setIsSaving] = useState(false)

  const saveFile = useCallback(
    async (path: string, content: string) => {
      const shownAtSave = latest.current.tabs.find((t) => t.path === path)?.content
      setIsSaving(true)
      try {
        await apiClient.saveWorkspaceFile(workspaceId, path, content)
        onDisk.current.set(path, content)
        // Anything typed while the save was on its way is still unsaved.
        setOpenTabs((prev) =>
          prev.map((t) => (t.path === path ? { ...t, isDirty: t.content !== shownAtSave } : t))
        )
        toast.success(`Saved ${nameOf(path)}`)
      } catch (err) {
        toast.error(err instanceof Error ? err.message : 'Save failed')
      } finally {
        setIsSaving(false)
      }
    },
    [workspaceId, latest, onDisk, setOpenTabs]
  )

  return { isSaving, saveFile }
}

export function useEditorTabs(workspaceId: string, fetchFile: FetchFile) {
  const store = useTabStore()
  const { openTabs, activeTabPath, onDisk, setOpenTabs, setActiveTabPath } = store
  const loading = useFileLoading(store, fetchFile)
  const saving = useFileSaving(store, workspaceId)

  const closeTab = useCallback(
    (path: string) => {
      onDisk.current.delete(path)
      setOpenTabs((prev) => {
        const remaining = prev.filter((t) => t.path !== path)
        setActiveTabPath((active) => (active === path ? remaining[remaining.length - 1]?.path ?? null : active))
        return remaining
      })
    },
    [onDisk, setOpenTabs, setActiveTabPath]
  )

  const changeContent = useCallback(
    (path: string, content: string) => {
      const isDirty = content !== onDisk.current.get(path)
      setOpenTabs((prev) => prev.map((t) => (t.path === path ? { ...t, content, isDirty } : t)))
    },
    [onDisk, setOpenTabs]
  )

  const setViewMode = useCallback(
    (viewMode: 'source' | 'preview') => {
      setOpenTabs((prev) => prev.map((t) => (t.path === activeTabPath ? { ...t, viewMode } : t)))
    },
    [activeTabPath, setOpenTabs]
  )

  return { openTabs, activeTabPath, setActiveTabPath, closeTab, changeContent, setViewMode, ...loading, ...saving }
}
