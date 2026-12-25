'use client'

/**
 * useWorkspaceFiles — API hook for workspace filesystem browsing
 * PRD-66 Phase 1: Code Viewer Widget
 *
 * Lazily fetches directory contents when expanded.
 * Caches fetched directories to avoid re-fetching on collapse/expand.
 * `refreshTree` reads the folders on screen again without collapsing them.
 */

import { useCallback, useRef, useState } from 'react'
import { apiClient } from '@/lib/api-client'
import type { WorkspaceFileEntry, OpenFileTab } from '../types'

interface FileContentResponse {
  path: string
  name: string
  content: string
  size: number
  language: string
  mime_type: string
}

interface DirListResponse {
  path: string
  entries: Array<{
    name: string
    path: string
    type: 'file' | 'directory'
    size: number
    modified_at?: number
  }>
  truncated: boolean
}

async function listDirectory(workspaceId: string, dirPath: string): Promise<WorkspaceFileEntry[]> {
  const res: DirListResponse = await apiClient.request(
    `/api/workspaces/${workspaceId}/files?path=${encodeURIComponent(dirPath)}`
  )
  return res.entries.map(({ name, path, type, size, modified_at }) => ({ name, path, type, size, modified_at }))
}

const listingError = (err: unknown) => (err instanceof Error ? err.message : 'Failed to load directory')

/**
 * @param rootPath PRD-235 W2: the folder the tree is rooted at ('.' = the workspace
 *   root; e.g. 'sessions/71' or 'projects/my-repo'). Paths stay workspace-relative,
 *   so the editor, saves and the terminal work unchanged under any root.
 */
export function useWorkspaceFiles(workspaceId: string | undefined, rootPath: string = '.') {
  const root = rootPath || '.'
  const [tree, setTree] = useState<WorkspaceFileEntry[]>([])
  const [isLoadingTree, setIsLoadingTree] = useState(false)
  const [treeError, setTreeError] = useState<string | null>(null)
  const dirCacheRef = useRef<Map<string, WorkspaceFileEntry[]>>(new Map())
  const treeRef = useRef(tree)
  treeRef.current = tree
  /** Counts the reads of the whole tree, so a refresh that a newer read overtook is dropped. */
  const treeReadRef = useRef(0)

  /**
   * Fetch directory listing and update the tree.
   * For root ('.'), replaces the top-level tree.
   * For subdirectories, merges children into the existing tree.
   */
  const fetchDirectory = useCallback(
    async (dirPath: string = root) => {
      if (!workspaceId) return
      if (dirPath === root) treeReadRef.current += 1

      // Check cache
      const cached = dirCacheRef.current.get(dirPath)
      if (cached) {
        if (dirPath === root) {
          setTree(cached)
        } else {
          setTree((prev) => mergeChildren(prev, dirPath, cached))
        }
        return
      }

      if (dirPath === root) setIsLoadingTree(true)

      // Mark directory as loading in the tree
      if (dirPath !== root) {
        setTree((prev) => setNodeLoading(prev, dirPath, true))
      }

      try {
        const entries = await listDirectory(workspaceId, dirPath)

        // Cache it
        dirCacheRef.current.set(dirPath, entries)

        if (dirPath === root) {
          setTree(entries)
        } else {
          setTree((prev) => mergeChildren(prev, dirPath, entries))
        }

        setTreeError(null)
      } catch (err: unknown) {
        if (dirPath === root) setTreeError(listingError(err))
        if (dirPath !== root) {
          setTree((prev) => setNodeLoading(prev, dirPath, false))
        }
      } finally {
        if (dirPath === root) setIsLoadingTree(false)
      }
    },
    [workspaceId, root]
  )

  /**
   * Read the root and every folder loaded so far again, and lay the answers over the tree on
   * screen: folders stay open, and no spinner takes the tree's place.
   */
  const refreshTree = useCallback(async () => {
    if (!workspaceId) return
    const read = (treeReadRef.current += 1)
    dirCacheRef.current.clear()
    const folders = [root, ...loadedFolders(treeRef.current)]
    const answers = await Promise.allSettled(folders.map((dir) => listDirectory(workspaceId, dir)))
    if (read !== treeReadRef.current) return

    const [rootAnswer] = answers
    if (rootAnswer.status === 'rejected') {
      setTreeError(listingError(rootAnswer.reason))
      return
    }
    // A folder that could not be read keeps what it showed; if it is gone, its parent's listing drops it.
    const listings = new Map<string, WorkspaceFileEntry[]>()
    answers.forEach((answer, i) => {
      if (answer.status === 'fulfilled') listings.set(folders[i], answer.value)
    })
    listings.forEach((entries, dir) => dirCacheRef.current.set(dir, entries))
    setTree((shown) => withListings(rootAnswer.value, shown, listings))
    setTreeError(null)
  }, [workspaceId, root])

  /**
   * Fetch file content for the editor.
   */
  const fetchFileContent = useCallback(
    async (filePath: string): Promise<OpenFileTab | null> => {
      if (!workspaceId) return null

      try {
        const res: FileContentResponse = await apiClient.request(
          `/api/workspaces/${workspaceId}/files/content?path=${encodeURIComponent(filePath)}`
        )
        return {
          path: res.path,
          name: res.name,
          language: res.language,
          content: res.content,
          isLoading: false,
        }
      } catch {
        return null
      }
    },
    [workspaceId]
  )

  return {
    tree,
    isLoadingTree,
    treeError,
    fetchDirectory,
    refreshTree,
    fetchFileContent,
  }
}

// ---------------------------------------------------------------------------
// Tree helpers
// ---------------------------------------------------------------------------

/** The paths of the folders whose contents have been loaded, at any depth. */
export function loadedFolders(nodes: WorkspaceFileEntry[]): string[] {
  return nodes.flatMap((node) => (node.children ? [node.path, ...loadedFolders(node.children)] : []))
}

/**
 * New `entries` in place of the `shown` ones at the same level. A folder takes its new listing;
 * one without (opened after the refresh started, or unreadable) keeps the contents it showed.
 */
export function withListings(
  entries: WorkspaceFileEntry[],
  shown: WorkspaceFileEntry[],
  listings: ReadonlyMap<string, WorkspaceFileEntry[]>
): WorkspaceFileEntry[] {
  const shownByPath = new Map(shown.map((node) => [node.path, node]))
  return entries.map((entry) => {
    if (entry.type !== 'directory') return entry
    const before = shownByPath.get(entry.path)
    const contents = listings.get(entry.path) ?? before?.children
    return {
      ...entry,
      isLoading: before?.isLoading,
      children: contents && withListings(contents, before?.children ?? [], listings),
    }
  })
}

function mergeChildren(
  nodes: WorkspaceFileEntry[],
  parentPath: string,
  children: WorkspaceFileEntry[]
): WorkspaceFileEntry[] {
  return nodes.map((node) => {
    if (node.path === parentPath) {
      return { ...node, children, isLoading: false }
    }
    if (node.children) {
      return { ...node, children: mergeChildren(node.children, parentPath, children) }
    }
    return node
  })
}

function setNodeLoading(
  nodes: WorkspaceFileEntry[],
  targetPath: string,
  loading: boolean
): WorkspaceFileEntry[] {
  return nodes.map((node) => {
    if (node.path === targetPath) {
      return { ...node, isLoading: loading }
    }
    if (node.children) {
      return { ...node, children: setNodeLoading(node.children, targetPath, loading) }
    }
    return node
  })
}
