'use client'

/**
 * WorkspaceExplorer — Standalone workspace file browser + code editor + terminal
 *
 * Extracted from CodingCanvasWidget (PRD-66) so it can be used both as:
 * 1. A standalone page at /workspace
 * 2. Embedded in chat via CodingCanvasWidget (WidgetBase wrapper)
 *
 * Compound layout: FileExplorer (left) | CodeEditor + Terminal (right)
 * Uses react-resizable-panels for the split.
 *
 * Now supports editing: Ctrl+S saves via workspace API, dirty dot on tab.
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import { FolderOpen, GitBranch, Save, Terminal } from 'lucide-react'
import { Panel, PanelGroup, PanelResizeHandle } from 'react-resizable-panels'
import { Button } from '@/components/ui/button'
import { apiClient } from '@/lib/api-client'

import { FileExplorer } from '../widgets/CodingCanvasWidget/FileExplorer'
import { CodeEditor } from '../widgets/CodingCanvasWidget/CodeEditor'
import { EditorTabs } from '../widgets/CodingCanvasWidget/EditorTabs'
import { useWorkspaceFiles } from '../widgets/CodingCanvasWidget/useWorkspaceFiles'
import { RepoSelector } from '../widgets/CodingCanvasWidget/RepoSelector'
import { InteractiveTerminal } from '../widgets/TerminalWidget/InteractiveTerminal'
import { FilePreview, inferPreviewType } from '../widgets/FileWidget/FilePreview'
import type { FilePreviewType } from '../widgets/FileWidget/FilePreview'
import { useIsMobile } from '@/hooks/use-mobile'
import { useEditorTabs } from './use-editor-tabs'

/**
 * Preview-capable types. For all others, the toggle is hidden and only
 * the Monaco source view is shown.
 */
const PREVIEWABLE_TYPES: ReadonlySet<FilePreviewType> = new Set([
  'html',
  'markdown',
  'pdf',
  'image',
  'video',
  'audio',
  'docx',
  'xlsx',
  'csv',
  'json',
])

const NO_FILES: readonly string[] = []

export interface WorkspaceExplorerProps {
  workspaceId: string
  /** File event from task streaming — auto-opens the file when set */
  lastEvent?: { path: string; type: string; timestamp?: number } | null
  /** Every file the Canvas's session has written, in order: the new ones open as they are added. */
  writtenFiles?: readonly string[]
  /** Deep-link: auto-open this file path on mount (from ?path= URL param) */
  initialFilePath?: string | null
  /** Minimum height CSS class (default: h-full) */
  className?: string
  /** PRD-235 W2: root the tree (and the terminal) at this workspace-relative folder */
  rootPath?: string
  /** PRD-239: offer the worker shell (a terminal INSIDE the platform's worker container).
   *  The Runtime Canvas turns it off — its terminal is the operator's own machine. */
  terminal?: boolean
  /** Read the file tree again whenever this number changes (the Canvas's Refresh button). */
  refreshKey?: number
}

/**
 * A session can name a file by its full path. The file API takes only a path inside the
 * workspace's folder, which is named after the workspace.
 */
function pathInWorkspace(path: string, workspaceId: string): string {
  const folder = `/${workspaceId}/`
  const at = path.startsWith('/') ? path.indexOf(folder) : -1
  return at < 0 ? path : path.slice(at + folder.length)
}

/** Open each file a session writes, and read the tree again. Several can arrive in one render. */
function useWrittenFiles(
  writtenFiles: readonly string[],
  workspaceId: string,
  openWrittenFile: (path: string) => Promise<void>,
  refreshTree: () => Promise<void>
) {
  const seen = useRef(0)
  useEffect(() => {
    const added = new Set(writtenFiles.slice(seen.current).map((path) => pathInWorkspace(path, workspaceId)))
    seen.current = writtenFiles.length
    if (added.size === 0) return
    added.forEach((path) => void openWrittenFile(path))
    void refreshTree()
  }, [writtenFiles, workspaceId, openWrittenFile, refreshTree])
}

export function WorkspaceExplorer({
  workspaceId,
  lastEvent,
  writtenFiles = NO_FILES,
  initialFilePath,
  className = 'h-full',
  rootPath,
  terminal = true,
  refreshKey = 0,
}: WorkspaceExplorerProps) {
  const root = rootPath || '.'
  // File system hook
  const {
    tree,
    isLoadingTree,
    treeError,
    fetchDirectory,
    refreshTree,
    fetchFileContent,
  } = useWorkspaceFiles(workspaceId, root)

  // Editor state
  // PRD-246: files above the editor on a phone; the side-by-side split is a desktop shape.
  const isPhone = useIsMobile()
  const {
    openTabs,
    activeTabPath,
    setActiveTabPath,
    openFile,
    openWrittenFile,
    closeTab,
    changeContent,
    setViewMode,
    isSaving,
    saveFile,
  } = useEditorTabs(workspaceId, fetchFileContent)
  useWrittenFiles(writtenFiles, workspaceId, openWrittenFile, refreshTree)

  // Repo selector dialog
  const [repoSelectorOpen, setRepoSelectorOpen] = useState(false)

  // Terminal panel
  const [showTerminal, setShowTerminal] = useState(false)

  // Ctrl+` to toggle terminal
  useEffect(() => {
    if (!terminal) return
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key === '`') {
        e.preventDefault()
        setShowTerminal(prev => !prev)
      }
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [terminal])

  // Fetch root directory on mount
  useEffect(() => {
    if (workspaceId) {
      fetchDirectory(root)
    }
  }, [workspaceId, root, fetchDirectory])

  useEffect(() => {
    if (refreshKey > 0) void refreshTree()
    // The tree already loads itself when the root changes; only a new key asks again.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [refreshKey])

  // Deep-link: auto-open file from URL ?path= param after tree loads
  const initialFileOpened = useRef(false)
  useEffect(() => {
    if (initialFilePath && !initialFileOpened.current && !isLoadingTree) {
      initialFileOpened.current = true
      openFile(initialFilePath)
    }
  }, [initialFilePath, isLoadingTree, openFile])

  // When a new file event comes in from task streaming, auto-open it
  useEffect(() => {
    if (lastEvent?.path && lastEvent.type === 'file_write') {
      void openWrittenFile(lastEvent.path)
      void refreshTree()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lastEvent?.timestamp])

  // ------ Handlers ------

  const handleDirectoryToggle = useCallback(
    (dirPath: string) => {
      fetchDirectory(dirPath)
    },
    [fetchDirectory]
  )

  const handleCloneStarted = useCallback(
    (_taskId: string) => {
      setTimeout(() => void refreshTree(), 3000)
    },
    [refreshTree]
  )

  const activeFile = openTabs.find((t) => t.path === activeTabPath) ?? null
  const isWorkspaceEmpty = !isLoadingTree && !treeError && tree.length === 0
  const hasDirtyTabs = openTabs.some((t) => t.isDirty)

  // Determine preview type + whether the active file supports preview mode.
  const activePreviewType = activeFile
    ? inferPreviewType(activeFile.path, '')
    : null
  const activeSupportsPreview = !!(
    activePreviewType && PREVIEWABLE_TYPES.has(activePreviewType)
  )
  const activeViewMode: 'source' | 'preview' = activeFile?.viewMode ?? 'source'

  return (
    <div className={className}>
      <PanelGroup direction={isPhone ? 'vertical' : 'horizontal'} className="h-full min-h-[300px]">
        {/* File Explorer Panel */}
        <Panel defaultSize={isPhone ? 35 : 25} minSize={15} maxSize={isPhone ? 70 : 50}>
          <div className={isPhone ? 'h-full border-b border-border/30 bg-muted/10 overflow-hidden flex flex-col' : 'h-full border-r border-border/30 bg-muted/10 overflow-hidden flex flex-col'}>
            <div className="px-3 py-2 text-[10px] font-semibold uppercase tracking-wider text-muted-foreground border-b border-border/20 flex items-center gap-2">
              <span>Explorer</span>
              {root !== '.' && (
                <span className="font-mono normal-case tracking-normal text-[10px] text-foreground/80 truncate" title={root} data-testid="explorer-root">
                  {root}
                </span>
              )}
            </div>
            <div className="flex-1 overflow-y-auto">
              {isWorkspaceEmpty ? (
                <div className="flex flex-col items-center justify-center h-full gap-3 p-6 text-center">
                  <FolderOpen className="h-8 w-8 text-muted-foreground/50" />
                  <div className="space-y-1.5">
                    <p className="text-xs font-medium text-foreground">Workspace is ready</p>
                    <p className="text-[11px] text-muted-foreground leading-relaxed">
                      Reports, deliverables, and any files your agents write will appear here as missions run.
                    </p>
                  </div>
                  <button
                    onClick={() => setRepoSelectorOpen(true)}
                    className="inline-flex items-center gap-1.5 text-[11px] text-muted-foreground hover:text-foreground transition-colors underline-offset-2 hover:underline"
                  >
                    <GitBranch className="h-3 w-3" />
                    Have code? Connect a repo
                  </button>
                </div>
              ) : (
                <FileExplorer
                  entries={tree}
                  isLoading={isLoadingTree}
                  error={treeError}
                  onFileSelect={openFile}
                  onDirectoryToggle={handleDirectoryToggle}
                  selectedPath={activeTabPath}
                />
              )}
            </div>
          </div>
        </Panel>

        {/* Repo Selector Dialog */}
        <RepoSelector
          workspaceId={workspaceId}
          open={repoSelectorOpen}
          onOpenChange={setRepoSelectorOpen}
          onCloneStarted={handleCloneStarted}
        />

        {/* Resize Handle */}
        <PanelResizeHandle className={isPhone ? 'h-[3px] bg-border/30 hover:bg-primary/40 transition-colors cursor-row-resize' : 'w-[3px] bg-border/30 hover:bg-primary/40 transition-colors cursor-col-resize'} />

        {/* Editor + Terminal Panel */}
        <Panel defaultSize={75} minSize={40}>
          <PanelGroup direction="vertical" className="h-full">
            {/* Editor section */}
            <Panel defaultSize={showTerminal ? 70 : 100} minSize={30}>
              <div className="h-full flex flex-col overflow-hidden">
                {/* Tab bar with save + terminal toggle */}
                <div className="flex items-center">
                  <div className="flex-1 min-w-0">
                    <EditorTabs
                      tabs={openTabs}
                      activeTabPath={activeTabPath}
                      onSelectTab={setActiveTabPath}
                      onCloseTab={closeTab}
                      activeSupportsPreview={activeSupportsPreview}
                      activeViewMode={activeViewMode}
                      onSetViewMode={setViewMode}
                    />
                  </div>
                  {/* Save button — visible when active file is dirty */}
                  {activeFile?.isDirty && (
                    <Button
                      variant="ghost"
                      size="icon"
                      className="h-7 w-7 shrink-0 mr-0.5"
                      onClick={() => {
                        if (activeFile) void saveFile(activeFile.path, activeFile.content ?? '')
                      }}
                      disabled={isSaving}
                      title="Save (Ctrl+S)" aria-label="Save (Ctrl+S)"
                    >
                      <Save className={`h-3.5 w-3.5 ${isSaving ? 'animate-pulse text-muted-foreground' : 'text-warning'}`} aria-hidden="true" />
                    </Button>
                  )}
                  {terminal && (
                  <Button
                    variant="ghost"
                    size="icon"
                    className="h-7 w-7 shrink-0 mr-1"
                    onClick={() => setShowTerminal(prev => !prev)}
                    title={`${showTerminal ? 'Hide' : 'Show'} the worker shell — a terminal inside the platform, not your machine (Ctrl+\`)`} aria-label={`${showTerminal ? 'Hide' : 'Show'} the worker shell — a terminal inside the platform, not your machine (Ctrl+\`)`}
                    data-testid="worker-shell-toggle"
                  >
                    <Terminal className={`h-3.5 w-3.5 ${showTerminal ? 'text-primary' : 'text-muted-foreground'}`} aria-hidden="true" />
                  </Button>
                  )}
                </div>

                {/* Monaco source OR FilePreview, depending on per-tab view mode */}
                <div className="flex-1 min-h-0">
                  {activeFile && activeViewMode === 'preview' && activeSupportsPreview ? (
                    <FilePreview
                      content={activeFile.content}
                      url={apiClient.getWorkspaceFileRawUrl(workspaceId, activeFile.path)}
                      previewType={activePreviewType ?? undefined}
                      filename={activeFile.name}
                      className="h-full"
                    />
                  ) : (
                    <CodeEditor
                      file={activeFile}
                      onContentChange={changeContent}
                      onSave={saveFile}
                    />
                  )}
                </div>
              </div>
            </Panel>

            {/* Terminal panel (conditional) */}
            {terminal && showTerminal && (
              <>
                <PanelResizeHandle className="h-[3px] bg-border/30 hover:bg-primary/40 transition-colors cursor-row-resize" />
                <Panel defaultSize={30} minSize={10}>
                  <InteractiveTerminal workspaceId={workspaceId} initialCwd={root} className="h-full" />
                </Panel>
              </>
            )}
          </PanelGroup>
        </Panel>
      </PanelGroup>
    </div>
  )
}
