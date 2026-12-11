'use client'

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle,
  Code2,
  Download,
  Monitor,
  MousePointer2,
  Palette,
  Pin,
  Redo2,
  RotateCcw,
  Send,
  Sliders,
  Smartphone,
  Sparkles,
  Tablet,
  Undo2,
  X,
} from 'lucide-react'

import { apiClient } from '@/lib/api-client'
import { DESIGN_CANVAS_PRESETS } from '@/lib/design-canvas/presets'
import { isHexColor, parseTweaksFromSource, patchTweaksInSource, type TweakMap, type TweakPrimitive } from '@/lib/design-canvas/tweaks'
import {
  formatAnchorSummary,
  type CanvasChatMessage,
  type CanvasInteractionMode,
  type CanvasPinnedAnchor,
  type CanvasSnapshot,
  type CanvasViewport,
} from '@/lib/design-canvas/types'
import {
  buildPreviewDocument,
  isIframeErrorMessage,
  type ElementSelectedMessage,
} from '@/lib/design-canvas/vendor/runtime.bundle'

const QUICK_PROMPTS = [
  'Add a dark mode toggle in the header',
  'Match our workspace Brand Kit palette and tighten spacing',
  'Add a live KPI metrics row at the top of the page',
  'Add a searchable filter bar above the main list',
]

const VIEWPORT_WIDTHS: Record<CanvasViewport, string> = {
  desktop: '100%',
  tablet: '768px',
  mobile: '390px',
}

function normalizeSelectedElement(data: ElementSelectedMessage): CanvasPinnedAnchor {
  const path = Array.isArray(data.path)
    ? data.path.filter((p): p is string => typeof p === 'string' && p.length > 0)
    : []
  const selector =
    typeof data.selector === 'string' && data.selector.trim()
      ? data.selector.trim()
      : path[path.length - 1] || data.tagName || 'element'
  const text = String(data.text ?? data.innerText ?? data.textContent ?? '').trim().slice(0, 80)
  return {
    selector,
    path,
    text,
    rect: data.rect,
    computedStyles: data.computedStyles,
  }
}

export function DesignCanvasStudio() {
  const initialPreset = DESIGN_CANVAS_PRESETS[0]

  const [activePresetId, setActivePresetId] = useState<string>(initialPreset.id)
  const [filePath, setFilePath] = useState<string>(initialPreset.filePath)
  const [code, setCode] = useState<string>(initialPreset.code)
  const [snapshots, setSnapshots] = useState<CanvasSnapshot[]>([
    {
      id: 'snap-0',
      label: `Initial: ${initialPreset.label}`,
      code: initialPreset.code,
      filePath: initialPreset.filePath,
      createdAt: new Date().toISOString(),
    },
  ])
  const [snapshotIdx, setSnapshotIdx] = useState<number>(0)

  const [mode, setMode] = useState<CanvasInteractionMode>('interact')
  const [viewport, setViewport] = useState<CanvasViewport>(initialPreset.defaultViewport)
  const [showTweaks, setShowTweaks] = useState<boolean>(false)
  const [showCode, setShowCode] = useState<boolean>(false)
  const [pinnedAnchor, setPinnedAnchor] = useState<CanvasPinnedAnchor | null>(null)
  const [iframeError, setIframeError] = useState<string | null>(null)

  const [brandMd, setBrandMd] = useState<string | null>(null)
  const [hasBrandKit, setHasBrandKit] = useState<boolean>(false)

  const [messages, setMessages] = useState<CanvasChatMessage[]>([
    {
      id: 'welcome',
      role: 'assistant',
      content:
        'Describe any change you want on the canvas, or switch to Pin Comment mode and click an element to edit just that region. All edits run through Automatos’s governed model plane.',
      timestamp: new Date().toISOString(),
    },
  ])
  const [draft, setDraft] = useState<string>('')
  const [isSending, setIsSending] = useState<boolean>(false)

  const iframeRef = useRef<HTMLIFrameElement | null>(null)
  const messagesEndRef = useRef<HTMLDivElement | null>(null)

  const parsedTweaks = useMemo(() => parseTweaksFromSource(code), [code])
  const [liveTweaks, setLiveTweaks] = useState<TweakMap>(parsedTweaks.tokens)

  useEffect(() => {
    setLiveTweaks(parsedTweaks.tokens)
  }, [parsedTweaks.tokens])

  useEffect(() => {
    let cancelled = false
    apiClient
      .getDesignCanvasBrandMd()
      .then((res) => {
        if (!cancelled) {
          setBrandMd(res.brand_md)
          setHasBrandKit(res.has_brand_kit)
        }
      })
      .catch(() => {
        // Non-blocking in spike mode if brand kit endpoint is unavailable
      })
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    if (typeof messagesEndRef.current?.scrollIntoView === 'function') {
      messagesEndRef.current.scrollIntoView({ behavior: 'smooth' })
    }
  }, [messages])

  const srcDoc = useMemo(() => {
    try {
      return buildPreviewDocument(code, {
        filePath,
        enableOverlay: true,
        enableTweaks: true,
        injectTailwind: false,
      })
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      return `<!doctype html><html><body style="font-family:sans-serif;padding:24px;color:#b91c1c;">Preview build error: ${msg}</body></html>`
    }
  }, [code, filePath])

  const postModeToIframe = useCallback((nextMode: CanvasInteractionMode) => {
    iframeRef.current?.contentWindow?.postMessage(
      { __codesign: true, type: 'SET_MODE', mode: nextMode },
      '*',
    )
  }, [])

  useEffect(() => {
    postModeToIframe(mode)
  }, [mode, postModeToIframe])

  useEffect(() => {
    function onMessage(event: MessageEvent) {
      const data = event.data
      if (!data || typeof data !== 'object') return

      if (isIframeErrorMessage(data)) {
        setIframeError(data.message || 'Runtime error inside preview iframe')
        return
      }

      if ((data as ElementSelectedMessage).type === 'ELEMENT_SELECTED') {
        const anchor = normalizeSelectedElement(data as ElementSelectedMessage)
        setPinnedAnchor(anchor)
        setMode('interact')
      }
    }

    window.addEventListener('message', onMessage)
    return () => window.removeEventListener('message', onMessage)
  }, [])

  const pushSnapshot = useCallback(
    (nextCode: string, nextFilePath: string, label: string): number => {
      const nextIndex = snapshotIdx + 1
      setSnapshots((prev) => {
        const trimmed = prev.slice(0, snapshotIdx + 1)
        const next: CanvasSnapshot = {
          id: `snap-${Date.now()}`,
          label,
          code: nextCode,
          filePath: nextFilePath,
          createdAt: new Date().toISOString(),
        }
        return [...trimmed, next]
      })
      setSnapshotIdx(nextIndex)
      setCode(nextCode)
      setFilePath(nextFilePath)
      setIframeError(null)
      return nextIndex
    },
    [snapshotIdx],
  )

  const restoreSnapshot = useCallback(
    (index: number) => {
      const target = snapshots[index]
      if (!target) return
      setSnapshotIdx(index)
      setCode(target.code)
      setFilePath(target.filePath)
      setIframeError(null)
    },
    [snapshots],
  )

  const handleSelectPreset = useCallback(
    (presetId: string) => {
      const preset = DESIGN_CANVAS_PRESETS.find((p) => p.id === presetId)
      if (!preset) return
      setActivePresetId(preset.id)
      setViewport(preset.defaultViewport)
      setPinnedAnchor(null)
      pushSnapshot(preset.code, preset.filePath, `Preset: ${preset.label}`)
    },
    [pushSnapshot],
  )

  const handleTweakChange = useCallback(
    (key: string, value: TweakPrimitive) => {
      const nextTweaks: TweakMap = { ...liveTweaks, [key]: value }
      setLiveTweaks(nextTweaks)
      // Instant zero-reload iframe preview update via postMessage
      iframeRef.current?.contentWindow?.postMessage(
        { __codesign: true, type: 'codesign:tweaks:apply', values: { [key]: value } },
        '*',
      )
      iframeRef.current?.contentWindow?.postMessage(
        { type: '__update_tweaks', tweaks: { [key]: value } },
        '*',
      )
    },
    [liveTweaks],
  )

  const handleCommitTweaksToSource = useCallback(() => {
    const patched = patchTweaksInSource(code, liveTweaks)
    if (patched !== code) {
      pushSnapshot(patched, filePath, 'Applied live tweaks')
    }
  }, [code, filePath, liveTweaks, pushSnapshot])

  const handleDownloadHtml = useCallback(() => {
    const standalone = buildPreviewDocument(code, {
      filePath,
      enableOverlay: false,
      enableTweaks: false,
      injectTailwind: false,
    })
    const blob = new Blob([standalone], { type: 'text/html;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `${activePresetId}-prototype.html`
    link.click()
    URL.revokeObjectURL(url)
  }, [activePresetId, code, filePath])

  const sendMessage = useCallback(
    async (textOverride?: string) => {
      const content = (textOverride ?? draft).trim()
      if (!content || isSending) return

      const activePin = pinnedAnchor
      const userMsg: CanvasChatMessage = {
        id: `u-${Date.now()}`,
        role: 'user',
        content,
        timestamp: new Date().toISOString(),
        pinnedSelector: activePin?.selector,
      }

      setMessages((prev) => [...prev, userMsg])
      if (!textOverride) setDraft('')
      setIsSending(true)

      try {
        const effectiveCode = parsedTweaks.hasBlock ? patchTweaksInSource(code, liveTweaks) : code
        const historyPayload = messages
          .filter((m) => m.id !== 'welcome')
          .slice(-8)
          .map((m) => ({ role: m.role, content: m.content }))

        const res = await apiClient.designCanvasChat({
          message: content,
          current_code: effectiveCode,
          file_path: filePath,
          pinned_anchor: activePin,
          tweaks: parsedTweaks.hasBlock ? liveTweaks : null,
          brand_md: brandMd,
          history: historyPayload,
        })

        let nextSnapIdx: number | undefined
        if (res.changed && res.code) {
          nextSnapIdx = pushSnapshot(res.code, res.file_path || filePath, content.slice(0, 42))
          setPinnedAnchor(null)
        }

        const assistantMsg: CanvasChatMessage = {
          id: `a-${Date.now()}`,
          role: 'assistant',
          content: res.reply,
          timestamp: new Date().toISOString(),
          appliedUpdate: res.changed,
          usedLlm: res.used_llm,
          model: res.model,
          snapshotIndex: nextSnapIdx,
        }
        setMessages((prev) => [...prev, assistantMsg])
      } catch (err) {
        const detail = err instanceof Error ? err.message : 'Request failed'
        setMessages((prev) => [
          ...prev,
          {
            id: `e-${Date.now()}`,
            role: 'assistant',
            content: `Could not complete canvas update: ${detail}`,
            timestamp: new Date().toISOString(),
            appliedUpdate: false,
            usedLlm: false,
          },
        ])
      } finally {
        setIsSending(false)
      }
    },
    [
      brandMd,
      code,
      draft,
      filePath,
      isSending,
      liveTweaks,
      messages,
      parsedTweaks.hasBlock,
      pinnedAnchor,
      pushSnapshot,
    ],
  )

  const tweakEntries = Object.entries(liveTweaks)
  const canUndo = snapshotIdx > 0
  const canRedo = snapshotIdx < snapshots.length - 1

  return (
    <div className="flex h-[calc(100vh-4rem)] flex-col bg-background text-foreground">
      {/* Top toolbar */}
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-border px-4 py-2.5">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-primary" />
            <h1 className="text-sm font-semibold">Design Canvas</h1>
            <span className="rounded-full bg-muted px-2 py-0.5 text-[11px] font-medium text-muted-foreground">
              IDEA-040 Spike
            </span>
          </div>

          <select
            aria-label="Starter preset"
            value={activePresetId}
            onChange={(e) => handleSelectPreset(e.target.value)}
            className="rounded-md border border-border bg-background px-2.5 py-1 text-xs font-medium"
          >
            {DESIGN_CANVAS_PRESETS.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
          </select>

          {hasBrandKit && (
            <span
              title="Workspace Brand Kit v2 loaded as DESIGN.md"
              className="inline-flex items-center gap-1 rounded-full border border-border bg-muted/50 px-2 py-0.5 text-[11px] text-muted-foreground"
            >
              <Palette className="h-3 w-3 text-primary" />
              Brand Kit linked
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          {/* Interact vs Pin Comment mode */}
          <div className="inline-flex rounded-md border border-border p-0.5">
            <button
              type="button"
              onClick={() => setMode('interact')}
              className={`inline-flex items-center gap-1 rounded px-2 py-1 text-xs font-medium ${
                mode === 'interact'
                  ? 'bg-primary text-primary-foreground'
                  : 'text-muted-foreground hover:text-foreground'
              }`}
            >
              <MousePointer2 className="h-3.5 w-3.5" />
              Interact
            </button>
            <button
              type="button"
              onClick={() => setMode('comment')}
              className={`inline-flex items-center gap-1 rounded px-2 py-1 text-xs font-medium ${
                mode === 'comment'
                  ? 'bg-primary text-primary-foreground'
                  : 'text-muted-foreground hover:text-foreground'
              }`}
            >
              <Pin className="h-3.5 w-3.5" />
              Pin Comment
            </button>
          </div>

          {/* Viewport toggles */}
          <div className="inline-flex rounded-md border border-border p-0.5">
            {(
              [
                ['desktop', Monitor, 'Desktop'],
                ['tablet', Tablet, 'Tablet'],
                ['mobile', Smartphone, 'Mobile'],
              ] as const
            ).map(([vp, Icon, label]) => (
              <button
                key={vp}
                type="button"
                aria-label={`${label} viewport`}
                onClick={() => setViewport(vp)}
                className={`rounded p-1.5 ${
                  viewport === vp
                    ? 'bg-muted text-foreground'
                    : 'text-muted-foreground hover:text-foreground'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
              </button>
            ))}
          </div>

          {/* Undo / Redo */}
          <button
            type="button"
            aria-label="Undo"
            disabled={!canUndo}
            onClick={() => restoreSnapshot(snapshotIdx - 1)}
            className="rounded-md border border-border p-1.5 text-muted-foreground hover:text-foreground disabled:opacity-40"
          >
            <Undo2 className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            aria-label="Redo"
            disabled={!canRedo}
            onClick={() => restoreSnapshot(snapshotIdx + 1)}
            className="rounded-md border border-border p-1.5 text-muted-foreground hover:text-foreground disabled:opacity-40"
          >
            <Redo2 className="h-3.5 w-3.5" />
          </button>

          {/* Tweaks drawer toggle */}
          <button
            type="button"
            onClick={() => setShowTweaks((v) => !v)}
            className={`inline-flex items-center gap-1 rounded-md border px-2.5 py-1 text-xs font-medium ${
              showTweaks
                ? 'border-primary bg-primary/10 text-primary'
                : 'border-border text-muted-foreground hover:text-foreground'
            }`}
          >
            <Sliders className="h-3.5 w-3.5" />
            Tweaks{tweakEntries.length > 0 ? ` (${tweakEntries.length})` : ''}
          </button>

          {/* Code drawer toggle */}
          <button
            type="button"
            onClick={() => setShowCode((v) => !v)}
            className={`inline-flex items-center gap-1 rounded-md border px-2.5 py-1 text-xs font-medium ${
              showCode
                ? 'border-primary bg-primary/10 text-primary'
                : 'border-border text-muted-foreground hover:text-foreground'
            }`}
          >
            <Code2 className="h-3.5 w-3.5" />
            Code
          </button>

          {/* Export standalone HTML */}
          <button
            type="button"
            onClick={handleDownloadHtml}
            className="inline-flex items-center gap-1 rounded-md border border-border px-2.5 py-1 text-xs font-medium text-muted-foreground hover:text-foreground"
          >
            <Download className="h-3.5 w-3.5" />
            HTML
          </button>
        </div>
      </header>

      {/* Main workspace: Canvas Stage + optional Tweaks/Code + Chat Panel */}
      <div className="flex min-h-0 flex-1 overflow-hidden">
        {/* Left/Center: Live Sandboxed Preview Stage */}
        <section className="relative flex min-w-0 flex-1 flex-col bg-muted/30">
          {mode === 'comment' && (
            <div className="flex items-center justify-between border-b border-primary/30 bg-primary/10 px-4 py-1.5 text-xs text-primary">
              <span>Pin Comment mode active — click any element inside the preview to anchor your next chat edit.</span>
              <button
                type="button"
                onClick={() => setMode('interact')}
                className="font-medium underline"
              >
                Exit
              </button>
            </div>
          )}

          {iframeError && (
            <div className="flex items-center justify-between gap-2 border-b border-destructive/30 bg-destructive/10 px-4 py-2 text-xs text-destructive">
              <div className="flex items-center gap-2 truncate">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                <span className="truncate">Preview error: {iframeError}</span>
              </div>
              <button
                type="button"
                onClick={() => void sendMessage(`Fix this runtime error in the preview: ${iframeError}`)}
                className="shrink-0 rounded bg-destructive px-2 py-0.5 font-medium text-destructive-foreground"
              >
                Ask Auto to Fix
              </button>
            </div>
          )}

          <div className="flex min-h-0 flex-1 items-stretch justify-center overflow-auto p-4">
            <div
              style={{ width: VIEWPORT_WIDTHS[viewport] }}
              className={`flex h-full max-w-full flex-col overflow-hidden bg-white shadow-sm transition-all ${
                viewport === 'mobile'
                  ? 'rounded-[32px] border-[8px] border-zinc-900'
                  : 'rounded-lg border border-border'
              }`}
            >
              <iframe
                ref={iframeRef}
                title="Automatos Design Canvas Preview"
                sandbox="allow-scripts"
                srcDoc={srcDoc}
                onLoad={() => postModeToIframe(mode)}
                className="h-full w-full flex-1 border-0 bg-white"
              />
            </div>
          </div>

          {/* Optional Tweaks Bar */}
          {showTweaks && (
            <div className="border-t border-border bg-background px-4 py-3">
              <div className="mb-2 flex items-center justify-between">
                <span className="text-xs font-semibold">Live Tweaks ({filePath})</span>
                {tweakEntries.length > 0 && (
                  <button
                    type="button"
                    onClick={handleCommitTweaksToSource}
                    className="rounded border border-border px-2 py-0.5 text-[11px] font-medium hover:bg-muted"
                  >
                    Save tweaks to snapshot
                  </button>
                )}
              </div>
              {tweakEntries.length === 0 ? (
                <p className="text-xs text-muted-foreground">
                  No <code>/*EDITMODE-BEGIN*/</code> tweak tokens in this file yet. Ask chat to add live tweaks!
                </p>
              ) : (
                <div className="grid grid-cols-2 gap-3 md:grid-cols-3">
                  {tweakEntries.map(([key, val]) => (
                    <label key={key} className="flex flex-col gap-1 text-xs">
                      <span className="font-mono text-[11px] text-muted-foreground">{key}</span>
                      {typeof val === 'boolean' ? (
                        <input
                          type="checkbox"
                          checked={val}
                          onChange={(e) => handleTweakChange(key, e.target.checked)}
                          className="h-4 w-4"
                        />
                      ) : typeof val === 'number' ? (
                        <div className="flex items-center gap-2">
                          <input
                            type="range"
                            min={0}
                            max={48}
                            value={val}
                            onChange={(e) => handleTweakChange(key, Number(e.target.value))}
                            className="flex-1"
                          />
                          <span className="w-8 text-right font-mono text-[11px]">{val}</span>
                        </div>
                      ) : isHexColor(val) ? (
                        <div className="flex items-center gap-2">
                          <input
                            type="color"
                            value={val}
                            onChange={(e) => handleTweakChange(key, e.target.value)}
                            className="h-6 w-8 cursor-pointer rounded border border-border"
                          />
                          <span className="font-mono text-[11px]">{val}</span>
                        </div>
                      ) : (
                        <input
                          type="text"
                          value={String(val)}
                          onChange={(e) => handleTweakChange(key, e.target.value)}
                          className="rounded border border-border bg-background px-2 py-1 text-xs"
                        />
                      )}
                    </label>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Optional Source Code Drawer */}
          {showCode && (
            <div className="flex h-60 flex-col border-t border-border bg-background">
              <div className="flex items-center justify-between border-b border-border px-4 py-1.5 text-xs">
                <span className="font-mono font-medium">{filePath}</span>
                <span className="text-muted-foreground">Edits update the sandboxed preview immediately</span>
              </div>
              <textarea
                aria-label="Canvas source code"
                value={code}
                onChange={(e) => setCode(e.target.value)}
                spellCheck={false}
                className="flex-1 resize-none bg-zinc-950 p-3 font-mono text-xs text-zinc-100 focus:outline-none"
              />
            </div>
          )}
        </section>

        {/* Right Pane: Auto Canvas Chat */}
        <aside className="flex w-80 shrink-0 flex-col border-l border-border bg-background xl:w-96">
          <div className="flex items-center justify-between border-b border-border px-4 py-2.5">
            <div>
              <h2 className="text-xs font-semibold">Auto Canvas Chat</h2>
              <p className="text-[11px] text-muted-foreground">
                Governed Automatos LLM · v{snapshotIdx + 1} of {snapshots.length}
              </p>
            </div>
          </div>

          <div className="flex-1 space-y-3 overflow-y-auto p-4">
            {messages.map((msg) => (
              <div
                key={msg.id}
                className={`rounded-lg px-3 py-2 text-xs leading-relaxed ${
                  msg.role === 'user'
                    ? 'ml-6 bg-primary text-primary-foreground'
                    : 'mr-4 border border-border bg-muted/40 text-foreground'
                }`}
              >
                {msg.pinnedSelector && (
                  <div className="mb-1 inline-flex items-center gap-1 rounded bg-black/15 px-1.5 py-0.5 font-mono text-[10px]">
                    <Pin className="h-2.5 w-2.5" />
                    {msg.pinnedSelector}
                  </div>
                )}
                <p className="whitespace-pre-wrap">{msg.content}</p>
                {msg.role === 'assistant' && msg.appliedUpdate && typeof msg.snapshotIndex === 'number' && (
                  <div className="mt-2 flex items-center justify-between border-t border-border/60 pt-1.5 text-[10px] text-muted-foreground">
                    <span>{msg.model ? `Updated via ${msg.model}` : 'Canvas updated'}</span>
                    <button
                      type="button"
                      onClick={() => restoreSnapshot(msg.snapshotIndex!)}
                      className="inline-flex items-center gap-1 font-medium text-primary hover:underline"
                    >
                      <RotateCcw className="h-2.5 w-2.5" />
                      Restore
                    </button>
                  </div>
                )}
              </div>
            ))}
            {isSending && (
              <div className="mr-4 rounded-lg border border-border bg-muted/40 px-3 py-2 text-xs text-muted-foreground">
                Auto is updating the canvas…
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>

          {/* Quick starter prompts */}
          <div className="flex flex-wrap gap-1.5 border-t border-border px-3 py-2">
            {QUICK_PROMPTS.map((prompt) => (
              <button
                key={prompt}
                type="button"
                disabled={isSending}
                onClick={() => void sendMessage(prompt)}
                className="rounded-full border border-border bg-muted/40 px-2.5 py-1 text-[11px] text-muted-foreground hover:bg-muted hover:text-foreground disabled:opacity-50"
              >
                {prompt}
              </button>
            ))}
          </div>

          {/* Pinned element badge */}
          {pinnedAnchor && (
            <div className="mx-3 mb-2 flex items-center justify-between gap-2 rounded-md border border-primary/40 bg-primary/10 px-2.5 py-1.5 text-[11px] text-primary">
              <div className="flex items-center gap-1.5 truncate">
                <Pin className="h-3 w-3 shrink-0" />
                <span className="truncate font-mono">{formatAnchorSummary(pinnedAnchor)}</span>
              </div>
              <button
                type="button"
                aria-label="Clear pinned element"
                onClick={() => setPinnedAnchor(null)}
                className="shrink-0 hover:opacity-70"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          )}

          {/* Chat composer — pr-16 leaves clearance for Studio's floating Auto launcher */}
          <form
            onSubmit={(e) => {
              e.preventDefault()
              void sendMessage()
            }}
            className="flex items-end gap-2 border-t border-border p-3 pr-16"
          >
            <textarea
              aria-label="Tell Auto how to change the canvas"
              rows={2}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  void sendMessage()
                }
              }}
              placeholder={
                pinnedAnchor
                  ? `Describe how to edit ${pinnedAnchor.selector}…`
                  : 'Tell Auto what to design or change…'
              }
              className="flex-1 resize-none rounded-md border border-border bg-background px-2.5 py-2 text-xs focus:outline-none focus:ring-1 focus:ring-primary"
            />
            <button
              type="submit"
              aria-label="Send canvas prompt"
              disabled={isSending || !draft.trim()}
              className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-md bg-primary text-primary-foreground hover:opacity-90 disabled:opacity-40"
            >
              <Send className="h-4 w-4" />
            </button>
          </form>
        </aside>
      </div>
    </div>
  )
}
