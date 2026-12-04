'use client'

import { useState, useCallback, useEffect, useMemo, type ReactNode } from 'react'
import {
  Settings2, RotateCcw, GripVertical, Eye, EyeOff,
  PieChart as PieChartIcon, Calendar, Activity, FileText,
  DollarSign, TrendingUp, BookOpen, AlertTriangle, Brain,
} from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import { useSystemRoleOptional } from '@/contexts/role-context'
import { ScheduleWidget } from './schedule-widget'
import { NeedsYouWidget } from './needs-you-widget'
import { ActivityWidget } from './activity-widget'
import { BoardGlanceWidget } from './board-glance-widget'
import { AgentReportsWidget } from './agent-reports-widget'
import { CostTrackerWidget } from './cost-tracker-widget'
import { AgentPerformanceWidget } from './agent-performance-widget'
import { PlaybookMetricsWidget } from './playbook-metrics-widget'
import { SelfLearningHealthWidget } from './self-learning-health-widget'
import { cn } from '@/lib/utils'

// ── Widget Registry ─────────────────────────────────────────

type WidgetSize = 'third' | 'half' | 'two-thirds' | 'full'

const SIZE_TO_SPAN: Record<WidgetSize, string> = {
  third:      'lg:col-span-4',   // 3-up — compact KPI tiles, sparkline strips
  half:       'lg:col-span-6',   // 2-up — default for lists and small charts
  'two-thirds': 'lg:col-span-8', // 1.5-up — wide chart paired with a compact list
  full:       'lg:col-span-12',  // 1-up — hero charts, long-title lists
}

const SIZE_LABEL: Record<WidgetSize, string> = {
  third: 'Third', half: 'Half', 'two-thirds': '2 / 3', full: 'Full',
}

interface WidgetDef {
  id: string
  label: string
  icon: ReactNode
  defaultVisible: boolean
  size: WidgetSize
  /** The widget's minimum height; every widget shares WIDGET_MAX_HEIGHT. */
  height: string
}

/**
 * PRD-292 §4.6 (US-202, D6): one maximum height for every Summary widget. A widget with more than fits scrolls inside
 * its own body, under a header that stays put, so a long list (Needs you) never pushes the widgets under it out of
 * sight. A widget shorter than this is as tall as its content (never less than its minimum).
 */
export const WIDGET_MAX_HEIGHT = 'max-h-[480px]'
/**
 * The card is a column whose one child, the widget, starts at its content's height, may shrink to the card
 * (`min-h-0`) and grows to its minimum (`grow`); the widget's own body (`flex-1 overflow-y-auto`) is what scrolls.
 * The drag handle and the width buttons are absolutely placed, so they are not laid out in the column.
 */
const WIDGET_FRAME = 'flex flex-col [&>*]:min-h-0 [&>*]:grow'

const WIDGET_REGISTRY: WidgetDef[] = [
  // PRD-244 review batch 2 (Gerard, 2026-09-17): each widget the one place for its family; the rest opt-in under
  // Customize. PRD-292 D10: Summary opens with Needs you, Activity, Schedule and Agent Reports; Board at a glance
  // and Cost Tracker are behind Customize. A layout a person saved keeps what it shows (it stores `hidden`).
  { id: 'needs-you',         label: 'Needs you',          icon: <AlertTriangle className="w-3.5 h-3.5" />, defaultVisible: true,  size: 'half',  height: 'min-h-[320px]' },
  { id: 'activity',          label: 'Activity',           icon: <Activity className="w-3.5 h-3.5" />,      defaultVisible: true,  size: 'half',  height: 'min-h-[320px]' },
  { id: 'board-glance',      label: 'Board at a glance',  icon: <PieChartIcon className="w-3.5 h-3.5" />,  defaultVisible: false, size: 'full',  height: 'min-h-[320px]' },
  { id: 'schedule',          label: 'Schedule',           icon: <Calendar className="w-3.5 h-3.5" />,      defaultVisible: true,  size: 'half',  height: 'min-h-[320px]' },
  { id: 'agent-reports',     label: 'Agent Reports',      icon: <FileText className="w-3.5 h-3.5" />,      defaultVisible: true,  size: 'half',  height: 'min-h-[320px]' },
  // Cost over time benefits from chart width — full row.
  { id: 'cost-tracker',      label: 'Cost Tracker',       icon: <DollarSign className="w-3.5 h-3.5" />,    defaultVisible: false, size: 'full',  height: 'min-h-[320px]' },
  // Opt-in: these live on Analytics / Agents / Assignments in full.
  { id: 'agent-performance', label: 'Agent Performance',  icon: <TrendingUp className="w-3.5 h-3.5" />,    defaultVisible: false, size: 'half',  height: 'min-h-[320px]' },
  { id: 'playbook-metrics',  label: 'Playbook Metrics',   icon: <BookOpen className="w-3.5 h-3.5" />,      defaultVisible: false, size: 'half',  height: 'min-h-[280px]' },
  // PRD-142 Wave 4 (W4-S16), PRD-263 US-022: "is self-learning working right now?" — the latest HARNESS run, its coverage and verdict counts, this workspace's 7-day tool calls.
  { id: 'self-learning',     label: 'Self-Learning',      icon: <Brain className="w-3.5 h-3.5" />,         defaultVisible: false, size: 'half',  height: 'min-h-[320px]' },
]

const ALL_IDS = WIDGET_REGISTRY.map((w) => w.id)
const DEFAULT_ORDER = ALL_IDS
const DEFAULT_HIDDEN: string[] = WIDGET_REGISTRY.filter((w) => !w.defaultVisible).map((w) => w.id)
// /api/kpi/* requires require_workspace_admin (owner/admin of this workspace, or super_admin).
const KPI_WIDGET_IDS = new Set(['cost-tracker', 'agent-performance', 'playbook-metrics'])

// ── Persistence ─────────────────────────────────────────────

// v5 (PRD-244 review batch 2): the widget set changed — eight widgets became
// three and six are visible by default — so saved v4 layouts are not read;
// every browser starts from the new defaults once and customises from there.
// PRD-292 D10 changed only the defaults, so the key stays: a saved layout stores
// what it hides and keeps showing what it showed; a browser with none gets the
// new default.
const STORAGE_KEY = 'automatos:command-centre-v5'

interface DashboardState {
  order: string[]
  hidden: string[]
  sizes?: Record<string, WidgetSize>
}

function loadState(): DashboardState | null {
  if (typeof window === 'undefined') return null
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw) as DashboardState
    if (!Array.isArray(parsed.order) || !Array.isArray(parsed.hidden)) return null
    return parsed
  } catch {
    return null
  }
}

function saveState(state: DashboardState) {
  if (typeof window === 'undefined') return
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state))
}

// ── Parts ───────────────────────────────────────────────────

interface WidgetBodyProps {
  widgetId: string
  period: string
  kpiEnabled: boolean
}

/**
 * One widget by its registry id. Needs you has no period (F246). PRD-292 §4.7 (US-204): each widget links to the
 * section it names itself, from the section addresses (Activity → Activity, Board at a glance → Board, Schedule →
 * Calendar), so the grid passes no handlers and no widget can be wired to the wrong one.
 */
function WidgetBody({ widgetId, period, kpiEnabled }: WidgetBodyProps) {
  switch (widgetId) {
    case 'needs-you':
      return <NeedsYouWidget />
    case 'activity':
      return <ActivityWidget period={period} />
    case 'board-glance':
      return <BoardGlanceWidget period={period} />
    case 'schedule':
      return <ScheduleWidget />
    case 'agent-reports':
      return <AgentReportsWidget />
    case 'cost-tracker':
      return <CostTrackerWidget period={period} enabled={kpiEnabled} />
    case 'agent-performance':
      return <AgentPerformanceWidget period={period} enabled={kpiEnabled} />
    case 'playbook-metrics':
      return <PlaybookMetricsWidget period={period} enabled={kpiEnabled} />
    case 'self-learning':
      return <SelfLearningHealthWidget />
    default:
      return null
  }
}

interface CustomizeControlsProps {
  isCustomizing: boolean
  availableWidgets: WidgetDef[]
  visibleCount: number
  hiddenWidgets: string[]
  onToggleWidget: (widgetId: string) => void
  onReset: () => void
  onToggleCustomize: () => void
}

/** Customize, and while customising: the widget picker and Reset. */
function CustomizeControls({
  isCustomizing, availableWidgets, visibleCount, hiddenWidgets, onToggleWidget, onReset, onToggleCustomize,
}: CustomizeControlsProps) {
  return (
    <div className="flex items-center justify-end gap-2">
      {isCustomizing && (
        <>
          {/* Widget Picker */}
          <Popover>
            <PopoverTrigger asChild>
              <Button variant="ghost" size="sm" className="text-xs h-7">
                <Eye className="w-3 h-3 mr-1" />
                Widgets ({visibleCount}/{availableWidgets.length})
              </Button>
            </PopoverTrigger>
            <PopoverContent align="end" className="w-64 p-2">
              <p className="text-xs font-medium text-muted-foreground px-2 py-1">
                Show / Hide Widgets
              </p>
              <div className="space-y-0.5 mt-1 max-h-[320px] overflow-y-auto">
                {availableWidgets.map((w) => {
                  const isHidden = hiddenWidgets.includes(w.id)
                  return (
                    <button
                      key={w.id}
                      type="button"
                      onClick={() => onToggleWidget(w.id)}
                      className={cn(
                        'flex items-center gap-2 w-full px-2 py-1.5 rounded-md text-xs transition-colors',
                        isHidden
                          ? 'text-muted-foreground hover:bg-secondary/50'
                          : 'text-foreground hover:bg-secondary/50',
                      )}
                    >
                      <span className={cn('shrink-0', isHidden && 'opacity-40')}>
                        {w.icon}
                      </span>
                      <span className={cn('flex-1 text-left', isHidden && 'line-through opacity-50')}>
                        {w.label}
                      </span>
                      {isHidden ? (
                        <EyeOff className="w-3 h-3 text-muted-foreground" />
                      ) : (
                        <Eye className="w-3 h-3 text-success" />
                      )}
                    </button>
                  )
                })}
              </div>
            </PopoverContent>
          </Popover>

          <Button
            variant="ghost"
            size="sm"
            onClick={onReset}
            className="text-xs h-7"
          >
            <RotateCcw className="w-3 h-3 mr-1" />
            Reset
          </Button>
        </>
      )}
      <Button
        variant={isCustomizing ? 'secondary' : 'ghost'}
        size="sm"
        onClick={onToggleCustomize}
        className="text-xs h-7"
      >
        <Settings2 className="w-3 h-3 mr-1" />
        {isCustomizing ? 'Done' : 'Customize'}
      </Button>
    </div>
  )
}

/** While customising, a widget's drag handle and its width buttons. */
function WidgetFrameControls({ size, onSize }: { size: WidgetSize; onSize: (size: WidgetSize) => void }) {
  return (
    <>
      <div className="absolute top-2 left-2 z-10 cursor-grab active:cursor-grabbing p-1 rounded bg-background/80 backdrop-blur-sm border border-border/50">
        <GripVertical className="w-3.5 h-3.5 text-muted-foreground" />
      </div>
      <div className="absolute top-2 right-2 z-10 flex items-center gap-0.5 p-0.5 rounded-md bg-background/80 backdrop-blur-sm border border-border/50 text-[10px]">
        {(['third', 'half', 'two-thirds', 'full'] as WidgetSize[]).map((opt) => (
          <button
            key={opt}
            type="button"
            onClick={() => onSize(opt)}
            className={cn(
              'px-1.5 py-0.5 rounded-sm font-medium transition-colors',
              size === opt
                ? 'bg-primary/20 text-primary'
                : 'text-muted-foreground hover:bg-secondary/50',
            )}
            title={`${SIZE_LABEL[opt]} width`}
          >
            {SIZE_LABEL[opt]}
          </button>
        ))}
      </div>
    </>
  )
}

// ── Dashboard Component ─────────────────────────────────────

interface CommandCentreDashboardProps {
  period: string
}

function useCanViewWorkspaceKpi(): boolean {
  const roleContext = useSystemRoleOptional()
  const workspaceContext = useWorkspaceOptional()
  const workspaceRole = workspaceContext?.workspace?.role ?? null
  return roleContext?.isSuperAdmin === true || workspaceRole === 'owner' || workspaceRole === 'admin'
}

function mergeSavedDashboardState(saved: DashboardState): {
  order: string[]
  hidden: string[]
  sizes: Record<string, WidgetSize> | null
} {
  const knownIds = new Set(saved.order)
  const newIds = ALL_IDS.filter((id) => !knownIds.has(id))
  const order = [...saved.order.filter((id) => ALL_IDS.includes(id)), ...newIds]
  const hidden = saved.hidden.filter((id) => ALL_IDS.includes(id))
  if (!saved.sizes) return { order, hidden, sizes: null }
  const sizes: Record<string, WidgetSize> = {}
  for (const [id, size] of Object.entries(saved.sizes)) {
    if (ALL_IDS.includes(id) && (size === 'third' || size === 'half' || size === 'two-thirds' || size === 'full')) {
      sizes[id] = size
    }
  }
  return { order, hidden, sizes }
}

export function CommandCentreDashboard({ period }: CommandCentreDashboardProps) {
  const canViewKpi = useCanViewWorkspaceKpi()

  const [widgetOrder, setWidgetOrder] = useState<string[]>(DEFAULT_ORDER)
  const [hiddenWidgets, setHiddenWidgets] = useState<string[]>(DEFAULT_HIDDEN)
  const [sizeOverrides, setSizeOverrides] = useState<Record<string, WidgetSize>>({})
  const [isCustomizing, setIsCustomizing] = useState(false)
  const [draggedWidget, setDraggedWidget] = useState<string | null>(null)

  // Load saved state, merging in any new widgets that didn't exist before
  useEffect(() => {
    const saved = loadState()
    if (!saved) return
    const merged = mergeSavedDashboardState(saved)
    setWidgetOrder(merged.order)
    setHiddenWidgets(merged.hidden)
    if (merged.sizes) setSizeOverrides(merged.sizes)
  }, [])

  const persist = useCallback(
    (order: string[], hidden: string[], sizes: Record<string, WidgetSize>) => {
      saveState({ order, hidden, sizes })
    },
    [],
  )

  const handleReset = useCallback(() => {
    setWidgetOrder(DEFAULT_ORDER)
    setHiddenWidgets(DEFAULT_HIDDEN)
    setSizeOverrides({})
    persist(DEFAULT_ORDER, DEFAULT_HIDDEN, {})
  }, [persist])

  const toggleCustomize = useCallback(() => {
    setIsCustomizing((prev) => !prev)
  }, [])

  const toggleWidget = useCallback((widgetId: string) => {
    setHiddenWidgets((prev) => {
      const next = prev.includes(widgetId)
        ? prev.filter((id) => id !== widgetId)
        : [...prev, widgetId]
      setWidgetOrder((currentOrder) => {
        persist(currentOrder, next, sizeOverrides)
        return currentOrder
      })
      return next
    })
  }, [persist, sizeOverrides])

  const setWidgetSize = useCallback((widgetId: string, size: WidgetSize) => {
    setSizeOverrides((prev) => {
      const def = WIDGET_REGISTRY.find((w) => w.id === widgetId)
      const next = { ...prev }
      if (def && size === def.size) {
        // Setting to the registry default — drop the override entirely
        delete next[widgetId]
      } else {
        next[widgetId] = size
      }
      persist(widgetOrder, hiddenWidgets, next)
      return next
    })
  }, [hiddenWidgets, persist, widgetOrder])

  // Drag and drop
  const handleDragStart = useCallback((widgetId: string) => {
    setDraggedWidget(widgetId)
  }, [])

  const handleDragOver = useCallback((e: React.DragEvent, targetId: string) => {
    e.preventDefault()
    if (!draggedWidget || draggedWidget === targetId) return

    setWidgetOrder((prev) => {
      const newOrder = [...prev]
      const fromIdx = newOrder.indexOf(draggedWidget)
      const toIdx = newOrder.indexOf(targetId)
      if (fromIdx === -1 || toIdx === -1) return prev
      newOrder.splice(fromIdx, 1)
      newOrder.splice(toIdx, 0, draggedWidget)
      return newOrder
    })
  }, [draggedWidget])

  const handleDragEnd = useCallback(() => {
    setDraggedWidget(null)
    setWidgetOrder((current) => {
      persist(current, hiddenWidgets, sizeOverrides)
      return current
    })
  }, [hiddenWidgets, persist, sizeOverrides])

  const effectiveSize = useCallback(
    (def: WidgetDef): WidgetSize => sizeOverrides[def.id] ?? def.size,
    [sizeOverrides],
  )

  // Registry lookup
  const registryMap = useMemo(() => {
    const map = new Map<string, WidgetDef>()
    for (const w of WIDGET_REGISTRY) map.set(w.id, w)
    return map
  }, [])

  // Widgets available to this role (hide /api/kpi/* widgets for non-admin members)
  const availableWidgets = useMemo(
    () => (canViewKpi ? WIDGET_REGISTRY : WIDGET_REGISTRY.filter((w) => !KPI_WIDGET_IDS.has(w.id))),
    [canViewKpi],
  )

  // Visible widgets in order
  const visibleWidgets = useMemo(
    () => widgetOrder.filter((id) => !hiddenWidgets.includes(id) && (canViewKpi || !KPI_WIDGET_IDS.has(id))),
    [widgetOrder, hiddenWidgets, canViewKpi],
  )

  return (
    <div className="space-y-3">
      <CustomizeControls
        isCustomizing={isCustomizing}
        availableWidgets={availableWidgets}
        visibleCount={visibleWidgets.length}
        hiddenWidgets={hiddenWidgets}
        onToggleWidget={toggleWidget}
        onReset={handleReset}
        onToggleCustomize={toggleCustomize}
      />

      {/* Widget Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {visibleWidgets.map((widgetId) => {
          const def = registryMap.get(widgetId)
          if (!def) return null

          const size = effectiveSize(def)
          return (
            <div
              key={widgetId}
              draggable={isCustomizing}
              onDragStart={() => handleDragStart(widgetId)}
              onDragOver={(e) => handleDragOver(e, widgetId)}
              onDragEnd={handleDragEnd}
              data-widget={widgetId}
              className={cn(
                'glass-card overflow-hidden rounded-xl border col-span-1 relative',
                WIDGET_FRAME,
                SIZE_TO_SPAN[size],
                def.height,
                WIDGET_MAX_HEIGHT,
                isCustomizing && 'ring-1 ring-dashed ring-primary/30',
                isCustomizing && draggedWidget === widgetId && 'opacity-50',
              )}
            >
              {isCustomizing && <WidgetFrameControls size={size} onSize={(opt) => setWidgetSize(widgetId, opt)} />}
              <WidgetBody widgetId={widgetId} period={period} kpiEnabled={canViewKpi} />
            </div>
          )
        })}
      </div>
    </div>
  )
}
