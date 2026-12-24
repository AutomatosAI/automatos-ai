'use client'

/**
 * Auto's floating button, on every page but the chat page, and the panel it opens. The panel's contents
 * (chat-widget-panel.tsx) are fetched when the browser is idle, or as soon as the pointer or the focus reaches the
 * button, so a page does not wait for them and the panel still opens at once.
 */
import { useEffect, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import { Bot, Loader2, X } from 'lucide-react'

import { Button } from '@/components/ui/button'

import { useCapturedConsoleErrors } from './console-error-capture'
import { lazyPart, usePreloadWhenIdle } from './lazy-part'
import { useBugReport } from './use-bug-report'

interface AutoWidgetProps {
  position?: 'bottom-right' | 'bottom-left'
  currentPage?: string
  visible?: boolean
}

/** As tall as the panel's tabs and conversation, so the panel does not grow when they arrive. */
function PanelLoading() {
  return (
    <div className="flex h-[432px] items-center justify-center" role="status" aria-label="Opening Auto">
      <Loader2 className="w-4 h-4 animate-spin text-muted-foreground" aria-hidden="true" />
    </div>
  )
}

const ChatWidgetPanel = lazyPart(() => import('./chat-widget-panel').then((m) => m.ChatWidgetPanel), PanelLoading)

function PanelHeader({ onClose }: { readonly onClose: () => void }) {
  return (
    <div className="flex items-center justify-between px-4 pt-3 pb-2">
      <div className="flex items-center gap-2">
        <div className="w-8 h-8 rounded-full bg-primary/10 border border-primary/20 flex items-center justify-center">
          <Bot className="w-4 h-4 text-primary" />
        </div>
        <div>
          <h3 className="text-sm font-semibold text-foreground leading-none">Auto</h3>
          <p className="text-[10px] text-muted-foreground">Your AI assistant</p>
        </div>
      </div>
      <Button aria-label="Close chat widget"
        variant="ghost"
        size="sm"
        onClick={onClose}
        className="text-muted-foreground hover:text-foreground h-7 w-7 p-0"
      >
        <X className="w-4 h-4" aria-hidden="true" />
      </Button>
    </div>
  )
}

export function AutoWidget({
  position = 'bottom-left',
  currentPage = 'dashboard',
  visible = true,
}: AutoWidgetProps) {
  const [isOpen, setIsOpen] = useState(false)
  const [activeTab, setActiveTab] = useState('auto')
  const report = useBugReport(currentPage, useCapturedConsoleErrors())
  usePreloadWhenIdle(ChatWidgetPanel.preload, visible)

  // Escape key closes widget
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setIsOpen(false)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  if (!visible) return null

  const positionClasses = {
    'bottom-right': 'bottom-3 right-3 md:bottom-4 md:right-4',
    'bottom-left': 'bottom-3 left-3 md:bottom-4 md:left-20',
  }
  const close = () => setIsOpen(false)

  return (
    <div className={`fixed ${positionClasses[position]} z-40`}>
      <AnimatePresence mode="wait">
        {isOpen && (
          <motion.div
            key="popup"
            initial={{ scale: 0.9, opacity: 0, y: 20 }}
            animate={{ scale: 1, opacity: 1, y: 0 }}
            exit={{ scale: 0.9, opacity: 0, y: 20 }}
            transition={{ type: 'spring', stiffness: 400, damping: 25 }}
            className="mb-4 w-[calc(100vw-2rem)] sm:w-[380px] glass-card card-glow rounded-2xl shadow-2xl overflow-hidden"
          >
            <PanelHeader onClose={close} />
            <ChatWidgetPanel
              currentPage={currentPage}
              activeTab={activeTab}
              onTabChange={setActiveTab}
              report={report}
              onClose={close}
            />
          </motion.div>
        )}
      </AnimatePresence>

      {/* Floating Auto button */}
      <motion.div
        initial={{ scale: 0, opacity: 0 }}
        animate={{ scale: 1, opacity: 1 }}
        transition={{ type: 'spring', stiffness: 500, damping: 30 }}
      >
        <Button
          onClick={() => setIsOpen((v) => !v)}
          onPointerEnter={ChatWidgetPanel.preload}
          onFocus={ChatWidgetPanel.preload}
          className="w-12 h-12 rounded-full bg-primary/90 hover:bg-primary shadow-lg transition-all duration-300 group p-0"
          size="lg"
          title="Ask Auto" aria-label="Ask Auto"
        >
          <Bot className="w-5 h-5 md:w-6 md:h-6 text-primary-foreground group-hover:scale-110 transition-transform" aria-hidden="true" />
        </Button>
      </motion.div>
    </div>
  )
}
