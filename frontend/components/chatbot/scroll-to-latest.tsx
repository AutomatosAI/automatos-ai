'use client'

import { motion, AnimatePresence } from 'framer-motion'
import { ArrowDown } from 'lucide-react'

import { Button } from '@/components/ui/button'

/**
 * The arrow back to the latest message, shown while the person reads further up.
 *
 * PRD-315 2.14: it goes between the message list and the message box, in a row that takes no height, and
 * stands on that row. The box below may be one line or ten, on any width: the arrow is always just above it.
 */
export function ScrollToLatest({ shown, onClick }: { shown: boolean; onClick: () => void }) {
  return (
    <div className="pointer-events-none relative z-10 h-0 shrink-0">
      <AnimatePresence>
        {shown && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="absolute inset-x-0 bottom-2 flex justify-center"
          >
            <Button
              variant="outline"
              size="icon"
              aria-label="Scroll to latest messages"
              className="pointer-events-auto h-11 w-11 rounded-full shadow-lg"
              onClick={onClick}
            >
              <ArrowDown className="h-4 w-4" aria-hidden="true" />
            </Button>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
