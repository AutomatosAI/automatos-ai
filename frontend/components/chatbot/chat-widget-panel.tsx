'use client'

/**
 * What Auto's floating panel holds under its header: the conversation with Auto, and the bug report. The launcher
 * (chat-widget.tsx) fetches it apart from the page, because the panel starts closed on every page.
 */
import { Bot, Bug } from 'lucide-react'

import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'

import { BugReportForm } from './bug-report-form'
import type { BugReport } from './use-bug-report'
import { WidgetChatTab } from './widget-chat-tab'

export interface ChatWidgetPanelProps {
  readonly currentPage: string
  readonly activeTab: string
  readonly onTabChange: (tab: string) => void
  readonly report: BugReport
  readonly onClose: () => void
}

export function ChatWidgetPanel({ currentPage, activeTab, onTabChange, report, onClose }: ChatWidgetPanelProps) {
  return (
    <Tabs value={activeTab} onValueChange={onTabChange}>
      <div className="px-4">
        <TabsList className="w-full mb-0 h-8">
          <TabsTrigger value="auto" className="flex-1 text-xs h-7">
            <Bot className="w-3 h-3 mr-1" />
            Auto
          </TabsTrigger>
          <TabsTrigger value="bug" className="flex-1 text-xs h-7">
            <Bug className="w-3 h-3 mr-1" />
            Report Bug
          </TabsTrigger>
        </TabsList>
      </div>

      <TabsContent value="auto" className="mt-0">
        <WidgetChatTab currentPage={currentPage} onClose={onClose} />
      </TabsContent>

      <TabsContent value="bug" className="mt-0 px-4 pb-4 max-h-[460px] overflow-y-auto">
        <BugReportForm report={report} />
      </TabsContent>
    </Tabs>
  )
}
