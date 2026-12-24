'use client'

import { Database } from 'lucide-react'

import { DatabaseQueryExplorer } from '@/components/knowledge/DatabaseQueryExplorer'
import { QueryTemplatesGrid } from '@/components/knowledge/QueryTemplatesGrid'
import { SemanticLayerBuilder } from '@/components/knowledge/SemanticLayerBuilder'
import { TrainingExamplesManager } from '@/components/knowledge/TrainingExamplesManager'
import { FilterTabs, TabsContent, type FilterTab } from '@/components/shared/filter-tabs'
import { Card, CardContent } from '@/components/ui/card'
import type { useDatabaseKnowledge } from '@/hooks/use-database-knowledge'

import { AuditHistory } from './audit-history'
import { CONNECT_FOR_SEMANTIC, CONNECT_FOR_TRAINING } from './copy'
import type { DatabaseSource } from './database-sources-card'
import { SchemaBrowser } from './schema-browser'

type Knowledge = ReturnType<typeof useDatabaseKnowledge>

/** The Database section's own six tabs (PRD-244: one shared, style-aware strip). Not addresses (PRD-291 §4.10). */
const DATABASE_TABS: FilterTab[] = [
  { value: 'explorer', label: 'SQL Explorer' },
  { value: 'semantic', label: 'Semantic Layer' },
  { value: 'templates', label: 'Query Templates' },
  { value: 'training', label: 'Training' },
  { value: 'schema', label: 'Schema Browser' },
  { value: 'audit', label: 'Audit History' },
]

export const DEFAULT_DATABASE_TAB = 'explorer'

/** The six tabs' ids, which a kept tab is checked against (use-kept-choice.ts). */
export const DATABASE_TAB_IDS: readonly string[] = DATABASE_TABS.map((tab) => tab.value)

/** A Database tab's empty state before any database is connected. */
function ConnectFirst({ text }: { text: string }) {
  return (
    <Card className="glass-card">
      <CardContent className="p-8 text-center text-muted-foreground">
        <Database className="h-10 w-10 mx-auto mb-3 opacity-50" />
        <p>{text}</p>
      </CardContent>
    </Card>
  )
}

interface DatabaseTabsProps {
  readonly tab: string
  readonly onTabChange: (tab: string) => void
  readonly sources: DatabaseSource[]
  /** The source every tab works on (PRD-160 S4), or undefined before any is connected. */
  readonly active: DatabaseSource | undefined
  readonly templates: Knowledge['templates']
  readonly getSchemaMetadata: Knowledge['getSchemaMetadata']
  readonly onSourceDeleted: () => void
}

/** SQL Explorer, Semantic Layer, Query Templates, Training, Schema Browser and Audit History. Moved unchanged. */
export function DatabaseTabs({ tab, onTabChange, sources, active, templates, getSchemaMetadata, onSourceDeleted }: DatabaseTabsProps) {
  return (
    <FilterTabs tabs={DATABASE_TABS} value={tab} onValueChange={onTabChange}>
      <TabsContent value="explorer" className="space-y-6">
        <DatabaseQueryExplorer selectedSource={active} sources={sources} onSourceDeleted={onSourceDeleted} />
      </TabsContent>

      <TabsContent value="semantic" className="space-y-6">
        {active ? (
          <SemanticLayerBuilder
            key={active.id}
            sourceId={String(active.id)}
            sourceName={active.name}
            dialect={active.dialect || 'postgresql'}
          />
        ) : (
          <ConnectFirst text={CONNECT_FOR_SEMANTIC} />
        )}
      </TabsContent>

      <TabsContent value="templates" className="space-y-6">
        <QueryTemplatesGrid templates={templates || []} selectedSource={active} />
      </TabsContent>

      <TabsContent value="training" className="space-y-6">
        {active ? <TrainingExamplesManager key={active.id} sourceId={active.id} /> : <ConnectFirst text={CONNECT_FOR_TRAINING} />}
      </TabsContent>

      <TabsContent value="schema" className="space-y-6">
        <SchemaBrowser sourceId={active?.id} getSchemaMetadata={getSchemaMetadata} />
      </TabsContent>

      <TabsContent value="audit" className="space-y-6">
        <AuditHistory sourceId={active?.id} />
      </TabsContent>
    </FilterTabs>
  )
}
