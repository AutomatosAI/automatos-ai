/**
 * What a chat turn puts on the canvas: the widgets built from a turn's `tool-data` frame, and the same widgets opened
 * from a reply (its sources). Pure, so the Chat component only adds what these return. A reply and a live turn build
 * one kind of widget one way.
 */
import type {
  DataWidgetData,
  CodeWidgetData,
  DocumentWidgetData,
  EmailAddress,
  EmailWidgetData,
  MissionApprovalWidgetData,
  TerminalWidgetData,
  ToolApprovalWidgetData,
  Widget,
  WidgetSource,
  WidgetState,
  WidgetType,
} from '@/components/widgets/types'
import { MISSION_APPROVAL_TITLE, TOOL_APPROVAL_TITLE } from '@/lib/chat/approvals'
import { generateUUID } from '@/lib/utils'
import type { CodeSnippet, DatabaseResult, DocumentReference } from '@/types'

export type NewWidget<TData = unknown> = Omit<Widget<TData>, 'id'>

/** The first characters of a command that the terminal widget's title shows. */
const COMMAND_TITLE_CHARS = 30
/** How much of an email's body stands in for a missing snippet. */
const SNIPPET_CHARS = 200

const TOOL = 'tool' as const
const SOURCES = {
  mission: { type: TOOL, name: 'platform_create_mission' },
  database: { type: TOOL, name: 'smart_query_database', provider: 'nl2sql' },
  document: { type: TOOL, name: 'search_knowledge', provider: 'rag' },
  code: { type: TOOL, name: 'search_codebase', provider: 'codegraph' },
  email: { type: TOOL, name: 'composio_execute', provider: 'gmail' },
  generated: { type: TOOL, name: 'generate_document', provider: 'document_generation' },
  terminal: { type: TOOL, name: 'execute_command', provider: 'shell' },
} satisfies Record<string, WidgetSource>

type AddressLike = string | Partial<EmailAddress> | null | undefined

interface RawEmail {
  id?: string
  messageId?: string
  threadId?: string
  subject?: string
  from?: AddressLike
  sender?: AddressLike
  to?: AddressLike | AddressLike[]
  recipients?: AddressLike | AddressLike[]
  date?: string
  receivedAt?: string
  snippet?: string
  body?: string
  content?: string
  bodyHtml?: string
  isRead?: boolean
  hasAttachments?: boolean
  attachments?: NonNullable<EmailWidgetData['emails']>[number]['attachments']
  labels?: string[]
  tags?: string[]
}

interface RawTerminal {
  command?: string
  output?: string
  stderr?: string
  exitCode?: number
  executionTime?: number
  workingDirectory?: string
}

interface RawGeneratedDocument {
  title?: string
  filename?: string
  content?: string
  download_url?: string
}

/** The parts of a `tool-data` frame the canvas draws. Every part is optional: a frame carries what its tool returned. */
export interface ToolData {
  mission_approval?: Partial<MissionApprovalWidgetData> | null
  tool_approval?: Partial<ToolApprovalWidgetData> | null
  database_results?: DatabaseResult[] | null
  documents?: DocumentReference[] | null
  code_snippets?: CodeSnippet[] | null
  emails?: RawEmail[] | null
  generated_document?: RawGeneratedDocument | null
  terminal_output?: RawTerminal | null
}

interface WidgetParts<TData> {
  type: WidgetType
  title: string
  data: TData
  source: WidgetSource
  conversationId: string
  state?: WidgetState
}

function newWidget<TData>({ type, title, data, source, conversationId, state = 'ready' }: WidgetParts<TData>): NewWidget<TData> {
  return {
    type,
    title,
    data,
    metadata: { source, createdAt: new Date(), conversationId },
    state,
    createdAt: new Date().toISOString(),
  }
}

/** PRD-163 S4: the plan of a mission that waits for the person's approval. */
function missionApprovalWidgets(plan: ToolData['mission_approval'], conversationId: string): NewWidget[] {
  if (!plan?.mission_id) return []
  const data: MissionApprovalWidgetData = {
    mission_id: plan.mission_id,
    goal: plan.goal || '',
    state: plan.state,
    task_count: plan.task_count ?? (plan.tasks?.length || 0),
    tasks: plan.tasks || [],
    cost_estimate_usd: plan.cost_estimate_usd,
    cost_ceiling_usd: plan.cost_ceiling_usd,
    approval_deadline_at: plan.approval_deadline_at,
  }
  return [newWidget({ type: 'mission_approval', title: MISSION_APPROVAL_TITLE, data, source: SOURCES.mission, conversationId })]
}

/** PRD-193 S3 (P2-12): a gated action waits; the person approves or denies it on its card. */
function toolApprovalWidgets(ask: ToolData['tool_approval'], conversationId: string): NewWidget[] {
  if (ask?.grant_id == null) return []
  const source: WidgetSource = { type: TOOL, name: ask.action || 'platform_action' }
  return [newWidget({ type: 'tool_approval', title: TOOL_APPROVAL_TITLE, data: { ...ask }, source, conversationId })]
}

export function databaseWidget(result: DatabaseResult, conversationId: string): NewWidget<DataWidgetData> {
  const rows: DataWidgetData['rows'] = result.data || []
  const named = result.columns && result.columns.length > 0
  return newWidget({
    type: 'data',
    title: `${result.database || 'Query'} Result`,
    data: {
      columns: named ? result.columns : Object.keys(rows[0] ?? {}),
      rows,
      sql: result.sql,
      database: result.database,
      rowCount: result.row_count || rows.length,
      executionTime: result.execution_time_ms,
      charts: result.pandas_ai?.charts?.map((chart) => ({
        filename: chart.filename || 'chart.png',
        mimeType: chart.mime_type || 'image/png',
        base64: chart.base64,
      })),
      pandasAiSummary: result.pandas_ai?.summary,
      explanation: result.explanation,
      rephrased_query: result.rephrased_query,
      follow_up_questions: result.follow_up_questions,
    },
    source: SOURCES.database,
    conversationId,
  })
}

type RawChunk = { content?: string; excerpt?: string; similarity?: number; chunk_index?: number }

export function documentWidget(doc: DocumentReference, conversationId: string): NewWidget<DocumentWidgetData> {
  return newWidget({
    type: 'document',
    title: doc.filename || doc.title || 'Document',
    data: {
      content: doc.full_content || doc.excerpt || doc.preview || doc.content || '',
      format: 'markdown',
      filename: doc.filename,
      filePath: doc.file_path,
      similarity: doc.similarity,
      relevance: doc.relevance,
      chunkCount: doc.chunk_count,
      chunks: doc.chunks?.map((chunk: RawChunk) => ({
        content: chunk.content || chunk.excerpt || '',
        excerpt: chunk.excerpt,
        similarity: chunk.similarity,
        chunkIndex: chunk.chunk_index,
      })),
      downloadUrl: doc.download_url,
      hasFullContent: doc.has_full_content ?? false,
    },
    source: SOURCES.document,
    conversationId,
  })
}

export function codeWidget(snippet: CodeSnippet, conversationId: string): NewWidget<CodeWidgetData> {
  return newWidget({
    type: 'code',
    title: snippet.symbol_name || snippet.file_path || 'Code Snippet',
    data: {
      code: snippet.code,
      language: snippet.language || 'python',
      filePath: snippet.file_path,
      lineNumber: snippet.line_number,
      explanation: snippet.explanation,
      symbolName: snippet.symbol_name,
    },
    source: SOURCES.code,
    conversationId,
  })
}

/** "Ada <ada@example.com>", a bare address, or an address object, as `{ name, email }`. */
function emailAddress(address: AddressLike): EmailAddress {
  if (!address) return { email: 'unknown' }
  if (typeof address === 'object') return address.email ? { ...address, email: address.email } : { email: String(address) }
  const named = address.match(/^(.+?)\s*<([^>]+)>$/)
  return named ? { name: named[1].trim(), email: named[2].trim() } : { email: address.trim() }
}

function emailAddresses(addresses: AddressLike | AddressLike[]): EmailAddress[] {
  if (!addresses) return []
  return Array.isArray(addresses) ? addresses.map(emailAddress) : [emailAddress(addresses)]
}

type EmailInList = NonNullable<EmailWidgetData['emails']>[number]

function emailInList(email: RawEmail): EmailInList {
  return {
    id: email.id || email.messageId || generateUUID(),
    threadId: email.threadId,
    subject: email.subject || '(No Subject)',
    from: emailAddress(email.from || email.sender),
    to: emailAddresses(email.to || email.recipients),
    date: email.date || email.receivedAt || new Date().toISOString(),
    snippet: email.snippet || email.body?.substring(0, SNIPPET_CHARS) || '',
    body: email.body || email.content || email.snippet || '',
    bodyHtml: email.bodyHtml,
    isRead: email.isRead ?? true,
    hasAttachments: email.hasAttachments || (email.attachments?.length ?? 0) > 0,
    attachments: email.attachments,
    labels: email.labels || email.tags,
  }
}

function emailWidgets(emails: ToolData['emails'], conversationId: string): NewWidget[] {
  if (!Array.isArray(emails) || emails.length === 0) return []
  const data: EmailWidgetData = { mode: 'list', emails: emails.map(emailInList) }
  return [newWidget({ type: 'email', title: `Emails (${emails.length})`, data, source: SOURCES.email, conversationId })]
}

/** PRD-63: a document the turn wrote. */
function generatedDocumentWidgets(doc: ToolData['generated_document'], conversationId: string): NewWidget[] {
  if (!doc) return []
  const data: DocumentWidgetData = {
    content: doc.content || `*Document generated: ${doc.filename}*`,
    format: 'markdown',
    filename: doc.filename,
    downloadUrl: doc.download_url,
    hasFullContent: true,
  }
  return [newWidget({ type: 'document', title: doc.title || doc.filename || 'Generated Document', data, source: SOURCES.generated, conversationId })]
}

function terminalTitle(command: string | undefined): string {
  if (!command) return 'Terminal'
  return `$ ${command.substring(0, COMMAND_TITLE_CHARS)}${command.length > COMMAND_TITLE_CHARS ? '...' : ''}`
}

function terminalWidgets(run: ToolData['terminal_output'], conversationId: string): NewWidget[] {
  if (!run) return []
  const data: TerminalWidgetData & { stderr: string } = {
    command: run.command || '',
    output: run.output || '',
    stderr: run.stderr || '',
    exitCode: run.exitCode ?? 0,
    executionTime: run.executionTime,
    workingDirectory: run.workingDirectory,
  }
  return [newWidget({ type: 'terminal', title: terminalTitle(run.command), data, source: SOURCES.terminal, conversationId })]
}

function listed<T>(items: readonly T[] | null | undefined): readonly T[] {
  return Array.isArray(items) ? items : []
}

/** Every widget a `tool-data` frame puts on the canvas, in the order they are drawn. */
export function widgetsFromToolData(toolData: ToolData, conversationId: string): NewWidget[] {
  return [
    ...missionApprovalWidgets(toolData.mission_approval, conversationId),
    ...toolApprovalWidgets(toolData.tool_approval, conversationId),
    ...listed(toolData.database_results).map((result) => databaseWidget(result, conversationId)),
    ...listed(toolData.documents).map((doc) => documentWidget(doc, conversationId)),
    ...listed(toolData.code_snippets).map((snippet) => codeWidget(snippet, conversationId)),
    ...emailWidgets(toolData.emails, conversationId),
    ...generatedDocumentWidgets(toolData.generated_document, conversationId),
    ...terminalWidgets(toolData.terminal_output, conversationId),
  ]
}
