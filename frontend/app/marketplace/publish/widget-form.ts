/** What the publish wizard edits, and a stored widget as that form. */

export interface WidgetForm {
  name: string
  display_name: string
  description: string
  categories: string[]
  bundle_url: string
  permissions: string[]
  min_plan: string
  icon_url: string
  screenshots: string[]
  readme: string
  pricing_type: string
  price_cents: number
  currency: string
}

/** A widget as `GET /api/widget-marketplace/widgets/{id}` returns it: a field nobody filled in is null. */
export type StoredWidget = { id: string; status?: string } & { [K in keyof WidgetForm]?: WidgetForm[K] | null }

/** The states the server refuses to save a widget in, and what its developer is told. */
const NOT_EDITABLE: Readonly<Record<string, string>> = {
  review: 'It is being reviewed. You can edit it once it is published.',
  suspended: 'It is suspended, and a suspended widget cannot be changed.',
}

/** Why `widget` cannot be edited now; null when it can. */
export const whyNotEditable = ({ status }: StoredWidget): string | null => NOT_EDITABLE[status ?? ''] ?? null

export const EMPTY_WIDGET_FORM: WidgetForm = {
  name: '',
  display_name: '',
  description: '',
  categories: [],
  bundle_url: '',
  permissions: [],
  min_plan: '',
  icon_url: '',
  screenshots: [],
  readme: '',
  pricing_type: 'free',
  price_cents: 0,
  currency: 'USD',
}

/** The form for `widget`: its own fields, and the empty form's value for each one it does not have. */
export function widgetForm(widget: StoredWidget): WidgetForm {
  const fields = Object.entries(EMPTY_WIDGET_FORM) as [keyof WidgetForm, unknown][]
  return Object.fromEntries(fields.map(([field, empty]) => [field, widget[field] ?? empty])) as unknown as WidgetForm
}
