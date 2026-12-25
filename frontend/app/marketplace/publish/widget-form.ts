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
export type StoredWidget = { id: string } & { [K in keyof WidgetForm]?: WidgetForm[K] | null }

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
