/**
 * The id the agent forms save for an app the catalogue has no row for: a negative number from its
 * name, the same hash the backend computes (orchestrator/api/agents.py `_stable_tool_id`) to read
 * `tool_ids` back into app names. An app the catalogue knows is saved by its catalogue id instead.
 */
export function stableToolId(appName: string): number {
  let hash = 0
  for (let i = 0; i < appName.length; i++) hash = (hash * 31 + appName.charCodeAt(i)) | 0
  return hash === 0 ? -1 : -Math.abs(hash)
}

/** The id to save for an app: its catalogue id, or the stable id of its name when it has none. */
export function toolIdOf(app: { readonly id?: number | null; readonly name: string }): number {
  return typeof app.id === 'number' ? app.id : stableToolId(app.name)
}
