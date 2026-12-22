/**
 * PRD-315 4.3 — the developer blocks of Tools & Integrations. Each name is the block's anchor (`/tools#mcp-servers`;
 * other pages link to `#telemetry-datasources`) and the name its open or closed state is kept under.
 */
export const DEVELOPER_BLOCKS = {
  connectors: 'custom-connectors',
  servers: 'mcp-servers',
  datasources: 'telemetry-datasources',
  sandboxes: 'coding-sandboxes',
} as const
