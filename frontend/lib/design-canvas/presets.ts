import type { CanvasPreset } from './types'

export const DESIGN_CANVAS_PRESETS: readonly CanvasPreset[] = [
  {
    id: 'war-room-console',
    label: 'War Room Console',
    description: 'Interactive PDLC UI prototype with severity tabs, approval drawer, and live tweaks',
    filePath: 'App.jsx',
    defaultViewport: 'desktop',
    code: `const TWEAKS = /*EDITMODE-BEGIN*/{
  "accentColor": "#c44a1a",
  "surfaceBg": "#f8f7f4",
  "cardRadius": 14,
  "title": "Cluster War Room — Live Triage",
  "showExecutorBadge": true
}/*EDITMODE-END*/;

function App() {
  const [tweaks, setTweaks] = React.useState(TWEAKS);
  const [selectedId, setSelectedId] = React.useState('INC-402');
  const [approved, setApproved] = React.useState({});

  React.useEffect(() => {
    function onMessage(ev) {
      if (!ev.data) return;
      if (ev.data.type === '__update_tweaks' && ev.data.tweaks) {
        setTweaks((prev) => ({ ...prev, ...ev.data.tweaks }));
      }
      if (ev.data.type === 'codesign:tweaks:apply' && ev.data.values) {
        setTweaks((prev) => ({ ...prev, ...ev.data.values }));
      }
    }
    window.addEventListener('message', onMessage);
    return () => window.removeEventListener('message', onMessage);
  }, []);

  const incidents = [
    {
      id: 'INC-402',
      severity: 'SEV-1',
      service: 'payments-ingress · eu-north-1',
      summary: 'Pod crashloop after secret-provider mount timeout',
      grantHash: 'ed25519:9459555c...a1b4',
      proposedFix: 'Bump CSI mount timeout 5s → 15s and pin chart v0.16.1',
    },
    {
      id: 'INC-403',
      severity: 'SEV-2',
      service: 'ledger-worker · staging',
      summary: 'Elevated 502 latency on Valkey reconnect spike',
      grantHash: 'ed25519:71bc042a...9e11',
      proposedFix: 'Enable jittered backoff on Valkey pool (PR #1848)',
    },
  ];

  const active = incidents.find((i) => i.id === selectedId) || incidents[0];
  const isApproved = Boolean(approved[active.id]);

  return (
    <div style={{ minHeight: '100vh', background: tweaks.surfaceBg, color: '#18181b', fontFamily: 'system-ui, -apple-system, sans-serif', padding: 28 }}>
      <header style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 24 }}>
        <div>
          <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: '0.12em', textTransform: 'uppercase', color: tweaks.accentColor }}>
            Automatos Enterprise · Design-First PDLC Prototype
          </div>
          <h1 id="canvas-title" style={{ margin: '6px 0 0', fontSize: 26, fontWeight: 700 }}>{tweaks.title}</h1>
        </div>
        {tweaks.showExecutorBadge && (
          <div style={{ background: '#18181b', color: '#fff', padding: '8px 14px', borderRadius: 999, fontSize: 12, fontWeight: 600 }}>
            Executor Gate · Hash-Bound Ed25519
          </div>
        )}
      </header>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 16 }}>
        <aside style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          {incidents.map((item) => {
            const selected = item.id === active.id;
            return (
              <button
                key={item.id}
                onClick={() => setSelectedId(item.id)}
                style={{
                  textAlign: 'left',
                  padding: 16,
                  borderRadius: tweaks.cardRadius + 'px',
                  border: selected ? '2px solid ' + tweaks.accentColor : '1px solid #e4e4e7',
                  background: '#ffffff',
                  cursor: 'pointer',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
                  <span style={{ fontWeight: 700, fontSize: 13 }}>{item.id}</span>
                  <span style={{ fontSize: 11, fontWeight: 700, color: tweaks.accentColor }}>{item.severity}</span>
                </div>
                <div style={{ fontSize: 13, color: '#3f3f46', marginBottom: 4 }}>{item.service}</div>
                <div style={{ fontSize: 12, color: '#71717a' }}>{item.summary}</div>
              </button>
            );
          })}
        </aside>

        <main style={{ background: '#ffffff', border: '1px solid #e4e4e7', borderRadius: tweaks.cardRadius + 'px', padding: 24 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16 }}>
            <div>
              <div style={{ fontSize: 12, color: '#71717a' }}>{active.service}</div>
              <h2 style={{ margin: '4px 0 0', fontSize: 20 }}>{active.id}: {active.summary}</h2>
            </div>
            <span style={{ fontSize: 12, padding: '4px 10px', borderRadius: 999, background: isApproved ? '#dcfce7' : '#fef3c7', color: isApproved ? '#166534' : '#92400e', fontWeight: 600 }}>
              {isApproved ? 'Grant Signed' : 'Awaiting Human Approval'}
            </span>
          </div>

          <div style={{ background: '#fafafa', border: '1px solid #e4e4e7', borderRadius: Math.max(6, tweaks.cardRadius - 4) + 'px', padding: 16, marginBottom: 20 }}>
            <div style={{ fontSize: 11, textTransform: 'uppercase', letterSpacing: '0.08em', color: '#71717a', marginBottom: 6 }}>
              Proposed Change Plan (Zero-Credential Agent Output)
            </div>
            <div style={{ fontSize: 15, fontWeight: 500, marginBottom: 8 }}>{active.proposedFix}</div>
            <code style={{ fontSize: 12, color: '#52525b' }}>Proposal Digest: {active.grantHash}</code>
          </div>

          <div style={{ display: 'flex', gap: 12 }}>
            <button
              id="approve-grant-btn"
              onClick={() => setApproved((prev) => ({ ...prev, [active.id]: true }))}
              style={{
                background: tweaks.accentColor,
                color: '#ffffff',
                border: 'none',
                borderRadius: 10,
                padding: '10px 18px',
                fontWeight: 600,
                cursor: 'pointer',
              }}
            >
              {isApproved ? 'Approved & Queued for Executor' : 'Sign & Approve Grant'}
            </button>
            <button
              onClick={() => setApproved((prev) => ({ ...prev, [active.id]: false }))}
              style={{
                background: '#f4f4f5',
                color: '#18181b',
                border: '1px solid #d4d4d8',
                borderRadius: 10,
                padding: '10px 16px',
                fontWeight: 500,
                cursor: 'pointer',
              }}
            >
              Send Back to Agent
            </button>
          </div>
        </main>
      </div>
    </div>
  );
}`,
  },
  {
    id: 'executive-deck',
    label: 'Executive Slide Deck',
    description: '16:9 multi-slide HTML presentation structured for native editable PPTX / PDF export',
    filePath: 'deck.html',
    defaultViewport: 'desktop',
    code: `<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, -apple-system, sans-serif; background: #18181b; padding: 24px; display: flex; flex-direction: column; gap: 24px; align-items: center; }
  .slide { width: 960px; min-height: 540px; padding: 52px; background: #f8f7f4; color: #18181b; border-radius: 16px; display: flex; flex-direction: column; justify-content: space-between; }
  .eyebrow { font-size: 13px; letter-spacing: 0.14em; text-transform: uppercase; color: #c44a1a; font-weight: 700; margin-bottom: 14px; }
  h1 { font-size: 44px; line-height: 1.1; font-weight: 700; margin-bottom: 18px; }
  h2 { font-size: 30px; line-height: 1.2; font-weight: 700; margin-bottom: 18px; }
  p { font-size: 19px; line-height: 1.5; color: #3f3f46; max-width: 760px; }
  .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; margin-top: 28px; }
  .card { background: #ffffff; border: 1px solid #e4e4e7; border-radius: 14px; padding: 22px; }
  .metric { font-size: 38px; font-weight: 800; color: #c44a1a; margin-bottom: 6px; }
  .label { font-size: 15px; color: #52525b; }
  .footer { font-size: 12px; color: #71717a; display: flex; justify-content: space-between; border-top: 1px solid #e4e4e7; padding-top: 14px; margin-top: 24px; }
</style>
</head>
<body>
  <section class="slide">
    <div>
      <div class="eyebrow">Automatos Enterprise · Architecture Brief</div>
      <h1>Governed Agentic Engineering</h1>
      <p>Multi-cloud incident triage, sandboxed PDLC delivery, and cryptographic change grants in one Studio.</p>
      <div class="grid">
        <div class="card"><div class="metric">0</div><div class="label">Prod credentials held by agents</div></div>
        <div class="card"><div class="metric">100%</div><div class="label">Hash-bound human approvals</div></div>
        <div class="card"><div class="metric">1</div><div class="label">Unified audit &amp; evidence trail</div></div>
      </div>
    </div>
    <div class="footer"><span>Automatos AI</span><span>Slide 1 / 2</span></div>
  </section>
  <section class="slide">
    <div>
      <div class="eyebrow">Design-First PDLC</div>
      <h2>Prototype Before Pull Request</h2>
      <p>Reviewers pin comments directly on interactive prototypes inside Studio, steering layout and copy before coding agents touch production repositories.</p>
    </div>
    <div class="footer"><span>Automatos AI</span><span>Slide 2 / 2</span></div>
  </section>
</body>
</html>`,
  },
  {
    id: 'mobile-app-preview',
    label: 'Mobile App (IDEA-039)',
    description: 'Phone-sized prototype preview for Idea-to-App flows before Expo/TestFlight builds',
    filePath: 'mobile.jsx',
    defaultViewport: 'mobile',
    code: `const TWEAKS = /*EDITMODE-BEGIN*/{
  "accentColor": "#c44a1a",
  "greeting": "Good morning, Dave",
  "cardRadius": 18
}/*EDITMODE-END*/;

function App() {
  const [tweaks, setTweaks] = React.useState(TWEAKS);
  const [approved, setApproved] = React.useState(false);

  React.useEffect(() => {
    function onMessage(ev) {
      if (!ev.data) return;
      if (ev.data.type === '__update_tweaks' && ev.data.tweaks) {
        setTweaks((prev) => ({ ...prev, ...ev.data.tweaks }));
      }
      if (ev.data.type === 'codesign:tweaks:apply' && ev.data.values) {
        setTweaks((prev) => ({ ...prev, ...ev.data.values }));
      }
    }
    window.addEventListener('message', onMessage);
    return () => window.removeEventListener('message', onMessage);
  }, []);

  return (
    <div style={{ minHeight: '100vh', background: '#0f1115', color: '#fafafa', fontFamily: 'system-ui, -apple-system, sans-serif', padding: 20 }}>
      <div style={{ fontSize: 12, color: '#a1a1aa', marginBottom: 4 }}>Automatos Go · Mobile Prototype</div>
      <h1 style={{ fontSize: 24, margin: '0 0 18px', fontWeight: 700 }}>{tweaks.greeting}</h1>

      <div style={{ background: '#181b22', borderRadius: tweaks.cardRadius + 'px', padding: 18, border: '1px solid #27272a', marginBottom: 14 }}>
        <div style={{ fontSize: 11, fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.1em', color: tweaks.accentColor, marginBottom: 6 }}>
          Action Waiting
        </div>
        <div style={{ fontSize: 16, fontWeight: 600, marginBottom: 6 }}>Promote War Room v0.16.1 to eu-north-1</div>
        <div style={{ fontSize: 13, color: '#a1a1aa', marginBottom: 16 }}>
          Signed digest verified · 38/38 CI checks green · 0 console errors.
        </div>
        <button
          onClick={() => setApproved(!approved)}
          style={{
            width: '100%',
            padding: '12px 16px',
            borderRadius: 12,
            border: 'none',
            background: approved ? '#16a34a' : tweaks.accentColor,
            color: '#fff',
            fontWeight: 700,
            fontSize: 14,
            cursor: 'pointer',
          }}
        >
          {approved ? 'Approved with Face ID ✓' : 'Approve with Face ID'}
        </button>
      </div>
    </div>
  );
}`,
  },
]
