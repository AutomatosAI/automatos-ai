# AWS Bedrock AgentCore Runtime Sandbox Image (`agentcore` driver — PRD-296 Wave 4)

Hardened non-root ARM64 (`linux/arm64`) container image implementing the Amazon Bedrock AgentCore Runtime HTTP contract (`GET /ping`, `POST /invocations` on port `8080`) for Automatos's `AgentCoreSandboxDriver` (`orchestrator/services/sandbox/drivers/agentcore.py`).

## Security & Enterprise Deployment Requirements (Phase 2 Live-Verified in `eu-north-1`)

1. **Zero-Privilege Runtime Execution Role (IMDSv2 Guardrail):**
   - AgentCore Runtime enables IMDSv2 (`169.254.169.254`) inside the Firecracker microVM. Untrusted code running in the sandbox could request an IMDSv2 token for the runtime's `roleArn`.
   - Therefore, the runtime's execution IAM role **must grant ONLY**:
     - `ecr:GetAuthorizationToken` (`*`)
     - `ecr:BatchGetImage`, `ecr:GetDownloadUrlForLayer`, `ecr:BatchCheckLayerAvailability` scoped to the single sandbox ECR repository
     - `logs:CreateLogGroup`, `logs:CreateLogStream`, `logs:PutLogEvents`, `logs:DescribeLogStreams` scoped strictly to this runtime's log group (`arn:<partition>:logs:<region>:<account>:log-group:/aws/bedrock-agentcore/runtimes/<runtime-id>-*`), **not** `/aws/bedrock-agentcore/runtimes/*`.
   - Never attach Bedrock LLM, customer S3 bucket, Secrets Manager, RDS, or Git permissions to the runtime execution role.

2. **Closed Customer VPC Networking (`networkMode: VPC`, `requireServiceS3Endpoint: false`):**
   - Post-May-2026 AgentCore VPC runtimes pull container image layers through customer VPC ENIs (not a service-managed S3 gateway).
   - Attach the runtime to isolated private subnets using a **dedicated non-default security group** with:
     - **Zero inbound rules** (never use the VPC default security group, which allows self-ingress; `server.py` relies on AgentCore Runtime control-plane isolation and has no in-container auth).
     - **Zero `0.0.0.0/0:443` or NAT internet egress** — Route 53 Resolver DNS Firewall only filters DNS lookups and does **not** block raw IP connections (`curl https://<ip>`).
     - Egress rules limited strictly to:
       1. VPC Interface Endpoints (`TCP 443`) for `com.amazonaws.<region>.ecr.api`, `com.amazonaws.<region>.ecr.dkr`, and `com.amazonaws.<region>.logs`
       2. VPC S3 Gateway Endpoint (`TCP 443` scoped to the region's S3 managed prefix list `pl-*`) for ECR image layers
       3. VPC DNS (`UDP/TCP 53` → VPC resolver `+2`)
       4. Private `TCP 443` egress to the internal Git Branch-Guard Proxy security group.
     - Alternatively, if outbound package mirrors are required in a future mode, route egress through AWS Network Firewall with an explicit TLS SNI allowlist (note: the `agentcore` driver currently accepts only `egress_mode="proxy_only"` and refuses `mirror_allowlist`).

3. **Git Branch-Guard Proxy Compensating Control (No Per-Session `source_ip`):**
   - AgentCore microVMs egress via shared AWS VPC Hyperplane ENIs, so `create_session` returns `source_ip=None` and `gtok_*` grants are not bound to a single pod IP (unlike `k8s_sandbox_runner`).
   - **Required compensating control:** serve `/api/git-proxy/*` behind a **dedicated internal listener / NLB** (not the main API load balancer that also admits end users and other services) and restrict that listener's ingress Security Group strictly to the AgentCore Runtime's dedicated Security Group so `gtok_*` tokens cannot be replayed from any other workload in the VPC.

4. **Session Lifecycle (`lifecycleConfiguration`) & Recycle Detection:**
   - AgentCore's default `idleRuntimeSessionTimeout` is 15 minutes, whereas Automatos sandbox TTLs default to `SANDBOX_MAX_TTL_SECONDS=3600` (1 hour) and agent turns frequently pause on human approval cards.
   - Configure the runtime's `lifecycleConfiguration` so both `idleRuntimeSessionTimeout` and `maxLifetime` are `>= SANDBOX_MAX_TTL_SECONDS` (e.g., `3600` seconds).
   - As defense-in-depth, `create_session` writes `/workspace/.automatos_session`; if AWS recycles the microVM mid-session, subsequent ops return HTTP `200` with `{"ok": false, "code": "session_recycled"}` (passed through verbatim by `InvokeAgentRuntime` without wrapping in a `424 RuntimeClientError`), which `AgentCoreSandboxDriver` raises as `SandboxSessionRecycledError` so `SandboxManager` marks the session failed and revokes its `gtok_*` grants instead of running in an empty workspace.

5. **Process Isolation Trade-Off (Shared UID `10001`):**
   - Both `server.py` and executed agent commands run as non-root uid `10001` inside the single-session microVM. Blast radius stays contained to that single session's Firecracker VM; splitting `server.py` and agent execution into separate uids is tracked as a future hardening improvement.

6. **Core Automatos API Configuration (Zero Static AWS Keys & PrivateLink Support):**
   - Grant the Automatos API EKS Pod Identity role `bedrock-agentcore:InvokeAgentRuntime` and `bedrock-agentcore:StopRuntimeSession` scoped to the runtime ARN (`arn:<partition>:bedrock-agentcore:<region>:<account>:runtime/<id>`).
   - If the VPC uses an AWS PrivateLink Interface VPC Endpoint for `com.amazonaws.<region>.bedrock-agentcore` (resolving to private `10.x` IPs), the driver supports it automatically without `OUTBOUND_PRIVATE_ALLOW` overrides because the host is derived strictly from the validated runtime ARN.
   - Set environment variables on `automatos-api`:
     - `ENTERPRISE_CODING_SANDBOXES_ENABLED=true`
     - `SANDBOX_DEFAULT_DRIVER=agentcore`
     - `SANDBOX_AGENTCORE_RUNTIME_ARN=arn:aws:bedrock-agentcore:<region>:<account>:runtime/<id>`
     - `SANDBOX_AGENTCORE_REGION=<region>` (optional; defaults to the ARN's region and does **not** fall back to `AWS_REGION`, so cross-region API/runtime setups work automatically)
     - `SANDBOX_AGENTCORE_QUALIFIER=DEFAULT`
     - `SANDBOX_ALLOWED_IMAGES=<ecr-image-uri-or-logical-tag>` (the AgentCore runtime's container image is fixed by the runtime ARN, so `image_ref` is not used to pick an image at runtime, but it is still validated against `SANDBOX_ALLOWED_IMAGES` and recorded in the sandbox audit trail — include the runtime's ECR image URI or the configured default sandbox image reference here).
