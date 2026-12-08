# AWS Bedrock AgentCore Runtime Sandbox Image (`agentcore` driver — PRD-296 Wave 4)

Hardened non-root ARM64 (`linux/arm64`) container image implementing the Amazon Bedrock AgentCore Runtime HTTP contract (`GET /ping`, `POST /invocations` on port `8080`) for Automatos's `AgentCoreSandboxDriver` (`orchestrator/services/sandbox/drivers/agentcore.py`).

## Security & Enterprise Deployment Requirements (Phase 2 Live-Verified in `eu-north-1`)

1. **Zero-Privilege Runtime Execution Role (IMDSv2 Guardrail):**
   - AgentCore Runtime enables IMDSv2 (`169.254.169.254`) inside the Firecracker microVM. Untrusted code running in the sandbox could request an IMDSv2 token for the runtime's `roleArn`.
   - Therefore, the runtime's execution IAM role **must grant ONLY**:
     - `ecr:GetAuthorizationToken` (`*`)
     - `ecr:BatchGetImage`, `ecr:GetDownloadUrlForLayer`, `ecr:BatchCheckLayerAvailability` scoped to the single sandbox ECR repository
     - `logs:CreateLogGroup`, `logs:CreateLogStream`, `logs:PutLogEvents`, `logs:DescribeLogStreams` on `/aws/bedrock-agentcore/runtimes/*`
   - Never attach Bedrock LLM, customer S3 bucket, Secrets Manager, RDS, or Git permissions to the runtime execution role.

2. **Customer VPC Networking (`networkMode: VPC`, `requireServiceS3Endpoint: false`):**
   - Post-May-2026 AgentCore VPC runtimes pull container image layers through customer VPC ENIs (not a service-managed S3 gateway).
   - Attach the runtime to private application subnets with a dedicated security group allowing **only**:
     - VPC DNS (`UDP/TCP 53` → VPC resolver `+2`)
     - `TCP 443` for ECR/S3 pulls (filtered by the VPC's Route 53 Resolver DNS Firewall, which blocks unauthorized domains with `NXDOMAIN`)
     - Private `TCP 443` egress to the internal Git Branch-Guard Proxy endpoint.

3. **Core Automatos API Configuration (Zero Static AWS Keys):**
   - Grant the Automatos API EKS Pod Identity role `bedrock-agentcore:InvokeAgentRuntime` and `bedrock-agentcore:StopRuntimeSession` scoped to the runtime ARN (`arn:aws:bedrock-agentcore:<region>:<account>:runtime/<id>`).
   - Set environment variables on `automatos-api`:
     - `ENTERPRISE_CODING_SANDBOXES_ENABLED=true`
     - `SANDBOX_DEFAULT_DRIVER=agentcore`
     - `SANDBOX_AGENTCORE_RUNTIME_ARN=arn:aws:bedrock-agentcore:<region>:<account>:runtime/<id>`
     - `SANDBOX_AGENTCORE_REGION=<region>` (optional; defaults to ARN region / `AWS_REGION`)
     - `SANDBOX_AGENTCORE_QUALIFIER=DEFAULT`
