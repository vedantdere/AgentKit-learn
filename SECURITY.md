# Security policy

aklearn is experimental alpha software. Security fixes target the latest released
0.1.x version and `develop`; there is no security support SLA or long-term support promise.

## Report privately

Use [GitHub's private vulnerability reporting form](https://github.com/vedantdere/AgentKit-learn/security/advisories/new)
when it is available. Repository maintainers must enable private vulnerability
reporting before public launch. If the form is unavailable, contact the repository
owner privately through an established channel; do not publish exploit details,
credentials or sensitive data in an issue.

Include the affected version, reproduction steps, impact, environment and a minimal
sanitized proof of concept. Please allow maintainers time to investigate before
public disclosure. Do not test against third-party services or other users' data.

## Important boundaries

- Joblib/pickle model bundles can execute code. Load only artifacts from a source
  you trust. Manifest checks detect corruption; they do not establish authenticity.
- Shared training examples and opted-in training tools send data to the configured
  model provider. Artifacts can contain rows, prompts, tool arguments and SDK events.
  Provider retention/logging policies still apply. Test/validation partitions must
  never be attached to agent tools.
- Agent Python runs only through the optional Docker math runtime. It uses a
  non-root user, no network, read-only filesystem/input, dropped capabilities and
  resource limits. Containers require a trusted daemon/image and are not a complete
  defense against kernel escapes. Do not mount the Docker socket into the container.
- Candidate tensor validation and host validation scoring do not prove that
  agent-written Python is mathematically gradient-free. Do not run unknown code
  on a production or multi-tenant host without stronger isolation.
- W&B tracking is opt-in and may transmit run metadata/metrics when online mode is
  selected. Keep credentials out of tracker config, terminal logs and artifacts.

Store secrets in local environment variables or a secret manager. Rotate exposed
credentials with their provider. Do not submit secrets to maintainers or CI.
