# Reporting security problems

Report security problems privately through GitHub. Open this repository's
**Security** tab, choose **Advisories**, then **Report a vulnerability**. Only
the repository's administrators and security managers can see the report until
an advisory is published. There is no security email address.

Do not post credentials, harmful prompts, model outputs or exploit details in
public issues. Ordinary installation bugs belong in the bug template.

Reports should identify the affected Tenet version, component, impact and a
minimal benign reproduction. Steering files are data, but loading model weights,
running external backends and exposing the local API cross different trust
boundaries; identify which boundary is affected. Redact tokens and private paths.

Tenet is alpha software. Security fixes target the current main branch; no
older release has a promised support window or response deadline.
