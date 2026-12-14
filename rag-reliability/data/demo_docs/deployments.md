# Deployment and rollback

Production releases begin with a 5% canary for 30 minutes. The release owner compares error rate, p95 latency, and the relevant product metric with the previous stable version before expanding the rollout.

Rollback is required when the new release has an error rate above 2% or p95 latency above 750 milliseconds for ten consecutive minutes. The release owner can also roll back immediately when a security or data-integrity problem appears. A rollback restores the prior application version; database migrations need a separate recovery plan.

Every release record includes the commit SHA, owner, canary start time, observations, and final decision. Changes to an evaluation dataset or model prompt are versioned with the application release.
