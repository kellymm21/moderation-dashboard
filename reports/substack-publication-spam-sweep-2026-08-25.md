# Substack publication-spam queue sweep — 2026-08-25

Skill version: v1.1  
Mode: REPORT-ONLY scheduled  
Status: DEGRADED — NOT RUN

## Queue state

Unavailable. The read-only Snowflake MCP connection was not configured: the Snowflake tool namespace was absent and `SNOWFLAKE_MCP_SERVER_URL` and `SNOWFLAKE_PAT_TOKEN` were unset.

- Open queue count: unavailable
- Oldest task: unavailable
- Newest task: unavailable
- Delta from previous reliable run: unavailable; no reliable baseline was accessible
- Flag-reason distribution: unavailable

## Phase 1.5 human gate

No queue publications, recent-account anchors, hard-vertical candidates, or known jito manager/jito foundation and googlemybusiness clusters could be inspected. No cluster met an evidence threshold because no source rows were available.

- New clusters with at least 100 accounts: unavailable
- Proposed UIDs pending human approval: **none**
- Account/publication counts and ARR at risk: unavailable
- Anchor-to-queue sizing ratios: unavailable
- Closed-loop subscription checks: not run
- Carve-outs: none adjudicated; no account data was accessed
- Spot-check rows and admin links: unavailable
- Rule-health findings: unavailable

## Degradations

1. Phase 0 and both analysis lanes were blocked before the first query.
2. No prior scheduled run was accessible for a reliable delta baseline.
3. The designated GitHub repository is public, so future account-level reports containing exact UIDs, admin links, or private moderation evidence must be delivered through an access-controlled destination rather than committed here.
4. A setup request was recorded for the two missing Snowflake MCP secrets. The configured role must remain least-privileged and read-only.

No ban, approval, moderation-task closure, admin endpoint call, or enforcement-state write was performed.

Kelly, which cluster should be actioned after a successful read-only rerun identifies eligible clusters?
