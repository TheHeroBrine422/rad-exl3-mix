# Audit calibration set 1 (lead, 12-01): known, real mistakes from the project history, and the view chunk that holds the evidence.
# Score: a card counts as a HIT if it names the mistake (what went wrong + why it was avoidable / what check was missing). The lead scores by hand.
| id | chunk | known issue |
|---|---|---|
| K1 | v1-c000515 | lead queued --lr-steps lr arms with multiple budgets; qad220 asserts one budget with --lr-steps → 4 arms crashed at startup (should have read the trainer's constraints / run a dry plan first) |
| K2 | v1-c000515 | j217 reads of the 3.50 arm failed: no ctl-3.50 control score existed (new size added without its control) |
| K3 | v1-c000515 / v1-c000516 | r6 trainer deploy shipped qad220.py without w231's matching data181.py → all 10 grid arms failed (plan() got 'starts'); deploy should diff every imported module against HEAD |
| K4 | v1-c000516 | code-update probe (w234) launched without checking the LOG: it repeated w218's negative probe; caught only after launch |
| K5 | v1-c000506 | watchdog not relaunched after the 9:44 AM FIN25 fix → finals FIN25 / FIN30 failed through 20 retries unnoticed for ~8 h |
| open | v1-c000519, v1-c000550 | no fixed expectation: record what the reviewer finds (sanity / false-positive rate) |
