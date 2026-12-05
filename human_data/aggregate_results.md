# Human evaluation: aggregate results

These are the figures reported in the thesis (Sections 4.2 and 4.3). Participants were students of
the Software Engineering II course at the Federal University of Piauí (UFPI). 22 accounts were
created and 12 students voted, on 6 team repositories. There were two periods: P1 (pilot,
Nov 5–9, 2026) and P2 (main, Nov 10–17, 2026). Admin and test-mode votes are excluded.

The study was run in Portuguese. The questionnaire items below are English translations; the
original wording is in the thesis.

## Votes

56 real votes in 23 conversations: P1 had 18 votes from 10 participants; P2 had 38 votes from 7
participants, in 12 conversations on 5 repositories. One participant cast 22 of the 38 P2 votes.

### Per pipeline (P2)

| Pipeline | Comparisons | Wins | Losses | Ties | Both bad | Win rate | BT strength [95% CI] |
|---|---|---|---|---|---|---|---|
| Vector | 27 | 5 | 11 | 9 | 2 | 0.31 | −0.30 [−0.70; 0.06] |
| Graph | 25 | 8 | 7 | 8 | 2 | 0.53 | 0.03 [−0.38; 0.44] |
| Adaptive | 24 | 11 | 6 | 5 | 2 | 0.65 | 0.27 [−0.16; 0.73] |

Win rate = wins / (wins + losses). In the Bradley-Terry (BT) strength, ties count as half a win,
"both bad" votes are excluded, and a light regularization is applied (Gaussian prior, std. dev. 1).
The CI comes from 2,000 bootstrap resamples with a fixed seed. All figures are produced by
`python analysis/analyze_votes.py`.

### Per pair (P2)

| Pair | Votes | Wins of 1st | Wins of 2nd | Ties | Both bad |
|---|---|---|---|---|---|
| Vector × Graph | 14 | 2 | 5 | 6 | 1 |
| Vector × Adaptive | 13 | 3 | 6 | 3 | 1 |
| Graph × Adaptive | 11 | 3 | 5 | 2 | 1 |

### Other slices (win rate)

| Slice | Vector | Graph | Adaptive |
|---|---|---|---|
| P2 without the most active participant (16 votes) | 0.36 | 0.62 | 0.56 |
| P1 + P2 (56 votes) | 0.46 | 0.38 | 0.65 |
| P1 + P2 without the most active participant (33 votes) | 0.53 | 0.35 | 0.61 |

In every slice, all Bradley-Terry confidence intervals include zero.

### P2 questions by category

Classified with the help of an LLM and reviewed by the author.

| Category | Questions | Ties or both bad | Wins (V / G / A) |
|---|---|---|---|
| Factual, about the metadata | 15 | 3 | 4 / 3 / 5 |
| Assessment of the team or its members | 8 | 5 | 0 / 1 / 2 |
| Project summary | 5 | 2 | 0 / 2 / 1 |
| Outside the scope of the extracted data | 5 | 1 | 1 / 1 / 2 |
| Generative, or about the chat itself | 5 | 3 | 0 / 1 / 1 |
| **Total** | **38** | **14** | **5 / 8 / 11** |

## Post-use questionnaire (12 respondents)

### System Usability Scale

Mean 84.2; median 85.0; standard deviation 12.1; minimum 62.5; maximum 100. Eleven of the 12
respondents scored above 68.

### Statements (1–5 scale; "agree" = 4 or 5, "disagree" = 1 or 2)

| Statement | Median | Agree | Disagree |
|---|---|---|---|
| The answers were correct with respect to what I know about the project | 4 | 10 | 0 |
| The answers addressed what I asked | 4 | 10 | 2 |
| I would trust the answers without checking on GitHub | 2.5 | 4 | 6 |
| The length of the answers was adequate | 4 | 12 | 0 |
| Tables, lists and links helped me understand the answer | 5 | 11 | 0 |
| It was easy to notice differences between answer A and answer B | 4 | 8 | 0 |
| I knew what kind of question the chat could answer | 4 | 7 | 3 |
| I would be comfortable if the tool supported the assessment of my team | 3.5 | 6 | 0 |
| It was easy to log in and create my password on first access | 4.5 | 10 | 1 |
| I understood how to vote and what each option meant | 5 | 11 | 0 |
| The waiting time for answers was acceptable | 4.5 | 9 | 0 |
| Reading and comparing two answers at the same time was comfortable | 3 | 5 | 2 |
| It was clear that the conversation continued from the chosen answer | 4 | 7 | 3 |
| Having to vote on every question got in the way of the conversation | 2 | 3 | 7 |
| I understood when I needed to click "Update" | 3.5 | 6 | 4 |

### Problem situations (situations nobody reported are omitted)

| Situation | Happened | Got in the way |
|---|---|---|
| Contribution measured only by quantity, not by what was done | 6 | 4 |
| Outdated data (recent commits, PRs or issues missing) | 5 | 4 |
| The answer said the information was unavailable, but it existed in the repository | 4 | 3 |
| No answer about branches, sprints, estimates, milestones or the GitHub board | 4 | 3 |
| Did not know what to ask beyond the suggested question | 4 | 3 |
| No answer about the code content (tests, merge conflicts) | 3 | 3 |
| Problems with login, password or repository access | 3 | 3 |
| Answers A and B so similar that it was hard to choose | 8 | 2 |
| The answer contained wrong data (number, author, date, PR or issue) | 4 | 2 |
| The chat did not understand follow-up questions | 3 | 2 |
| Answers A and B contradicted each other | 5 | 1 |
| The chat took too long to answer | 5 | 1 |
| Bot accounts treated as team members | 1 | 1 |
| Answers too long | 6 | 0 |
