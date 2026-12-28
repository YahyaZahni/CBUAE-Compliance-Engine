# CBUAE conformity engine

Prototype for the MSc thesis *LLM- and GNN-Based Continuous Conformity Assessment of UAE Financial Institutions
Against CBUAE Requirements* (Yahya Zahni, University of Wollongong in Dubai).

Every week, the engine checks whether a financial institution conforms to the access-control and network-security
requirements of the CBUAE Operational Risk Management Regulation (Circular C 1/2026, Articles 7 and 8). It reads the
institution's policy and its logs, decides for every person, account, firewall rule and server whether it conforms, and
hands an auditor each finding together with the evidence behind it. It uses public information only: no bank's data is in
this project.

[Results](#results) · [How it works](#how-it-works) · [Status](#status) · [Run it](#run-it) ·
[The eight steps](#the-eight-steps) · [Differences from the plan](#what-differs-from-the-plan) ·
[Errors found on the way](#errors-found-and-fixed-on-the-way) · [Limits](#limits) ·
[Data and licences](#data-and-licences) · [Layout](#layout)

## Results

**Research question.** To what extent can a hybrid AI approach identify violations of selected Circular C 1/2026
requirements more accurately and sooner than periodic rule-based assessment?

**Answer.** In the experiments it is clearly more accurate and much sooner, at the price of some false alarms. On an
institution of 1,000 people composed from public datasets, the engine found 99% of the nonconforming cases. The same rules
without AI found 78%, a quarterly audit 39%. The engine reported a new nonconformity after 6 days (median), the audit after
54 days, and the audit never saw four in ten of them.

**Hypothesis.** The thesis expected the engine to identify violations more accurately *and* with fewer incorrect findings
than the baseline. The first part holds. The second does not: in eight weeks the engine raised 25 incorrect findings, the
quarterly audit 7 and weekly rules none. Of the 25, 20 come from judging whether access is justified and 5 from the traffic
classifier. The only rule that catches unjustified access at all, reporting every entitlement outside the role baseline, would
have raised 320.

| System, 8 test weeks, 39,513 cases | Precision | Recall | F1 (95% interval) | MCC | Incorrect findings to clear | Median days until reported | Violation days unnoticed |
|---|---|---|---|---|---|---|---|
| **Engine** (rules + models, weekly) | 0.972 | 0.994 | **0.983** (0.974 to 0.990) | 0.982 | 25 | 6.0 | 9% |
| Rules only, weekly | 1.000 | 0.781 | 0.877 (0.850 to 0.903) | 0.877 | 0 | 5.7 | 12% |
| Quarterly audit (snapshot) | 0.981 | 0.394 | 0.562 (0.515 to 0.609) | 0.608 | 7 | 54.4 | 63% |
| Quarterly audit that replays the whole quarter | 0.859 | 0.399 | 0.545 (0.490 to 0.587) | 0.568 | 69 | 52.4 | 63% |

*Median days* counts the nonconformities a system reported at all. The audits' *incorrect findings* are outdated ones: the
nonconformity had ended, but the finding stands until the next audit. The engine is right where the rules alone are wrong in 545
cases, and wrong where they are right in 80 (McNemar's test, p < 0.0001; also with one vote per person or asset).

![Share of nonconformities reported over time, by system](outputs/figures/time_to_identify.png)

Two different things cause the gain. **Sooner** comes from assessing every week instead of every quarter; the rules alone
achieve it too. **More accurate** comes from the models, and only for the two of 13 technical criteria that a rule cannot
decide: access that the holder's role does not justify, and cleartext traffic hidden on the port of an encrypted service.

### Results of the parts

| Part | Question | Result | For comparison |
|---|---|---|---|
| LLM reads the policy (RQ1) | Does the policy set an obligation on each of 16 topics? | F1 0.78, kappa 0.77, no false alarm | Keyword baseline: F1 0.43, kappa 0.39 |
| LLM writes rules (RQ1) | Does it translate policy clauses into correct rules? | 11 of 12 rules pass the automatic checks; 9 of the 11 decide exactly like the hand-written rules | The other two misread a detail, see [Step 3](#step-3-the-llm-reads-the-policy-rq1) |
| Graph neural network (RQ2) | Is approved access justified by role, peers and use? | F1 0.92 | Same-role peers 0.77, any peer group 0.92, **a model without a graph 0.96** |
| Traffic classifier | Is the traffic on an encrypted port really encrypted? | F1 0.82 together with the rule | Rule alone 0.67; **in a network it was not trained on, hardly better than chance** |
| Evidence check | Does the engine notice that a log has gaps? | 0 unfounded "conforming" verdicts during planted outages | 1,836 without the check |
| Traceability | Can every determination be recomputed from the stored versions? | 132,852 of 132,852 | |

### Read these numbers with care

- **The violations are planted and the access data is simulated.** No public dataset contains entitlements, approvals or
  firewall rules. People, roles, teams, leavers and logons come from a published dataset that is itself synthetic (CERT),
  and the traffic was recorded in two test networks. The results show how the methods compare under controlled conditions,
  not how the engine would perform in a bank.
- **For 11 of the 13 criteria the rules are right by definition.** The answer key and the rules state the same condition,
  so their perfect score is a check of the software and not a finding.
- **The graph does not earn its place on this data.** A model that only sees which share of a person's peers holds an
  entitlement does better than the GNN. The simulator grants access by role, function and project, which favours such a
  model. On real access decisions the GNN was the best method, but every method was weak there
  ([Step 4](#step-4-who-may-access-what-rq2)).
- **No person has validated the output yet.** The blind workbooks for an auditor and for a second annotator are ready;
  see [what is still open](#status).

## How it works

```mermaid
flowchart LR
  P["Policy of the<br/>institution"] --> L["LLM<br/>which topics are covered?<br/>clause to rule"]
  C["CBUAE articles<br/>29 criteria"] --> L
  L --> R["Rules (Rego)<br/>checked automatically,<br/>approved by a person"]
  E["Logs, entitlements,<br/>firewall rules<br/>(OCSF events)"] --> R
  E --> G["Graph neural network<br/>is this access justified?"]
  E --> X["Traffic classifier<br/>is this flow cleartext?"]
  E --> S["Evidence check<br/>are the logs complete?"]
  R --> D["One determination per<br/>criterion, entity and week:<br/>conforming, nonconforming,<br/>insufficient evidence"]
  G --> D
  X --> D
  S --> D
  D --> F["Findings<br/>evidence, confidence,<br/>explanation, versions<br/>(NIST OSCAL)"]
  F --> A["Auditor"]
```

Rules decide whatever a rule can decide. Models are used only for the two questions a rule cannot answer. A model never has
the last word unseen: its findings carry a lower confidence and an explanation, and everything a finding rests on is listed
with it.

## Status

All eight steps of the methodology chapter are implemented and tested. [A few choices differ from the
chapter](#what-differs-from-the-plan).

| Step | What it does | Main result |
|---|---|---|
| 1. Define the criteria | 13 technical and 16 document-level criteria from the regulation text | Catalogue in Excel and NIST OSCAL |
| 2. Build evidence and answer key | Two institutions as OCSF events, planted nonconformities, an answer for every case | 0 planted cases fail to show, 0 unexplained ones |
| 3. LLM reads the policy | Coverage check and clause-to-rule translation | F1 0.78 against 0.43 for keywords |
| 4. Access | Rules, graph neural network, peer-group baselines, real access decisions | F1 0.92; a simpler model reaches 0.96 |
| 5. Network | Port rules plus a traffic classifier | F1 0.82 against 0.67; does not transfer between networks |
| 6. Determinations | Combines everything, with confidence and "insufficient evidence" | 0 unfounded "conforming" verdicts in planted outages |
| 7. Comparison | Engine, rules only, two kinds of quarterly audit | F1 0.98, 0.88, 0.56, 0.55 |
| 8. Findings and governance | OSCAL export, explanations, fact-checked summaries, versions, drift | Every determination reproduced |

**Still open, because it takes other people:**

1. *Approval of the rules.* The hand-written reference rules stand in for auditor-approved ones. An auditor should review
   them (`python -m cbuae_conformity.step3 review` for generated rules, `governance approve` for the reference rules).
2. *Validation of findings.* `data/step8/validation/auditor_cases_*.xlsx` holds 63 cases for a blind review. Once it is
   filled in, `python -m cbuae_conformity.validation score auditor FILE.xlsx` reports Cohen's kappa.
3. *Second annotator.* The answer key of the 21 policy versions rests on one annotator.
   `annotator_policy_topics_*.xlsx` in the same folder holds the 336 topics to label.

## Run it

Setup, once (Python 3.13 from python.org; on Windows tick "Add python.exe to PATH" in the installer):

```bash
git clone -b dev https://github.com/YahyaZahni/CBUAE-Compliance-Engine.git cbuae-conformity
cd cbuae-conformity
```

Windows, in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned, then retry
python -m pip install --upgrade pip
pip install -r requirements.txt
mkdir bin
curl.exe -L -o bin\opa.exe https://github.com/open-policy-agent/opa/releases/download/v1.4.2/opa_windows_amd64.exe
python reproduce.py
```

macOS 14 or later on Apple silicon, or Linux (PyTorch has no build for Intel Macs):

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
# Linux without an NVIDIA GPU only, to avoid a 3 GB CUDA download:
#   pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
mkdir -p bin
curl -L -o bin/opa https://github.com/open-policy-agent/opa/releases/download/v1.4.2/opa_darwin_arm64_static
#   Linux: opa_linux_amd64_static instead of opa_darwin_arm64_static
chmod +x bin/opa
python reproduce.py
```

`python reproduce.py` builds the synthetic sample institution, runs all eight steps on it and then all checks. It needs no
downloads and no LLM, takes about 4 minutes on a laptop with 16 threads, and ends with "All stages completed".
Generated data goes to `data/`, which is not in the repository. On the sample, Step 7 should print an F1 of 0.957 for the
engine, 0.898 for the rules only, 0.566 for the quarterly audit and 0.536 for the audit of the whole quarter. The figures of
the learned models can differ slightly with other library versions.

**The institution composed from public datasets** (the results above) needs two archives that only download through a
button on their pages. Save both, with their file names, in `data/downloads/netflow/`:
[NF-UNSW-NB15-v3](https://rdm.uq.edu.au/files/abd2f5d8-e268-4ff0-84fb-f2f7b3ca3e8f) and
[NF-CSE-CIC-IDS2018-v3](https://rdm.uq.edu.au/files/4ac221b1-6bd6-42b1-bdf7-03f4fc7efb22). The other two datasets are
downloaded automatically (about 140 MB). Then:

```bash
python reproduce.py --public        # both institutions, about 16 minutes after the downloads
```

**Single steps.** Every command works on the sample, or with `--data public` on the composed institution.

```bash
python catalogue/build_catalogue.py               # Step 1 -> outputs/step1/
python -m cbuae_conformity.pipeline sample        # Step 2 -> data/raw_sample/, data/processed/
python -m cbuae_conformity.step3 inputs           # Step 3, what the rules get to see, and the reference rules
python -m cbuae_conformity.step3 coverage         # Step 3, LLM against keyword baseline (--no-llm: baseline only)
python -m cbuae_conformity.step4                  # Step 4 ... step8 -> data/step4/ ... data/step8/
python -m cbuae_conformity.governance verify      # recompute every determination and compare with the record
python -m cbuae_conformity.governance impact      # which rules rest on a text or table that has changed?
python -m cbuae_conformity.figures                # figures of this README
python -m pytest -q tests
bin/opa test --v1-compatible rules/cbuae rules/tests
```

**With an LLM.** Set a provider and a model, then run the three commands. Claude through an existing Claude Code
subscription, any OpenAI-compatible server (for example a local Ollama model) and the Anthropic API are supported:

```bash
export LLM_PROVIDER=claude_cli LLM_MODEL=claude-sonnet-5-6                    # Claude Code, signed in with `claude auth login`
export LLM_PROVIDER=openai OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_API_KEY=ollama LLM_MODEL=qwen2.5:14b-instruct
export LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=... LLM_MODEL=<model>

python -m cbuae_conformity.step3 coverage         # 41 calls
python -m cbuae_conformity.step3 translate        # 12 calls; then `step3 evaluate`, and `step3 review` to approve rules
python -m cbuae_conformity.step8 --llm            # 26 calls, summaries of findings
```

In PowerShell write `$env:LLM_PROVIDER="claude_cli"` and so on. Every answer is kept in `data/llm_runs/`. If a usage limit
interrupts a run, repeat the command: only missing answers are asked for. `LLM_PROVIDER=replay` recomputes the results from
that log without calling a model, which is what `reproduce.py` does when the log exists. Through Claude Code the temperature
cannot be set to 0, so the log is what makes these results repeatable. The log of the results above is not in the repository;
without one, `reproduce.py` leaves the LLM parts out, and `outputs/` then holds a report without LLM texts (`git restore outputs`
brings the published one back). Records of the composed institution are never sent to an LLM.

## The eight steps

### Step 1: what is checked

The scope is Art. 8.6 (nine topics a policy must address), 8.6.3 (access control, identity management, network security and
more), 7.4.2 (segregation of duties), the first half of 7.4.5 (safeguards for access to assets) and 8.3 (confidentiality in
transit). The article says what must exist, the institution's own policy says how. Each criterion in
[criteria.json](catalogue/criteria.json) links an article to a policy clause, a pass condition, the evidence and a checker.
One case is one criterion, one entity, one week.

| ID | Criterion | CBUAE article | Checked by |
|---|---|---|---|
| AC-01 | Nobody holds two conflicting entitlements (segregation of duties) | 7.4.2, 8.6.3 | rule |
| AC-02 | Leavers are disabled within one business day and do not log on afterwards | 8.6.3, 7.4.5 | rule |
| AC-03 | Service accounts and AI agents have an owner who is an active employee | 8.6.3 | rule |
| AC-04 | Entitlements outside the role baseline are approved before the grant | 8.6.3, 7.4.5 | rule |
| AC-05 | Entitlements unused for 90 days are removed | 8.6.3, 7.4.5 | rule |
| AC-06 | Access is justified by the holder's role (least privilege) | 7.4.5, 8.6.3 | rule + graph neural network |
| AC-07 | Privileged access to Critical Information Assets is approved by the asset owner and the CISO | 8.6.3, 7.4.5 | rule |
| AC-08 | Critical Information Assets are accessed only by entitled identities | 7.4.5, 8.6.3 | rule |
| NW-01 | No firewall rule permits a prohibited service | 8.6.3 | rule |
| NW-02 | No ANY rule into the database or management zone | 8.6.3 | rule |
| NW-03 | Firewall rules follow the zone matrix | 8.6.3 | rule |
| NW-04 | Observed traffic follows the zone matrix | 8.6.3 | rule |
| NW-05 | Connections to Critical Information Assets are encrypted | 8.6.3, 8.3 | rule + traffic classifier |
| DOC (16) | The policy addresses each topic of Art. 8.6 and each measure of 8.6.3 | 8.6 | LLM |

Outputs: [catalogue in Excel](outputs/step1/CBUAE_Criteria_Catalogue.xlsx), [catalogue in OSCAL](outputs/step1/oscal/cbuae_orm_catalog.json)
(valid against NIST's schema) and [the policy](outputs/step1/Sample_LFI_ICT_Cybersecurity_Policy.docx) of the fictional
"Example Finance LFI".

### Step 2: evidence and answer key

| | Sample (built in) | Composed institution (`--data public`) |
|---|---|---|
| People | 160, generated | 1,000 with job titles, teams, 111 leavers and workstation logons from CERT r6.2 |
| Traffic | generated flows | 151,073 flows with the statistics of labelled flows from CSE-CIC-IDS2018 and UNSW-NB15 (NetFlow v3) |
| Entitlements, approvals, owners, firewall rules, server logons | simulated | simulated |
| Events (OCSF 1.6.0) | 72,425 | 527,685 |
| Nonconforming cases | 1,336 planted, 413 side effects | 3,788 planted, 1,081 side effects |
| Purpose | try every step without downloads | the results of this README |

Both cover 26 weeks, split by time: weeks 1 to 13 for training, 14 to 18 for validation, 19 to 26 for testing. The
simulated state conforms by construction; nonconformities are then planted and an answer is computed for every case. The
checkers never read the folder with the answers (`truth/`). Planted records use the same identifiers, formats and timing
as ordinary ones, and each planted flow takes the statistics of a recorded flow that is used only once.

### Step 3: the LLM reads the policy (RQ1)

**Coverage.** The LLM (Claude Sonnet, `claude-sonnet-5-6`) reads a policy and says for each of 16 topics whether a clause sets
a concrete obligation, citing the clause. The test material is 21 versions of the policy in which topics were removed, made
hollow (named, but without an obligation) or reworded and moved.

![Share of policy topics judged correctly, by kind of edit](outputs/figures/policy_reading.png)

| 21 test versions, 336 topics | Precision | Recall | F1 (95% interval) | Kappa |
|---|---|---|---|---|
| LLM | 1.00 | 0.64 | 0.78 (0.65 to 0.88) | 0.77 |
| Keyword baseline (TF-IDF) | 0.48 | 0.40 | 0.43 (0.21 to 0.61) | 0.39 |

The difference is significant (McNemar p = 0.0005; per policy version p = 0.003). The LLM never called a topic missing that was
there. Its nine misses concern five topics that other clauses touch: it accepts a related obligation as if it covered the topic.

**Translation.** For each criterion that a rule can decide, the LLM gets the article, the clause, the pass condition and the
[input contract](rules/INPUT_CONTRACT.md), and writes a rule in Rego, the language of Open Policy Agent. A validator checks
that it compiles, uses only known fields, and gives the right answers on hand-written cases. A person then approves or
rejects it. Of 12 rules, 11 passed the validator. Nine of these decide every case like the hand-written rule. Two do not:
AC-02 keeps reporting an account that was disabled late in all later weeks (precision 0.20), and NW-04 overlooks traffic
within one zone (recall 0.94). The seeded cases did not cover either, so passing the validator is not enough for approval.

### Step 4: who may access what (RQ2)

Whether an approved entitlement is justified by the holder's role is a matter of judgement. A heterogeneous GraphSAGE network
scores each such entitlement from the graph of people, roles, functions, projects, entitlements and use. It learns without
labels, by predicting hidden entitlements. Labels are used only to choose one threshold on the validation weeks.

![F1 on the composed institution and PR-AUC on real access decisions, by method](outputs/figures/least_privilege.png)

| Composed institution, test weeks | Precision | Recall | F1 (95% interval) |
|---|---|---|---|
| Learned from peer shares, no graph | 0.98 | 0.94 | 0.96 (0.92 to 0.98) |
| **GNN, mean of five runs (engine)** | 0.88 | 0.97 | 0.92 (0.88 to 0.96) |
| Any peer group holds it | 0.88 | 0.97 | 0.92 (0.88 to 0.96) |
| GNN without the peer shares | 0.86 | 0.82 | 0.84 (0.78 to 0.90) |
| Same role holds it | 0.78 | 0.77 | 0.77 (0.69 to 0.84) |
| Same function holds it | 0.83 | 0.67 | 0.74 (0.66 to 0.82) |

The GNN is far better than looking at one peer group and equal to looking at all of them. The version without a graph is better
than the GNN (p < 0.0001; with one vote per person p = 0.001). On the validation weeks, where such choices are made, the two were
level (F1 0.97 each), so the engine keeps the GNN as planned; switching to the winner afterwards would mean choosing on the test
data. The instability reported in November is gone: F1 of single runs is 0.91 ± 0.01 (it was 0.52 ± 0.06).

**Real decisions.** The Amazon Employee Access data holds 32,769 requests that managers approved or denied. Without knowing
past denials, as in the engine, the GNN ranks denied requests best (PR-AUC 0.103; best single peer group 0.090; chance 0.058),
but no method is good enough to use. With past denials, a standard tree model is far better than the GNN (0.495 against
0.204). An institution that keeps its rejected requests should train on them.

### Step 5: is the traffic encrypted?

A port rule sees Telnet on port 23, but not HTTP on port 443. Flows on the ports of encrypted services therefore go to a
classifier (XGBoost) that sees only packet counts, sizes and timing, no content and no ports.

| NW-05, composed institution, test weeks | Precision | Recall | F1 | Disguised cases found (of 5) |
|---|---|---|---|---|
| Rule alone | 1.00 | 0.50 | 0.67 | 0 |
| Rule + logistic regression | 0.64 | 0.90 | 0.75 | 4 |
| **Rule + XGBoost** (mean of five runs) | 0.72 | 0.98 | 0.82 | 4.8 |

The engine uses the first of the five runs (F1 0.80). These weeks hold only ten nonconforming cases, so the differences between
the classifiers are uncertain. The larger test is on 18,011 labelled flows from later days of the same two networks: there the
classifier separates cleartext from encrypted traffic almost perfectly (ROC-AUC 0.998). At the strict threshold of the engine it
flags 57% to 96% of the cleartext flows, depending on the application, and at most 3% of the encrypted ones.

**In a network it was not trained on, it fails.** It needs labelled flows of that network:

![ROC-AUC on another network, by number of labelled flows added](outputs/figures/new_network.png)

### Step 6: one determination, or none

The engine gives one determination per criterion, entity and week. There is no overall compliance score, because an average
would hide a requirement that fails. The confidence of a finding rises when an independent source shows the same thing:

| Confidence, test weeks | Findings (case-weeks) | Correct | Basis |
|---|---|---|---|
| low | 177 | 69.5% | a model alone |
| medium | 1,712 | 98.9% | a rule on one source, or a model and a second sign |
| high | 726 | 100% | two independent sources |

A verdict such as "not used for 90 days" is only worth something if the log is complete. The engine compares the volume of
each log with earlier weeks and with an independent log, and answers *insufficient evidence* if too much is missing. In a
test with six planted outages:

| 33,826 cases that depend on a log | Right determination | "Conforming" without evidence | Case dropped without notice |
|---|---|---|---|
| Engine that trusts its logs | 87.3% | 1,836 | 1,827 |
| Engine that checks its logs | more than 99.9% | 0 | 14 |

It raised no false alarm on complete logs.

### Step 7: against rules only and against audits

The first table of this README comes from this step. The gain in accuracy is confined to two criteria; for the other 11, the
engine and the rules agree with the answer key on every case.

| F1, test weeks | Engine | Rules only | Quarterly audit | Audit of the whole quarter |
|---|---|---|---|---|
| AC-06, least privilege | 0.93 | 0.00 | 0.00 | 0.00 |
| NW-05, encryption | 0.80 | 0.67 | 0.00 | 0.22 |
| Mean over 13 criteria | 0.98 | 0.90 | 0.48 | 0.51 |

Rules alone score 0 for AC-06 because an approved entitlement breaks no rule. The strict alternative, reporting every
entitlement outside the role baseline, reaches F1 0.34.

| 463 nonconformities, 26 weeks | Reported at all | Median days | Within 7 days | Within 90 days | Violation days unnoticed |
|---|---|---|---|---|---|
| Engine | 463 | 6.0 | 100% | 100% | 2,506 of 26,614 |
| Rules only | 438 | 5.7 | 95% | 95% | 3,150 |
| Quarterly audit | 280 | 54.4 | 5% | 55% | 16,856 |
| Audit of the whole quarter | 438 | 52.4 | 5% | 87% | 16,856 |

### Step 8: findings an auditor can check

Each finding states the article, the policy clause, the rule or model with its version, every record it rests on, the
determination, the confidence and the reason for it. An example from the synthetic sample, with the summary the LLM wrote:

> **AC-07/U:SHV5792/2026-01-26**, nonconforming, confidence medium. U:SHV5792 (DBAdmin, IT) is nonconforming on privileged access:
> CORE-ADMIN, granted 2026-01-26, was approved by the asset owner and CISO only on 2026-01-27; CUSTDB-ADMIN, granted 2026-04-03,
> has no approval on record. This breaks CBUAE Art. 8.6.3 and Art. 7.4.5, and POL-AC-03. [...]
>
> | Record | Source | Date | What it shows |
> |---|---|---|---|
> | `IAM-061B0D1A` | IAM entitlement log (OCSF 3005) | 2026-01-26 | CORE-ADMIN granted to U:SHV5792 |
> | `APR-094BF66F` | approval register | 2026-01-27 | approved by asset_owner, ciso |
> | `IAM-78C768CA` | IAM entitlement log (OCSF 3005) | 2026-04-03 | CUSTDB-ADMIN granted to U:SHV5792 |
> | `none` | approval register | | no approval on record |

[The report](outputs/step8/findings_report.md) shows one finding of every criterion in full, and
[the OSCAL file](outputs/step8/oscal/assessment_results.json) holds all open findings, valid against NIST's schema.

- **Explanations are tested, not assumed.** If the traffic features that TreeSHAP names are replaced by those of an encrypted
  flow, the score must collapse. It does: after three features only 42% of the flows still look like cleartext, against 87% for
  three random ones.

  ![Score of the classifier after removing the most important features](outputs/figures/explanations.png)

  For the graph model, deleting the one connection the explanation names first changes the score by 0.36, a random one
  by 0.00. GNNExplainer, which the plan named, did worse than the plain gradient (0.04), so the findings use the gradient.
  Deleting every connection changes the score by 0.71, replacing the peer shares by 1.68: the model leans more on the shares than
  on the graph, which fits the result of [Step 4](#step-4-who-may-access-what-rq2).
- **Summaries cannot add facts.** An LLM may phrase the summary of a finding, but a program compares every name, number, date
  and word with the record and falls back to a fixed template otherwise. Of nine kinds of falsified summaries it caught more than
  99% each, except a changed date (94%: the new date may be another one in the record). For the sample the LLM wrote 26 summaries.
  25 passed; one was replaced by the template for a harmless word.
- **Determinations can be recomputed.** Rules, models, tables, texts and evidence are recorded with their fingerprints.
  `governance verify` recomputed all 132,852 determinations of the composed institution, and 25,268 of the sample, without a
  difference.
- **Changes reach the rules.** `governance impact` lists the rules that rest on a changed article, clause or table. They count as
  unapproved until a person has reviewed them.
- **Drift is watched.** No alarm in the test weeks. Traffic from the other network, where the classifier fails, raises the alarm
  on all four quantities it watches.

## What differs from the plan

| Methodology chapter | What was done | Why |
|---|---|---|
| LANL authentication data | Server logons are simulated | The owner of LANL asks for a request form, which has not been submitted. The loader for the LANL format has only been tested on files written in that format |
| Corrected CIC-IDS2017 and ISCX VPN-nonVPN | CSE-CIC-IDS2018 and UNSW-NB15 as NetFlow v3 | One format that names the application of every flow, recorded in two networks, so that the step to a new network can be tested |
| Amazon Access Samples (grants and removals) | Amazon Employee Access (approved and denied requests) | The test needs requests that a person turned down |
| Approvals are part of the access graph | Rules check approvals (AC-04, AC-07). The graph has project teams instead | A missing approval is a clear-cut case. Without the teams, access for a project cannot be judged |
| GNNExplainer explains the graph model | The gradient of the score does | GNNExplainer named connections that matter less, see [Step 8](#step-8-findings-an-auditor-can-check) |
| Two annotators and an auditor | Their workbooks are ready | The people are still to be found, see [Status](#status) |

## Errors found and fixed on the way

Each of these had changed a result. They are listed because they are easy to make in this kind of study.

| Error | Effect |
|---|---|
| Policy versions gave the answer away through clause ids and cue words | LLM F1 of 0.81 became 0.78 after new calls on cleaned versions |
| The answer key called access that conflicts with the role "justified" if it had been planted for another criterion | Methods for AC-06 were marked wrong for correct findings |
| The GNN saw that a person uses the entitlement it had to judge, and only holders can use one | It recognised that access exists, not that it is justified. PR-AUC on validation weeks rose from 0.59 to 0.77 once this was hidden |
| The NW-01 rule and key did not treat a rule for ANY service as permitting prohibited ones | Missed nonconformities |
| Leaving dates were read off monthly staff lists with an error of up to a month | Wrong deadlines for AC-02 |
| Every planted flow had an identical twin in the data | A classifier could have used it; planted flows now come from a reserve that is used once |
| A finding cited a later, duplicate grant as evidence | Noticed because an LLM summary contradicted the dates |
| XGBoost grows other trees when it gets another number of processor threads | Two rebuilds from the same data differed by up to 0.07 in the F1 of single NW-05 models. It now trains on one thread, and the test suite compares the trees |
| Planted records could be told by their ids, formats and timing (November review) | Fixed before any model result was used |

## Limits

1. **Controlled data.** See [Read these numbers with care](#read-these-numbers-with-care). Violations in a real institution
   will be messier than planted ones, and nobody labelled the data from outside the project.
2. **Who wrote what.** Rules, answer key, policy and policy versions have the same author. Agreement between them shows
   consistency, not independent confirmation.
3. **Small numbers where it matters.** The test weeks contain five asset-weeks with disguised cleartext and 30 new
   nonconformities that need a model. Differences there are uncertain, and the intervals are wide.
4. **Repeated cases.** An entity is assessed every week and its weeks are not independent. Intervals and the second McNemar
   value therefore count entities.
5. **The classifier belongs to its network.** It must be trained on local flows. It cannot judge SMB, since NetFlow does not show
   whether SMB 3 encryption is on.
6. **One LLM, one policy.** RQ1 was answered with one model on versions of one fictional policy.
7. **The fact check was tested by its author.** The kinds of falsified summaries were designed together with the check.
8. **GNNs depend on the environment.** The same seed gives the same result on one machine; other library versions round
   differently. `summary.json` of each run records the environment.

## Data and licences

| Dataset | Used for | Terms |
|---|---|---|
| [CERT Insider Threat r6.2](https://doi.org/10.1184/R1/12841247.v1) | people, roles, teams, leavers, workstation logons | ExactData licence: no copy or portion may be published. This repository contains only aggregate results |
| [NF-UNSW-NB15-v3, NF-CSE-CIC-IDS2018-v3](https://staff.itee.uq.edu.au/marius/NIDS_datasets/) | statistics and labels of flows | research use with citation |
| [Amazon Employee Access](https://www.openml.org/d/4135) | real access decisions | public competition data |

Nothing derived from single records of these datasets is in the repository: `data/` is ignored by git, and every example in
this README and in `outputs/` comes from the synthetic sample. The thesis chapters (`docs/`) and the Open Policy Agent binary
(`bin/`) are not included either.

## Layout

```
catalogue/           Step 1: regulation text, criteria, policy, build script
config/              thresholds and the model of the institution: assets, entitlements, roles, services, zones
cbuae_conformity/    Step 2  sample_data, prepare_public, compose, simulate_state, formats, entities, inject, truth, ocsf, pipeline
                     Step 3  rule_input, rules, seeded_cases, llm_client, policy_variants, policy_reader, review_app, step3
                     Step 4  access_graph, gnn, step4, amazon_eval        Step 5  flow_model, step5
                     Step 6  evidence, engine, step6                      Step 7  metrics, step7
                     Step 8  record, explain, summary, oscal, report, governance, validation, step8
rules/               reference rules in Rego, their tests, the input contract, and the basis each rule was approved on
tests/               pytest suite
outputs/             step1/ catalogue and policy, step8/ report and OSCAL findings of the sample, figures/
vendor/              OCSF 1.6.0 and OSCAL 1.1.3 schemas, nDPI protocol ids
reproduce.py         rebuilds everything
```

## Branches

`dev` holds the current work. `staging` is for versions that were run end to end, `main` for reviewed, thesis-ready versions;
both are still empty.
