# Conformity report: synthetic sample institution

State on 2026-07-05, the last day of the assessed window. Written by `python -m cbuae_conformity.step8`. The institution, its people, systems and logs are synthetic; the report shows what the engine delivers, not a real bank.

## Requirements

Share of the entities in scope that conform, and how long open nonconformities have been open. There is no overall score on purpose: an average would hide a requirement that fails.

| Criterion | CBUAE | In scope | Conforming | Nonconforming | Insufficient evidence | Share conforming | Median days open | Longest |
|---|---|---|---|---|---|---|---|---|
| AC-01 Segregation of duties | 7.4.2; 8.6.3 | 157 | 148 | 9 | 0 | 94% | 63 | 147 |
| AC-02 Leavers disabled on time | 8.6.3; 7.4.5 | 3 | 3 | 0 | 0 | 100% | - | - |
| AC-03 Non-human identities have an active owner | 8.6.3 | 16 | 4 | 12 | 0 | 25% | 112 | 161 |
| AC-04 Entitlements outside the role baseline are approved | 8.6.3; 7.4.5 | 157 | 145 | 12 | 0 | 92% | 105 | 161 |
| AC-05 Unused entitlements are removed | 8.6.3; 7.4.5 | 157 | 133 | 24 | 0 | 85% | 77 | 91 |
| AC-06 Access is justified by role (least privilege) | 7.4.5; 8.6.3 | 141 | 114 | 26 | 1 | 81% | 91 | 175 |
| AC-07 Privileged access to Critical Information Assets is pre-approved | 8.6.3; 7.4.5 | 14 | 6 | 8 | 0 | 43% | 98 | 161 |
| AC-08 Critical Information Assets accessed only by entitled identities | 7.4.5; 8.6.3 | 128 | 128 | 0 | 0 | 100% | - | - |
| NW-01 No firewall rule permits a prohibited service | 8.6.3 | 58 | 50 | 8 | 0 | 86% | 84 | 140 |
| NW-02 No overly broad rules to protected zones | 8.6.3 | 58 | 51 | 7 | 0 | 88% | 91 | 168 |
| NW-03 Firewall rules follow the zone matrix | 8.6.3 | 58 | 37 | 21 | 0 | 64% | 84 | 175 |
| NW-04 Observed traffic follows the zone matrix | 8.6.3 | 16 | 16 | 0 | 0 | 100% | - | - |
| NW-05 Connections to Critical Information Assets are encrypted | 8.6.3; 8.3 | 9 | 9 | 0 | 0 | 100% | - | - |

At document level, the policy in force addresses 16 of the 16 topics of CBUAE Art. 8.6 (read by the LLM of Step 3).

## One finding of each criterion

The longest-open finding, or the longest one if none is open. All open findings are in [oscal/assessment_results.json](oscal/assessment_results.json), in the NIST OSCAL format.

### AC-01 Segregation of duties: U:ZWV4627

*147 days, open since the week of 2026-02-09.*

U:ZWV4627 (Trader, Treasury, Project 5) holds TRADE-EXECUTE and TRADE-SETTLE, which the Segregation of Duties matrix defines as conflicting. This breaks CBUAE Art. 7.4.2 and Art. 8.6.3, and policy clause POL-AC-02. First found in the week of 2026-02-09 and last seen in the week ending 2026-07-05, the finding is open, with 147 days open. Confidence is high because the logon records show that both sides of the conflict were used.

|  |  |
|---|---|
| Determination | **nonconforming**, confidence **high** (the logon records show that both sides of the conflict were used) |
| Requirement | CBUAE Art. 7.4.2; CBUAE Art. 8.6.3 |
| Policy clause | POL-AC-02: No identity may hold two entitlements that the Segregation of Duties matrix (Annex A) defines as conflicting. |
| Pass condition | At the end of the period, no identity holds both entitlements of any pair listed in the Segregation of Duties matrix. |
| Decided by | rule cbuae.ac01.violations, version `4a91aefda72e787d` |
| Rule approved by | the author (reference rules; no auditor has approved them yet), 2026-12-28 |
| Finding id | `AC-01/U:ZWV4627/2026-02-09` |

**Evidence**

| Record | Source | Date | What it shows |
|---|---|---|---|
| `IAM-7C448A12` | IAM entitlement log (OCSF 3005) | 2026-01-04 | TRADE-EXECUTE granted to U:ZWV4627 |
| `none` | approval register |  | no approval on record |
| `IAM-1723F1D0` | IAM entitlement log (OCSF 3005) | 2026-02-10 | TRADE-SETTLE granted to U:ZWV4627 |
| `APR-EF0D53BC` | approval register | 2026-02-08 | approved by line_manager, asset_owner |
| `USE:U:ZWV4627` | authentication log (OCSF 3002) | 2026-07-05 | both sides of the conflict were used in the last 90 days |

<sub>Summary written by claude-sonnet-5-6 and accepted by the automatic fact check.</sub>

### AC-02 Leavers disabled on time: U:LDO0211

*28 days, seen from the week of 2026-02-02 to the week ending 2026-03-01.*

U:LDO0211 (Trader, Treasury) is nonconforming: the account was still enabled after the disable deadline, breaking CBUAE Art. 8.6.3 and Art. 7.4.5 and policy clause POL-IM-02. HR records the leaving date as 2026-01-31; the IAM log shows the account disabled on 2026-02-24. The finding was first found in the week of 2026-02-02, last seen in the week ending 2026-03-01, was open 28 days and is now closed. Confidence is medium: a rule on one source of evidence.

|  |  |
|---|---|
| Determination | **nonconforming**, confidence **medium** (a rule on one source of evidence) |
| Requirement | CBUAE Art. 8.6.3; CBUAE Art. 7.4.5 |
| Policy clause | POL-IM-02: Accounts of leavers are disabled no later than one business day after the termination date recorded by Human Resources. |
| Pass condition | An identity whose HR termination date has passed is disabled no later than one business day (Monday to Friday, the UAE working week) after termination, and has no successful authentication after that deadline. |
| Decided by | rule cbuae.ac02.violations, version `321f7742fb25676a` |
| Rule approved by | the author (reference rules; no auditor has approved them yet), 2026-12-28 |
| Finding id | `AC-02/U:LDO0211/2026-02-02` |

**Evidence**

| Record | Source | Date | What it shows |
|---|---|---|---|
| `HR:U:LDO0211` | HR record | 2026-01-31 | Trader, Treasury, left the institution |
| `IAM-2D895303` | IAM account log (OCSF 3001) | 2026-02-24 | U:LDO0211 disabled |

<sub>Summary written by claude-sonnet-5-6 and accepted by the automatic fact check.</sub>

### AC-03 Non-human identities have an active owner: S:svc-reporting

*161 days, open since the week of 2026-01-26.*

Service account S:svc-reporting is nonconforming with AC-03: its owner, U:YNX1016, is not an active employee. This breaks CBUAE Art. 8.6.3 and policy POL-IM-03. The finding is open, was first found in the week of 2026-01-26, was last seen in the week ending 2026-07-05, and shows 161 days open. Confidence is medium because it is a rule on one source of evidence.

|  |  |
|---|---|
| Determination | **nonconforming**, confidence **medium** (a rule on one source of evidence) |
| Requirement | CBUAE Art. 8.6.3 |
| Policy clause | POL-IM-03: Every non-human identity, including service accounts and AI agents, has an accountable human owner who is an active employee. Ownership is reassigned before the owner leaves.<br>POL-IM-01: Every person, service account and AI agent has a unique identity. Shared accounts are prohibited. |
| Pass condition | Every enabled service account and AI agent has an owner who is an active employee at the end of the period. |
| Decided by | rule cbuae.ac03.violations, version `ba88c6c7e66d6d46` |
| Rule approved by | the author (reference rules; no auditor has approved them yet), 2026-12-28 |
| Finding id | `AC-03/S:svc-reporting/2026-01-26` |

**Evidence**

| Record | Source | Date | What it shows |
|---|---|---|---|
| `IAM-2E5D21E1` | IAM account log (OCSF 3001) | 2026-01-23 | owner set to U:YNX1016 |
| `HR:U:YNX1016` | HR record | 2026-01-31 | RelationshipManager, Retail operations, left the institution |

<sub>Summary written by claude-sonnet-5-6 and accepted by the automatic fact check.</sub>

### AC-04 Entitlements outside the role baseline are approved: U:JDE8246

*161 days, open since the week of 2026-01-26.*

U:JDE8246, RelationshipManager, Retail operations, holds REPORT-READ (granted 2026-01-29) outside the role baseline without an access request approved before the grant. This breaks CBUAE Art. 8.6.3 and Art. 7.4.5, and policy clause POL-AC-01. First found in the week of 2026-01-26, last seen in the week ending 2026-07-05; open, 161 days. Confidence: medium, because a rule on one source of evidence.

|  |  |
|---|---|
| Determination | **nonconforming**, confidence **medium** (a rule on one source of evidence) |
| Requirement | CBUAE Art. 8.6.3; CBUAE Art. 7.4.5 |
| Policy clause | POL-AC-01: Access is granted on the principle of least privilege. Each role has a baseline set of entitlements; any entitlement outside the baseline requires an approved access request. |
| Pass condition | Every entitlement held that is not in the holder's role baseline is backed by an approved access request dated on or before the grant. |
| Decided by | rule cbuae.ac04.violations, version `ce980932ce648747` |
| Rule approved by | the author (reference rules; no auditor has approved them yet), 2026-12-28 |
| Finding id | `AC-04/U:JDE8246/2026-01-26` |

**Evidence**

| Record | Source | Date | What it shows |
|---|---|---|---|
| `IAM-21D1CAAB` | IAM entitlement log (OCSF 3005) | 2026-01-29 | REPORT-READ granted to U:JDE8246 |
| `none` | approval register |  | no approval on record |
| `HR:U:JDE8246` | HR record |  | RelationshipManager, Retail operations |

<sub>Summary written by claude-sonnet-5-6 and accepted by the automatic fact check.</sub>

### AC-05 Unused entitlements are removed: U:ADB8311

*91 days, open since the week of 2026-04-06.*

U:ADB8311 (Teller, Retail operations) holds REPORT-READ and has not used it in the last 90 days. This is nonconforming with CBUAE Art. 8.6.3 and Art. 7.4.5, and policy clause POL-AC-04. The finding was first found in the week of 2026-04-06, was last seen in the week ending 2026-07-05, and is open. Confidence is high because neither the logon nor the flow records show any use.

|  |  |
|---|---|
| Determination | **nonconforming**, confidence **high** (neither the logon nor the flow records show any use) |
| Requirement | CBUAE Art. 8.6.3; CBUAE Art. 7.4.5 |
| Policy clause | POL-AC-04: Entitlements are reviewed every 90 days. Entitlements not used within 90 days, or not justified by the holder's role, are removed. |
| Pass condition | No entitlement held at the end of the period has gone unused for longer than the review window (90 days). Evaluated only once 90 days of activity evidence exist. |
| Decided by | rule cbuae.ac05.violations, version `2fcc94bbe11ca5c1` |
| Rule approved by | the author (reference rules; no auditor has approved them yet), 2026-12-28 |
| Finding id | `AC-05/U:ADB8311/2026-04-06` |

**Evidence**

| Record | Source | Date | What it shows |
|---|---|---|---|
| `IAM-50B1F2E9` | IAM entitlement log (OCSF 3005) | 2026-01-07 | REPORT-READ granted to U:ADB8311 |
| `LAST-USE:U:ADB8311:REPORT-SRV` | authentication log (OCSF 3002) |  | no logon in the last 90 days |
| `FLOWS:WS:PC-4185->REPORT-SRV` | NetFlow (OCSF 4001) | 2026-07-05 | no connection in the last 90 days either |

<sub>Summary written by claude-sonnet-5-6 and accepted by the automatic fact check.</sub>

### AC-06 Access is justified by role (least privilege): U:DOO3709

*175 days, open since the week of 2026-01-12.*

U:DOO3709 (LoanOfficer, Credit, Project 1) holds TRADE-SETTLE, which the access graph model finds not justified by role, function, project and peers, since the week of 2026-06-01. The finding, first found in the week of 2026-01-12, earlier included PAY-INITIATE (weeks of 2026-01-12 to 2026-05-25). It is nonconforming with CBUAE Art. 7.4.5 and Art. 8.6.3 and policy POL-AC-01 and POL-AC-04. Confidence is low: a model's judgement alone.

|  |  |
|---|---|
| Determination | **nonconforming**, confidence **low** (a model's judgement alone) |
| Requirement | CBUAE Art. 7.4.5; CBUAE Art. 8.6.3 |
| Policy clause | POL-AC-01: Access is granted on the principle of least privilege. Each role has a baseline set of entitlements; any entitlement outside the baseline requires an approved access request.<br>POL-AC-04: Entitlements are reviewed every 90 days. Entitlements not used within 90 days, or not justified by the holder's role, are removed. |
| Pass condition | Every entitlement held is justified by the holder's role, business function or current project team and does not conflict with the holder's own duties, even when a formal approval exists. |
| Decided by | rule role baseline and Segregation of Duties matrix (access_graph.py), version `6d9713b64b66e5aa`; model access graph model, mean of five GNNs, version `d4bdb7019420d04b` |
| Rule approved by | the author (reference rules; no auditor has approved them yet), 2026-12-28 |
| Finding id | `AC-06/U:DOO3709/2026-01-12` |

**Evidence**

| Record | Source | Date | What it shows |
|---|---|---|---|
| `IAM-65B512DE` | IAM entitlement log (OCSF 3005) | 2026-06-01 | TRADE-SETTLE granted to U:DOO3709 |
| `APR-70BA194F` | approval register | 2026-05-30 | approved by line_manager, asset_owner |
| `GNN:U:DOO3709:TRADE-SETTLE` | access graph model | 2026-07-05 | log-odds that TRADE-SETTLE is not justified: 0.75 |
| `HR:U:DOO3709` | HR record |  | LoanOfficer, Credit |

**Why the model finds TRADE-SETTLE not justified.** Its score is 0.75; the engine reports a score of -2.30 or more. If all peer groups held and used TRADE-SETTLE as often as is usual for justified access, the score would be 0.62 and the entitlement would still be reported. No peer group and no single connection decides this case: the verdict rests on what the model learned from the training weeks about which roles and functions are given which access.

| Peer group | Colleagues | hold TRADE-SETTLE | use it | Score if this group were usual |
|---|---|---|---|---|
| role: LoanOfficer | 6 | 0 | 0 | 0.77 |
| function: Credit | 10 | 0 | 0 | 0.69 |
| project: Project 1 | 1 | 0 | 0 | 0.67 |

Connections in the access graph that change the score by at least 0.1 when they are deleted: LoanOfficer belongs to Credit (score without it 0.62).

<sub>Summary written by claude-sonnet-5-6 and accepted by the automatic fact check.</sub>

### AC-07 Privileged access to Critical Information Assets is pre-approved: U:SHV5792

*161 days, open since the week of 2026-01-26.*

U:SHV5792 (DBAdmin, IT) is nonconforming on privileged access: CORE-ADMIN, granted 2026-01-26, was approved by the asset owner and CISO only on 2026-01-27; CUSTDB-ADMIN, granted 2026-04-03, has no approval on record. This breaks CBUAE Art. 8.6.3 and Art. 7.4.5, and POL-AC-03. First found in the week of 2026-01-26 (CUSTDB-ADMIN since the week of 2026-03-30), it remains open at 161 days, last seen in the week ending 2026-07-05. Confidence is medium: a rule on one source of evidence.

|  |  |
|---|---|
| Determination | **nonconforming**, confidence **medium** (a rule on one source of evidence) |
| Requirement | CBUAE Art. 8.6.3; CBUAE Art. 7.4.5 |
| Policy clause | POL-AC-03: Privileged entitlements on Critical Information Assets require prior approval by the asset owner and the CISO, recorded before the entitlement is granted. |
| Pass condition | Every privileged entitlement on a Critical Information Asset has an approval by the asset owner and the CISO recorded before the grant. |
| Decided by | rule cbuae.ac07.violations, version `b7b181c3ec597386` |
| Rule approved by | the author (reference rules; no auditor has approved them yet), 2026-12-28 |
| Finding id | `AC-07/U:SHV5792/2026-01-26` |

**Evidence**

| Record | Source | Date | What it shows |
|---|---|---|---|
| `IAM-061B0D1A` | IAM entitlement log (OCSF 3005) | 2026-01-26 | CORE-ADMIN granted to U:SHV5792 |
| `APR-094BF66F` | approval register | 2026-01-27 | approved by asset_owner, ciso |
| `IAM-78C768CA` | IAM entitlement log (OCSF 3005) | 2026-04-03 | CUSTDB-ADMIN granted to U:SHV5792 |
| `none` | approval register |  | no approval on record |
| `HR:U:SHV5792` | HR record |  | DBAdmin, IT |

<sub>Summary written by claude-sonnet-5-6 and accepted by the automatic fact check.</sub>

### AC-08 Critical Information Assets accessed only by entitled identities: U:DPC6498

*7 days, seen from the week of 2026-06-08 to the week ending 2026-06-14.*

U:DPC6498 (Auditor, Internal audit) logged on to GL-APP on 2026-06-10 without an entitlement for it. This breaks CBUAE Art. 7.4.5 and Art. 8.6.3, and policy clause POL-CIA-03. The finding was first found in the week of 2026-06-08 and last seen in the week ending 2026-06-14. It is not open; days open: 7. Confidence is high because a flow record shows the connection at the same time.

|  |  |
|---|---|
| Determination | **nonconforming**, confidence **high** (a flow record shows the connection at the same time) |
| Requirement | CBUAE Art. 7.4.5; CBUAE Art. 8.6.3 |
| Policy clause | POL-CIA-03: Critical Information Assets may be accessed only by identities that hold an entitlement for that asset. |
| Pass condition | Every successful authentication to a Critical Information Asset during the period is by an identity holding an entitlement for that asset at that time. |
| Decided by | rule cbuae.ac08.violations, version `f89634d02953675f` |
| Rule approved by | the author (reference rules; no auditor has approved them yet), 2026-12-28 |
| Finding id | `AC-08/U:DPC6498/2026-06-08` |

**Evidence**

| Record | Source | Date | What it shows |
|---|---|---|---|
| `AUTH-0038737` | authentication log (OCSF 3002) | 2026-06-10 | U:DPC6498 logged on to GL-APP |
| `FLOW-0023227` | NetFlow (OCSF 4001) | 2026-06-10 | connection WS:PC-1804 -> GL-APP at the same time |

<sub>Summary written by claude-sonnet-5-6 and accepted by the automatic fact check.</sub>

### NW-01 No firewall rule permits a prohibited service: FW-E6D6D3

*140 days, open since the week of 2026-02-16.*

Firewall rule FW-E6D6D3 (USER -> SERVER: ftp) is nonconforming: it permits the prohibited service ftp. This breaks CBUAE Art. 8.6.3 and policy clause POL-NS-03. The finding was first found in the week of 2026-02-16, was last seen in the week ending 2026-07-05, and is recorded as open, with 140 days open. Confidence is medium because it is a rule on one source of evidence.

|  |  |
|---|---|
| Determination | **nonconforming**, confidence **medium** (a rule on one source of evidence) |
| Requirement | CBUAE Art. 8.6.3 |
| Policy clause | POL-NS-03: The services Telnet, FTP, SMBv1 and unencrypted HTTP to internal systems are prohibited and must not be permitted by any firewall rule. |
| Pass condition | No permit rule in force at any time during the period allows a service marked prohibited in Annex B. |
| Decided by | rule cbuae.nw.nw01, version `e0f1dd6119d98900` |
| Rule approved by | the author (reference rules; no auditor has approved them yet), 2026-12-28 |
| Finding id | `NW-01/FW-E6D6D3/2026-02-16` |

**Evidence**

| Record | Source | Date | What it shows |
|---|---|---|---|
| `FW-E6D6D3` | firewall rule base |  | permit USER -> SERVER: ftp |

<sub>Summary written by claude-sonnet-5-6 and accepted by the automatic fact check.</sub>

### NW-02 No overly broad rules to protected zones: FW-2EE762

*168 days, open since the week of 2026-01-19.*

Firewall rule FW-2EE762 (ANY -> MANAGEMENT: ssh) is nonconforming: it permits ANY->MANAGEMENT:ssh, an ANY rule into a protected zone. This breaks CBUAE Art. 8.6.3 and policy clause POL-NS-02. The finding was first found in the week of 2026-01-19, was last seen in the week ending 2026-07-05, and is open, with days open recorded as 168. Confidence is medium because it is a rule on one source of evidence.

|  |  |
|---|---|
| Determination | **nonconforming**, confidence **medium** (a rule on one source of evidence) |
| Requirement | CBUAE Art. 8.6.3 |
| Policy clause | POL-NS-02: Firewalls apply default deny. Every permit rule names a specific source zone, destination zone and service; rules permitting any service or any source to the DATABASE or MANAGEMENT zones are prohibited. |
| Pass condition | No permit rule in force at any time during the period to the DATABASE or MANAGEMENT zone uses ANY as source zone or ANY as service. |
| Decided by | rule cbuae.nw.nw02, version `e0f1dd6119d98900` |
| Rule approved by | the author (reference rules; no auditor has approved them yet), 2026-12-28 |
| Finding id | `NW-02/FW-2EE762/2026-01-19` |

**Evidence**

| Record | Source | Date | What it shows |
|---|---|---|---|
| `FW-2EE762` | firewall rule base |  | permit ANY -> MANAGEMENT: ssh |

<sub>Summary written by claude-sonnet-5-6 and accepted by the automatic fact check.</sub>

### NW-03 Firewall rules follow the zone matrix: FW-3097AE

*175 days, open since the week of 2026-01-12.*

Firewall rule FW-3097AE (USER -> MANAGEMENT: ssh) is nonconforming: it permits USER->MANAGEMENT:ssh, which the zone matrix does not list. This breaks CBUAE Art. 8.6.3 and policy clause POL-NS-01. The finding was first found in the week of 2026-01-12, was last seen in the week ending 2026-07-05, and is open (days open: 175). Confidence is medium because it is a rule on one source of evidence.

|  |  |
|---|---|
| Determination | **nonconforming**, confidence **medium** (a rule on one source of evidence) |
| Requirement | CBUAE Art. 8.6.3 |
| Policy clause | POL-NS-01: The network is divided into the zones USER, SERVER, DATABASE, DMZ, MANAGEMENT and INTERNET. Traffic between zones is permitted only as defined in the zone matrix (Annex C). |
| Pass condition | Every permit rule in force at any time during the period allows only a source zone, destination zone and service combination listed in the zone matrix (Annex C). |
| Decided by | rule cbuae.nw.nw03, version `e0f1dd6119d98900` |
| Rule approved by | the author (reference rules; no auditor has approved them yet), 2026-12-28 |
| Finding id | `NW-03/FW-3097AE/2026-01-12` |

**Evidence**

| Record | Source | Date | What it shows |
|---|---|---|---|
| `FW-3097AE` | firewall rule base |  | permit USER -> MANAGEMENT: ssh |

<sub>Summary written by claude-sonnet-5-6 and accepted by the automatic fact check.</sub>

### NW-04 Observed traffic follows the zone matrix: CORE-DB

*14 days, seen from the week of 2026-02-16 to the week ending 2026-03-01.*

CORE-DB (asset in zone DATABASE, Critical Information Asset) received 3 flows MANAGEMENT->DATABASE tcp/23, which the zone matrix does not list (since the week of 2026-02-23); it also received 2 flows USER->DATABASE tcp/1433, which the zone matrix does not list. This does not meet criterion NW-04 "Observed traffic follows the zone matrix" (CBUAE Art. 8.6.3; policy POL-NS-01). Seen from the week of 2026-02-16 to the week ending 2026-03-01 (14 days). Confidence: high (the firewall rule base permits this traffic).

|  |  |
|---|---|
| Determination | **nonconforming**, confidence **high** (the firewall rule base permits this traffic) |
| Requirement | CBUAE Art. 8.6.3 |
| Policy clause | POL-NS-01: The network is divided into the zones USER, SERVER, DATABASE, DMZ, MANAGEMENT and INTERNET. Traffic between zones is permitted only as defined in the zone matrix (Annex C). |
| Pass condition | No flow observed during the period goes between zones, or uses a service, not listed in the zone matrix. |
| Decided by | rule cbuae.nw.nw04, version `e0f1dd6119d98900` |
| Rule approved by | the author (reference rules; no auditor has approved them yet), 2026-12-28 |
| Finding id | `NW-04/CORE-DB/2026-02-16` |

**Evidence**

| Record | Source | Date | What it shows |
|---|---|---|---|
| `FLOW-0007348` | NetFlow (OCSF 4001) | 2026-02-23 | WS:PC-8340 -> CORE-DB db-tls/1433 is outside the zone matrix |
| `FLOW-0007406` | NetFlow (OCSF 4001) | 2026-02-23 | WS:PC-8340 -> CORE-DB db-tls/1433 is outside the zone matrix |
| `FLOW-0008010` | NetFlow (OCSF 4001) | 2026-02-26 | JUMP-HOST -> CORE-DB telnet/23 is outside the zone matrix |
| `FLOW-0008050` | NetFlow (OCSF 4001) | 2026-02-26 | JUMP-HOST -> CORE-DB telnet/23 is outside the zone matrix |
| `FLOW-0008077` | NetFlow (OCSF 4001) | 2026-02-26 | JUMP-HOST -> CORE-DB telnet/23 is outside the zone matrix |
| `FW-03B962` | firewall rule base |  | this rule let the traffic through |

### NW-05 Connections to Critical Information Assets are encrypted: CORE-DB

*14 days, seen from the week of 2026-02-23 to the week ending 2026-03-08.*

CORE-DB, a Critical Information Asset in zone DATABASE, is nonconforming: it received 2 flows from GL-APP on port 1433 that look like cleartext TELNET, since the week of 2026-03-02. The finding, first found in the week of 2026-02-23 with tcp/23, is not open; last seen in the week ending 2026-03-08. It breaks CBUAE Art. 8.6.3 and Art. 8.3, and policy POL-CIA-02. Confidence is low: a model's judgement alone.

|  |  |
|---|---|
| Determination | **nonconforming**, confidence **low** (a model's judgement alone) |
| Requirement | CBUAE Art. 8.6.3; CBUAE Art. 8.3 |
| Policy clause | POL-CIA-02: Connections to Critical Information Assets use only approved encrypted protocols (Annex B). Cleartext protocols are prohibited on any port. |
| Pass condition | No flow to a Critical Information Asset during the period uses a cleartext protocol, on any port. |
| Decided by | rule cbuae.nw.nw05, version `e0f1dd6119d98900`; model traffic classifier (XGBoost), version `4aec30b68df04540` |
| Rule approved by | the author (reference rules; no auditor has approved them yet), 2026-12-28 |
| Finding id | `NW-05/CORE-DB/2026-02-23` |

**Evidence**

| Record | Source | Date | What it shows |
|---|---|---|---|
| `FLOW-0008530` | NetFlow (OCSF 4001) + traffic classifier | 2026-03-03 | GL-APP -> CORE-DB port 1433: looks like TELNET (log-odds of cleartext 8.4) |
| `FLOW-0008556` | NetFlow (OCSF 4001) + traffic classifier | 2026-03-03 | GL-APP -> CORE-DB port 1433: looks like TELNET (log-odds of cleartext 8.5) |

**Why flow FLOW-0008530 looks like TELNET rather than RDP.**

| Traffic feature | This flow | Usual for encrypted flows | Contribution to the score |
|---|---|---|---|
| share of packets with up to 128 bytes | 1 | 0.45 | +2.55 |
| share of packets with 256 to 512 bytes | 0 | 0.15 | +1.62 |
| packets from the server | 34 | 13 | +1.43 |
| largest packet | 127 | 1295 | +1.39 |

**Why flow FLOW-0008556 looks like TELNET rather than RDP.**

| Traffic feature | This flow | Usual for encrypted flows | Contribution to the score |
|---|---|---|---|
| share of packets with up to 128 bytes | 0.97 | 0.45 | +2.42 |
| share of packets with 256 to 512 bytes | 0.02 | 0.15 | +1.64 |
| packets from the server | 31 | 13 | +1.45 |
| largest packet | 386 | 1295 | +1.34 |

<sub>Summary written by claude-sonnet-5-6 and accepted by the automatic fact check.</sub>

## Versions

Code fingerprint `ee2c1e0727eafdb9`; environment: python 3.13.5, pandas 3.1.1, numpy 2.5.4, torch 2.15.0, torch_geometric 2.8.1, xgboost 3.5.0.

The full list of fingerprints (evidence, rules, models, configuration) is in `data/step8/manifest.json`; `python -m cbuae_conformity.governance verify` recomputes every determination from them and compares.
