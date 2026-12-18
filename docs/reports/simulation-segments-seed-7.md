# decision-gate simulation report

Seed 7; 200 decisions per day per question; 21 days of history, 14 steady, 14 drifted. Model overconfidence 2.0, reviewer accuracy 100%, 10% of auto decisions get their true outcome after 3 days, refit and refresh every 7 days. All error rates are measured against the simulation's ground truth.

## `refund.eligible@v1`

- steady: 84.9% automated, true auto error 87/2378 = 3.7% (95% CI 2.9%-4.5%), within the 10% budget
- drift from day 36: detected at the end of day 42 (7 day(s) of drifted traffic), auto tier suspended at the end of day 42
- drift, until the action: true auto error 29/822 = 3.5% (95% CI 2.4%-5.0%)
- drift, after the action: nothing automated

| phase | days | decisions | auto | verify | human | hard + novel | ECE raw | ECE calibrated | true auto error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| history | 1-21 | 4200 | 0.0% | 0.0% | 100.0% | 15.4% | 0.043 | - | - |
| steady | 22-35 | 2800 | 84.9% | 15.1% | 0.0% | 16.2% | 0.048 | 0.011 | 87/2378 = 3.7% (95% CI 2.9%-4.5%) |
| drift | 36-49 | 2800 | 29.4% | 70.6% | 0.0% | 43.8% | 0.089 | 0.028 | 29/822 = 3.5% (95% CI 2.4%-5.0%) |

| phase | `category` | decisions | auto | true auto error |
| --- | --- | ---: | ---: | --- |
| steady | apparel | 1011 | 94.9% | 27/959 = 2.8% (95% CI 1.9%-4.1%) |
| steady | digital | 283 | 0.0% | - |
| steady | electronics | 669 | 93.7% | 26/627 = 4.1% (95% CI 2.7%-6.0%) |
| steady | grocery | 283 | 94.0% | 15/266 = 5.6% (95% CI 3.2%-9.1%) |
| steady | home | 554 | 94.9% | 19/526 = 3.6% (95% CI 2.2%-5.6%) |
| drift | _other | 713 | 0.0% | - |
| drift | apparel | 720 | 46.5% | 12/335 = 3.6% (95% CI 1.9%-6.2%) |
| drift | digital | 380 | 0.0% | - |
| drift | electronics | 577 | 48.9% | 15/282 = 5.3% (95% CI 3.0%-8.6%) |
| drift | grocery | 120 | 50.0% | 1/60 = 1.7% (95% CI 0.0%-8.9%) |
| drift | home | 290 | 50.0% | 1/145 = 0.7% (95% CI 0.0%-3.8%) |

Events:

- day 21: calibrator v1 activated (isotonic, 4200 labeled decisions)
- day 21: routing refreshed: auto >= 0.6667, verify >= 0.6667
- day 28: refit rejected: isotonic held-out log loss 0.2140 does not beat active v1 (isotonic) 0.2135
- day 28: routing refreshed: auto >= 0.6667, verify >= 0.6667
- day 35: calibrator v3 activated (segmented, 4795 labeled decisions)
- day 35: routing refreshed: auto >= 0.6066, verify >= 0.6066
- day 42: calibrator v4 activated (segmented, 5458 labeled decisions)
- day 42: routing refreshed: auto >= 0.7712, verify >= 0.5000
- day 42: drift check: drift (signals: label_psi); action suspended: auto tier suspended (was 0.7712): no threshold on the window's labels: even the highest threshold 0.9660 has a 95% lower bound of 0.8977 on precision (95/100), below the target 0.9000
- day 43: drift check: drift (signals: label_psi); action already_tightened
- day 49: calibrator v5 activated (segmented, 6888 labeled decisions)
- day 49: routing refreshed: auto >= 0.7810, verify >= 0.4026

## `ticket.queue@v1`

- steady: 67.4% automated, true auto error 100/1888 = 5.3% (95% CI 4.3%-6.4%), not distinguishable from the 5% budget
- drift from day 36: detected at the end of day 39 (4 day(s) of drifted traffic), auto tier suspended at the end of day 39
- drift, until the action: true auto error 47/433 = 10.9% (95% CI 8.1%-14.2%)
- drift, after the action: nothing automated

| phase | days | decisions | auto | verify | human | hard + novel | ECE raw | ECE calibrated | true auto error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| history | 1-21 | 4200 | 0.0% | 0.0% | 100.0% | 26.6% | 0.094 | - | - |
| steady | 22-35 | 2800 | 67.4% | 32.6% | 0.0% | 26.9% | 0.102 | 0.016 | 100/1888 = 5.3% (95% CI 4.3%-6.4%) |
| drift | 36-49 | 2800 | 15.5% | 84.5% | 0.0% | 50.8% | 0.175 | 0.075 | 47/433 = 10.9% (95% CI 8.1%-14.2%) |

| phase | `channel` | decisions | auto | true auto error |
| --- | --- | ---: | ---: | --- |
| steady | chat | 996 | 68.4% | 40/681 = 5.9% (95% CI 4.2%-7.9%) |
| steady | email | 1397 | 66.7% | 42/932 = 4.5% (95% CI 3.3%-6.0%) |
| steady | phone | 407 | 67.6% | 18/275 = 6.5% (95% CI 3.9%-10.1%) |
| drift | chat | 990 | 15.6% | 15/154 = 9.7% (95% CI 5.6%-15.6%) |
| drift | email | 1362 | 15.4% | 21/210 = 10.0% (95% CI 6.3%-14.9%) |
| drift | phone | 448 | 15.4% | 11/69 = 15.9% (95% CI 8.2%-26.7%) |

Events:

- day 21: calibrator v1 activated (platt, 4200 labeled decisions)
- day 21: routing refreshed: auto >= 0.8814, verify >= 0.4053
- day 28: calibrator v2 activated (isotonic, 4546 labeled decisions)
- day 28: routing refreshed: auto >= 0.9469, verify >= 0.3333
- day 35: refit rejected: segmented held-out log loss 0.3571 does not beat active v2 (isotonic) 0.3570
- day 35: routing refreshed: auto >= 0.9469, verify >= 0.3333
- day 39: drift check: drift (signals: ece, auto_error); action suspended: auto tier suspended (was 0.9469): no threshold on the window's labels: even the highest threshold 0.9468 has a 95% lower bound of 0.8769 on precision (220/241), below the target 0.9500
- day 40: drift check: drift (signals: label_psi, ece); action already_tightened
- day 41: drift check: drift (signals: label_psi, ece); action already_tightened
- day 42: refit rejected: isotonic held-out log loss 0.4616 does not beat active v2 (isotonic) 0.4586
- day 42: routing refreshed: auto >= -, verify >= 0.3333
- day 42: drift check: drift (signals: label_psi, ece); action already_tightened
- day 43: drift check: drift (signals: label_psi, ece); action already_tightened
- day 44: drift check: drift (signals: label_psi, ece); action already_tightened
- day 45: drift check: drift (signals: label_psi, ece); action already_tightened
- day 46: drift check: drift (signals: label_psi, ece); action already_tightened
- day 47: drift check: drift (signals: label_psi, ece); action already_tightened
- day 48: drift check: drift (signals: ece); action already_tightened
- day 49: refit rejected: temperature held-out log loss 0.4531 does not beat active v2 (isotonic) 0.4414
- day 49: routing refreshed: auto >= -, verify >= 0.3333
