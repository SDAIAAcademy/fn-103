# FN-103 · answer key for the trainer

Everything below comes from the solution runs in full mode with the committed data (seed 103; simulations
seeded with 103 unless stated). Timings and the last digits of floating-point errors differ between
machines; everything else should match.

## Planted problems

| Planted in | What | Found in |
|---|---|---|
| `pumps.csv` | Raw units make every pump look alike: raw cosines run from 0.787 to 1.000, scaled ones from -0.936 to 0.998 | Lab 1.1, step 5 |
| `pumps.csv` | P22, a worn high-pressure pump: 41 thousand running hours, vibration 7.1 mm/s, bearing 88 °C | Lab 1.1 stretch (P22 and P28: cosine 0.804, distance 4.52); lab 2.3, step 5 |
| `vibration_xy.csv` | The two-axis sensor on P17 is mounted 30 degrees anticlockwise | Lab 1.2, step 4 (spread 2.58 and 1.60 with covariance 3.39 becomes 2.93 and 0.82 with -0.09); the stretch finds 29 degrees |
| `hourly.csv` | Two computed tags among ten: `dp_bar = discharge_bar - suction_bar` and `power_kw = 9.374 × current_a` | Lab 1.4: rank 8; five tags with no leftover; two relations |
| `daily.csv` | Energy was generated as 14 + 0.35 × flow² plus noise, so a line leaves bent residuals | Lab 2.1, step 4 (thirds +0.76, -1.59, +0.83); labs 3.1 to 3.3 fit the curve |
| `daily.csv` | Two flow meters with correlation 0.99992 | Lab 2.2 (coefficients -14.46 and 21.16, then 10.35 and -3.17); lab 3.4 |
| `notes_embeddings.npz` | Nothing planted: real embeddings. The translation pairs have a mean cosine of 0.68 (0.45 to 0.89); query Q4 ranks a conductivity note above the seal note | Lab 2.4, steps 4 and 5 |
| `alarm_rates.json`, `alarm_log.csv` | An alarm that is right one time in five: 0.1935 by Bayes rule; 154 of 749 alarms in the log | Lab 4.1 |
| `failures_daily.csv` | Binomial(40, 0.02) counts: mean 0.822, variance 0.842 | Lab 4.2 |
| `pressure_noise.csv` | Normal noise, standard deviation 0.12 bar | Lab 4.2, step 4 (69.1% and 95.2% within 1 and 2 standard deviations) |

## The six hand problems of Day 1 (evidence of the first outcome)

| | Problem | Answer |
|---|---|---|
| H1 | A·B and A·C for A = (2, 2, 1), B = (4, 4, 2), C = (2, -1, 2) | 18 and 4 |
| H2 | Norms and cosines | 3, 6, 3; cosines 1, 0.444, 0.444 |
| H3 | S v and R v for v = (3, 4) | (6, 2) and (-4, 3); the norm of R v is 5 |
| H4 | M = R S and M v | [[0, -0.5], [2, 0]] and (-2, 6); shapes a to e: (40, 8), (40,), (8, 8), (240, 2), error |
| H5 | Operations of (2, 3) @ (3, 2); 100 by 100; two broadcast shapes | 12 multiplications, 8 additions; 1,000,000; (4, 3) and error |
| H6 | Rank of T | 2; row 2 is twice row 1; column 3 is column 1 plus 1 times column 2 |

## Hand answers of the other labs

| Lab | Answers |
|---|---|
| 2.1 | Σq 36, Σq² 344, ΣE 177, ΣqE 1718; slope 6.25, intercept -12; residuals 1.5, -2, -0.5, 1; both sums 0 |
| 2.2 | (1, 1), then (0, 2); the sum stays 2 |
| 2.3 | Variance 3.333, covariance 2; eigenvalues 5.333 and 1.333; share 0.8 |
| 2.4 | Cosines 0.6, 0.8, 0; n2 ranks first |
| 3.1 | E'(3) = 9; forward differences 10.5 and 9.15 |
| 3.2 | u 9, v 13.5, p 15.5, r -4.5, L 20.25; dL/dr -9, dL/dp -9, dL/da -9, dL/db -81 |
| 3.3 | 0.6 and 1.08; 3 and 3; 6.6 and -1.32 |
| 3.4 | w = 3 / (1 + λ): 2 and 1; the fit part at λ = 2 is 4 |
| 4.1 | 100 faults, 95 true alarms, 396 false alarms, 491 alarms, 0.193 |
| 4.2 | Both trip, if independent: 0.01 (4 days), in the log 0.04; P(P08 given P07) 0.40. 0.449, 0.359, 0.144; 0.729 and 0.271 |
| 4.3 | 5.2, 41.6, 14.56, 124.8 |
| 4.4 | 0.693, 0.105, 2.303, mean 1.034; 0.665 and 0.506 |

## Expected numbers of the code steps

| Lab | Numbers |
|---|---|
| 1.1 | Nearest pump is of the same kind for all 40 pumps; P22 is most like P17 (0.836) |
| 1.3 | Loop against array at n = 40, 80, 160: ratios in the tens to hundreds (one run: 58, 410, 330) |
| 2.1 | energy ≈ -19.04 + 6.954 × flow; residual standard deviation 2.15; with a squared column 1.21 |
| 2.2 | Swing +24.81 and -24.33, sum +0.48; predictions 50.13 and 50.64; condition numbers 156.6 and 24,530 |
| 2.3 | Shares 0.724, 0.166, 0.079; P22 at (5.22, 3.53); intake and transfer separate on component 3 |
| 2.4 | Wanted topic in the top three for 6 of 6 queries, first for 5 of 6 |
| 3.1 | Forward errors 3.5e-2, 3.5e-4, 3.5e-6, 5.8e-7, 4.4e-4; partials at (10, 0.30): -18.22 and -2,083.17 |
| 3.3 | Losses at steps 0, 10, 59: 2,760 / 2,258 / 844 at 0.005; 2,760 / 1.468 / 1.468 at 0.3; 2,760 / 18,560 / 2.1e8 at 1.05; fitted 13.77 + 0.3513 × flow² |
| 3.4 | λ = 0, 0.01, 0.1, 1: meter A -12.58, 7.22, 7.05, 4.95; fit error 2.119, 2.135, 2.248, 5.388; stretch ends at -1.301 and 1.131 |
| 4.1 | One million pump-days: 48,965 alarms, 9,547 real, 0.1950 ± 0.0018; P(fault given no alarm) 0.00053 |
| 4.2 | At least one failure a day: observed 0.556, 1 - (1 - p)^40 = 0.564, adding the chances 0.822. Gap to the observed shares: Poisson 0.032, binomial 0.039, normal 0.262; simulated years 0.395 to 0.493 |
| 4.3 | 128.10 ± 2.82, 124.86 ± 0.96, 124.49 ± 0.32; error ratio 8.9 |
| 4.4 | Cross-entropy: careful 0.544, hedged 1.386, confident 1.746; "blue" drawn 0 and 12 times; stretch T = 1.090 |

## The capstone: the second plant (seed of the data 2103 and 2104)

A participant's seed changes the simulated numbers of part 3, not the others.

| Part | Reference |
|---|---|
| 1 | Shares 0.632 and 0.245, together 0.877. Component 1: pressure, power and speed against flow and current, separating the 14 high-pressure pumps. Component 2: vibration 0.59, running hours 0.60, bearing temperature 0.43. The pump apart is **P07**, an intake pump at (0.10, 6.61): 41 thousand hours, 7.1 mm/s, 88 °C |
| 2 | energy ≈ 9.19 + 0.4177 × flow², the same from the normal equations. Losses at steps 0, 10, 59: 3,415 / 2,794 / 1,045 at rate 0.005; 3,415 / 1.936 / 1.936 at 0.3; rising at 1.05. Slope 5.85 MWh at a flow of 7 and 10.86 at 13 |
| 3 | Rates 0.90, 0.06, 0.02. Of 10,000 pump-days: 200 faults, 180 true alarms, 588 false alarms. Bayes rule 0.2344. With seed 2027: 0.2245 ± 0.0154 at 10,000 pump-days, 0.2318 ± 0.0048 at 100,000, 0.2330 ± 0.0015 at one million |

For the oral rework, change one number and ask for the step again on paper: a different day and starting
point for the backward pass; a fault rate of 5% for the alarm; four other points for the covariance.

## Follow-up problem set

`FN103_PROBLEM_SET=problem_set_solution uv run pytest followup -q` passes twelve tests with
`solutions/problem_set_solution.py`.
