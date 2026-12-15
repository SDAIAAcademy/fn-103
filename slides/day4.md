---
course: "Mathematics for Machine Learning: Vectors, Gradients and Probability"
code: "FN-103"
version: "2027.3.0"
deck: "day4"
day: 4
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/fn-103/slides/day4.html"
---

# Mathematics for Machine Learning: Vectors, Gradients and Probability

## Day 4: Probability and simulation

Counting what can happen, and simulating it with a seed when the counting gets hard

#### [day4#title] Probability and simulation

*SDAIA Academy · Mathematics for Machine Learning: Vectors, Gradients and Probability*

Day 4: Counting what can happen, and simulating it with a seed when the counting gets hard

Data & AI Foundations Track · 4 teaching days + capstone day · 4 sessions · 4 labs · FN-103

#### [day4#agenda] Probability and simulation

*Today*

- **Session 1 · Conditional probability and base rates**: What an alarm tells you depends on how rare the fault is: conditional probability and Bayes rule
- **Session 2 · Independence and distributions**: When probabilities multiply, "at least one" as one minus "none", and four distributions: binomial, Poisson, normal and categorical
- **Session 3 · Expectation and Monte Carlo error**: The expected value of a quantity, an estimate of it by simulation, and how wrong that estimate can be
- **Session 4 · Probability inside models**: Where probability sits inside a model: the loss that training lowers and the draw that generates a token

#### [day4#review-day3] What does the loss curve say?

*Review of Day 3*

**Question:** A gradient descent run prints the loss every ten steps: 2,760, then 18,560, then 1.2 million. What do you change first?

- A. The learning rate: make it smaller
- B. The number of steps: run longer
- C. The penalty: add one
- D. The starting point: begin elsewhere

### Session 1: Conditional probability and base rates

#### [day4#s1] Conditional probability and base rates

*Session 1*

- Compute the probability that an alarm means a fault by counting and by Bayes rule
- Confirm the result with a seeded simulation and its error
- State in plain words what the alarm can and cannot support

Course map: Day 4 of 4, session 1 of 4

#### [day4#the-alarm] A vibration alarm, described by three rates

*The supplier's data sheet*

- **95%** detection rate: on a day with a fault, the alarm goes off
- **4%** false-alarm rate: on a healthy day, it goes off anyway
- **1%** fault rate: a pump has a fault on one day in a hundred

The alarm on pump P22 has just gone off. How likely is a real fault?

#### [day4#two-questions] The data sheet answers one question; the manager asks the other

*Which way round*

- **P(alarm | fault) = 95%.** Given a fault, how often is there an alarm? Measured on pumps known to be faulty.
- **P(fault | alarm) = ?** Given an alarm, how often is there a fault? What the manager needs before sending a crew.

- The bar reads "given": a conditional probability is a share within a group.
- The two groups differ: all faulty pump-days, or all pump-days with an alarm.

#### [day4#count-ten-thousand] Count 10,000 pump-days into four boxes

*By hand*

|  | alarm | no alarm | total |
| --- | --- | --- | --- |
| fault | 95 | 5 | 100 |
| healthy | 396 | 9,504 | 9,900 |
| total | 491 | 9,509 | 10,000 |

- **95 of 491** alarms that come with a fault
- **19.3%** P(fault | alarm)

#### [day4#bayes-rule] Bayes rule divides the true alarms by all alarms

*The count as a formula*

```python
def bayes(detection, false_alarm, fault_rate):
    hit = detection * fault_rate                        # 0.0095
    return hit / (hit + false_alarm * (1 - fault_rate)) # 0.0095 / 0.0491
```

- Top: pump-days with a fault **and** an alarm. Bottom: all pump-days with an alarm.
- Result: **0.1935**. The same division as 95 by 491.

#### [day4#base-rate] What does the same alarm mean where faults are more common?

*What moves the answer*

| Item | Value |
| --- | --- |
| fault rate 1% | 19.3% |
| fault rate 2% | 32.6% |
| fault rate 10% | 72.5% |

P(fault | alarm) at detection 95%, false alarms 4%. The fault rate before any alarm is the base rate; ignoring it is base-rate neglect.

#### [day4#simulate-with-seed] Does a simulation agree with the hand calculation?

*Checking by simulation*

- A seed fixes the random numbers: the run can be repeated exactly.
- Each estimate has a standard error: how far it typically lands from the truth.

| Source | alarms | with a fault | P(fault \| alarm) | standard error |
| --- | --- | --- | --- | --- |
| Bayes rule |  |  | 0.1935 | exact |
| simulation, one million pump-days | 48,965 | 9,547 | 0.1950 | 0.0018 |
| the plant's log, one year | 749 | 154 | 0.2056 | 0.0148 |

The simulation is 0.8 standard errors from the exact value: agreement.

#### [day4#what-alarm-supports] Say what the alarm can support, and what it cannot

*Responsible use*

- **It can support.** Sending someone to inspect: one alarm in five is real. Trusting silence: with no alarm, a fault is about 1 in 1,900.
- **It cannot support.** Stopping a pump automatically, recording a fault, or judging a crew by alarms on their shift: four in five are false.

> **In the lab:** two sentences for the plant manager, with numbers she can repeat.

#### [day4#check-base-rate] How much is this flag worth?

*Checkpoint*

**Question:** A screening model flags water samples as contaminated. It catches 90% of contaminated samples and wrongly flags 10% of clean ones. One sample in a hundred is contaminated. A sample is flagged. Roughly how likely is it contaminated?

- A. About 90%
- B. About 80%
- C. About 8%
- D. About 1%

#### [day4#lab-4-1] What an alarm means, by hand and by simulation

Lab 4.1 · 25 min

Compute the chance that an alarm means a real fault from the alarm's three stated rates, by counting 10,000 pump-days and by Bayes rule, confirm it with a seeded simulation, and write two sentences for the plant manager.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D4_1_alarm_bayes.ipynb)

- [ ] By hand: 10,000 pump-days in four boxes, then Bayes rule (7 min)
- [ ] Bayes rule as a function (3 min)
- [ ] A seeded simulation of pump-days, with its standard error (7 min)
- [ ] Hand, simulation and the plant's own alarm log, side by side (4 min)
- [ ] Two sentences for the plant manager (4 min)
- [ ] ✱ Stretch: Find the false-alarm rate at which an alarm is right half the time

### Session 2: Independence and distributions

#### [day4#s2] Independence and distributions

*Session 2*

- Check in a log whether two events are independent before multiplying their probabilities
- Compute "at least one" by the complement, and Poisson and binomial probabilities by hand
- Match observed counts and measurement noise to a candidate distribution, and check it by simulating with a seed

Course map: Day 4 of 4, session 2 of 4

#### [day4#four-distributions] A distribution lists the outcomes and how likely each is

*A model of what can happen*

- **Binomial.** How many of n tries succeed, each with probability p. Pumps failing among 40.
- **Poisson.** A count of rare events in a period, with average λ. Failures in a day.
- **Normal.** A measurement that is the sum of many small effects. Sensor noise.
- **Categorical.** One of several named outcomes. The type of a fault; the next token.

Choosing one for each uncertain quantity is modelling; checking it is this session.

#### [day4#binomial-poisson-hand] Counting failures: three pumps, then a day at the plant

*By hand*

- **Binomial: 3 pumps, each fails with probability 0.1.** None fails: 0.9 × 0.9 × 0.9 = **0.729**
  At least one fails, the complement of none, every other case: 1 - 0.729 = **0.271**
- **Poisson: 0.8 failures a day on average.** P(k) = e^(-0.8) × 0.8^k / k!
  P(0) = **0.449**, P(1) = **0.359**, P(2) = **0.144**

> **Recap.** **e** is a constant, about 2.718. **k!**, k factorial, is 1 × 2 × … × k, and 0! = 1.

Multiplying 0.9 three times assumes no pump's failure affects another's; the next slide checks this.

#### [day4#independence-check] Does one pump's trip say anything about another's?

*Before you multiply*

| 400 days, pumps P07 and P08 on one power feed | days | share |
| --- | --- | --- |
| P07 tripped | 40 | 0.10 |
| P08 tripped | 40 | 0.10 |
| both, if independent: 0.10 × 0.10 | 4 | 0.01 |
| both, in the log | 16 | 0.04 |

- Independent events: P(A and B) = P(A) × P(B). Knowing A says nothing about B.
- Here P(P08 | P07) = 16 / 40 = 0.40, not 0.10: a shared cause, the feed.
- A spare pump on the same feed protects far less than the multiplication says.

#### [day4#at-least-one] "At least one" is one minus "none"; adding the chances overcounts

*At least one failure*

| Days with at least one failure among 40 pumps | share |
| --- | --- |
| observed in the plant's year | 0.556 |
| 1 - (1 - p)40, with p = 0.822 / 40 for each pump | 0.564 |
| 40 × p, adding the forty chances | 0.822 |

- "None fails" needs every pump to survive: (1 - p)40, if the pumps are independent.
- Adding counts a day with two failures twice; with 50 pumps the sum would pass 1.

#### [day4#fingerprint] A count of rare events has its variance equal to its mean

*A quick test*

- **0.822** mean failures a day, 365 days
- **0.842** variance
- **44.4%** days with no failure

- Mean and variance nearly equal: the fingerprint of a Poisson count.
- A variance far above the mean means failures come in bursts; far below, that they are spread evenly.

#### [day4#counts-table] Which model matches the observed days?

*Three candidates*

| failures in a day | observed | Poisson | binomial, 40 pumps | normal |
| --- | --- | --- | --- | --- |
| 0 | 0.444 | 0.440 | 0.436 | 0.288 |
| 1 | 0.353 | 0.361 | 0.366 | 0.407 |
| 2 | 0.156 | 0.148 | 0.150 | 0.196 |
| 3 | 0.033 | 0.041 | 0.040 | 0.032 |

- Forty pumps that each fail rarely **is** a count of rare events: the two agree to two decimals.
- The normal curve has the right mean and spread, the wrong shape, and 7.5% of days below zero.

#### [day4#normal-noise] Measurement noise is normal: most errors small, a few large

*Sensor noise*

| 2,000 errors of a pressure transmitter | within 1 standard deviation | within 2 |
| --- | --- | --- |
| observed | 69.1% | 95.2% |
| normal curve | 68.3% | 95.4% |
| uniform band: any error equally likely | 57.7% | 100% |

- Standard deviation 0.12 bar, mean error -0.002: no offset.
- The two shares, 68% and 95%, are worth knowing by heart.

#### [day4#check-by-simulation] A model fits when the real data look like a typical simulated set

*Checking a model*

- Simulate a year from Poisson(0.822): 365 draws.
- No simulated year equals the real one; two simulated years differ too.
- So simulate 1,000 years and ask where the real one falls among them.

- **Days with no failure.** In 95% of 1,000 simulated years: between **39.5%** and **49.3%**.
  The plant's year: **44.4%**. Inside.

#### [day4#check-at-least-one] How often is at least one down?

*Checkpoint*

**Question:** Six dosing pumps are each down on a given day with probability 0.05, independently. On what share of days is at least one of them down?

- A. 0.30
- B. 0.735
- C. 0.265
- D. 0.05 to the sixth

#### [day4#lab-4-2] Which distribution fits

Lab 4.2 · 25 min

Check two pumps on one feed for independence, compute "at least one" by hand and at the plant, then match failure counts and sensor noise to candidate distributions and check each by simulation.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D4_2_distributions.ipynb)

- [ ] By hand: independence, "at least one", three Poisson probabilities (7 min)
- [ ] The fingerprint, and "at least one" at the plant (5 min)
- [ ] Three candidates for the counts, compared with the data (6 min)
- [ ] Sensor noise: normal or uniform (4 min)
- [ ] Simulate a year from the chosen model and compare (3 min)
- [ ] ✱ Stretch: Fault types as a categorical distribution: simulate a year of them

### Session 3: Expectation and Monte Carlo error

#### [day4#s3] Expectation and Monte Carlo error

*Session 3*

- Compute an expectation and a variance by hand
- Estimate an expectation by simulation with its Monte Carlo error
- Show that the error shrinks with the square root of the sample size

Course map: Day 4 of 4, session 3 of 4

#### [day4#expectation] The expectation is a dot product: values times probabilities

*The long-run average*

| repair hours | probability | product |
| --- | --- | --- |
| 2 | 0.5 | 1.0 |
| 6 | 0.3 | 1.8 |
| 12 | 0.2 | 2.4 |
|  | E[X] | 5.2 |

- Over many failures, the average repair takes 5.2 hours.
- No single repair takes 5.2 hours: the expectation need not be a possible value.
- In code: `HOURS @ PROBS`. Day 1 again.

#### [day4#variance] The variance is the expected squared distance from the expectation

*How far from the average*

- **41.6** E[X²] = 4 × 0.5 + 36 × 0.3 + 144 × 0.2
- **14.56** variance = 41.6 - 5.2²
- **3.8** standard deviation, hours: its square root

- The standard deviation is in the units of the quantity; the variance in their square.
- Two quantities together have a **covariance**, as on Day 2.

#### [day4#monthly-downtime] Expected monthly downtime is 124.8 hours; no single month delivers it

*From one repair to a month*

```text
30 days × 0.8 failures × 5.2 hours
= 124.8 hours
```

- **Five simulated months.** 108, 94, 134, 100, 118 hours Lab 4.3, step 2, seed 103.

- The hand calculation gives the average over many months, not one month.
- One month's standard deviation is about 32 hours.

#### [day4#monte-carlo] A Monte Carlo estimate is the mean of many simulated cases

*Estimating by simulation*

```python
def simulate_month(rng):
    failures = rng.poisson(RATE * DAYS)
    return rng.choice(HOURS, size=failures,
                      p=PROBS).sum()

months = [simulate_month(rng) for _ in range(n)]
estimate = np.mean(months)
```

- Law of large numbers: the mean of more and more simulated months settles on the expectation.
- It works where no formula exists: any model you can simulate, you can average.
- Here a formula exists, so the simulation can be checked against it.

#### [day4#standard-error] Every estimate comes with a standard error: the spread divided by √N

*Error bars*

Figure: Estimate of expected monthly downtime, hours, with bars of ±1.96 standard errors. Dashed: the analytic value.

| months N | estimate | standard error |
| --- | --- | --- |
| 100 | 128.10 | 2.82 |
| 1,000 | 124.86 | 0.96 |
| 10,000 | 124.49 | 0.32 |

#### [day4#sqrt-law] A hundred times the sample buys one more digit

*The square-root law*

| months N | standard error | × √N |
| --- | --- | --- |
| 100 | 2.816 | 28.2 |
| 1,000 | 0.962 | 30.4 |
| 10,000 | 0.316 | 31.6 |

- The last column is nearly constant: the spread of one month, 31.6 hours analytically.
- From 100 to 10,000 months the error fell 8.9 times, close to √100 = 10.
- **Half the error costs four times the sample.**

#### [day4#central-limit] Averages are bell-shaped, even when the thing averaged is not

*Why the bar is ±1.96*

- One month's downtime is lumpy and skewed.
- The **mean** of 100 months, computed again and again, piles up in a normal curve: the central limit theorem.
- So 95% of estimates land within 1.96 standard errors.

- **The stretch checks it.** 500 estimates from 100 months each: spread 3.28, average reported standard error 3.15. The bar contained 124.8 in 93.8% of runs.

#### [day4#check-monte-carlo] How many more?

*Checkpoint*

**Question:** The junior analyst estimates expected yearly repair cost from 2,500 simulated years: SAR 1.84 million with a standard error of 0.04 million. The plant manager wants the standard error at 0.01 million. How many simulated years are needed?

- A. 10,000
- B. 5,000
- C. No number is enough
- D. 40,000

#### [day4#lab-4-3] Expected monthly downtime with error bars

Lab 4.3 · 25 min

Compute the expected repair time and the expected monthly downtime by hand, then estimate the monthly downtime by simulation at three sample sizes, with error bars, beside the analytic value.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D4_3_monte_carlo_downtime.ipynb)

- [ ] By hand: expected repair time, its variance, expected monthly downtime (7 min)
- [ ] Simulate one month of failures and repairs (5 min)
- [ ] Estimate and standard error at three sample sizes (6 min)
- [ ] Error bars beside the analytic value: one plot (4 min)
- [ ] The error against the sample size: the square-root law (3 min)
- [ ] ✱ Stretch: Plot the estimates of 500 repeated runs and compare their spread with the error bar

### Session 4: Probability inside models

#### [day4#s4] Probability inside models

*Session 4*

- Compute a cross-entropy by hand
- Compare sets of predicted probabilities by their cross-entropy
- Sample from a distribution at two temperatures with a seed and compare the frequencies

Course map: Day 4 of 4, session 4 of 4

#### [day4#both-ends] Probability is at both ends of a model: the loss going in, the draw coming out

*Where probability sits in a model*

1. **Scores** one number per possible answer: dot products, Day 2
2. **Probabilities** softmax turns scores into a distribution
3. **Training** the loss: how much probability did the truth get?

1. **Scores** the same
2. **Probabilities** softmax, with a temperature that sharpens or flattens them
3. **Generating** draw one answer from the distribution

#### [day4#likelihood] Likelihood asks how probable the model made what actually happened

*Scoring a model that predicts probabilities*

- A **classifier**, a model that names the fault type, says: bearing 70%, seal 15%, electrical 10%, other 5%. It was a bearing: the truth got **0.70**.
- Over many cases, multiply those probabilities: the likelihood of the data under the model.
- Take the logarithm so the product becomes a sum; flip the sign and average: a loss called cross-entropy.

> **Recap.** The natural logarithm **ln** undoes ex; the logarithm of a product is the sum of the logarithms.

#### [day4#cross-entropy] Cross-entropy is minus the logarithm of the probability given to the truth

*The loss of classifiers and language models*

| probability given to the truth | loss, -ln(p) |
| --- | --- |
| 0.9 | 0.105 |
| 0.5 | 0.693 |
| 0.1 | 2.303 |
| 0.01 | 4.605 |

- Certain and right: loss 0.
- The loss grows without limit as the probability of the truth goes to zero.
- Mean of the first three: **1.034**, the hand case of lab 4.4.

#### [day4#three-models] The model that is right more often can have the worse loss

*Three sets of predictions*

| Predictions for eight failures | top choice right | cross-entropy |
| --- | --- | --- |
| careful: 55% to 70% on its choice | 8 of 8 | 0.544 |
| hedged: 25% on every type | none, a tie | 1.386 |
| confident: 97% on its choice | 5 of 8 | 1.746 |

- Hedged scores ln(4) = 1.386: the loss of knowing nothing about four types.
- Confident is wrong three times at 1%, and three losses of 4.6 outweigh five near zero.

#### [day4#softmax] Softmax makes any list of scores positive and sum to one

*From scores to probabilities*

```python
def softmax(scores, T=1.0):
    e = np.exp(np.asarray(scores) / T)
    return e / e.sum()
```

| score | e^score | probability |
| --- | --- | --- |
| 2 | 7.389 | 0.665 |
| 1 | 2.718 | 0.245 |
| 0 | 1 | 0.090 |

- A larger score gets a larger share; equal gaps in score become equal ratios in probability.
- The result is a categorical distribution over the options.

#### [day4#temperature] Temperature divides the scores; then one token is drawn

*Temperature and sampling*

| After "The bearing on pump P22 is" | score | T = 0.5 | T = 1 | T = 1.5 | drawn in 1,000 at T = 1.5 |
| --- | --- | --- | --- | --- | --- |
| worn | 3.0 | 0.767 | 0.526 | 0.414 | 393 |
| hot | 2.2 | 0.155 | 0.236 | 0.243 | 266 |
| noisy | 1.8 | 0.070 | 0.159 | 0.186 | 191 |
| blue | -2.0 | 0.000 | 0.004 | 0.015 | 12 |

- Low T sharpens, high T flattens. The model's knowledge does not change, only the draw.
- Draws match the probabilities within sampling error; a seed makes them repeatable.

#### [day4#check-cross-entropy] Which model would you rather have?

*Checkpoint*

**Question:** On 200 failures, model A is right on 90% with a cross-entropy of 1.9; model B on 86% with 0.4. Maintenance will rank pumps by the predicted probabilities. Which model?

- A. B: its probabilities can be trusted; A is badly wrong when it is wrong
- B. A: it is right more often, and that is what counts
- C. A: a higher cross-entropy shows more confident predictions
- D. Neither: the two numbers contradict each other

#### [day4#lab-4-4] Cross-entropy and sampling at two temperatures

Lab 4.4 · 25 min

Compute the cross-entropy of three predictions by hand, compute it for three sets of predicted fault probabilities, then turn a given set of next-token scores into probabilities at two temperatures and sample tokens from each with a seed.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D4_4_cross_entropy_sampling.ipynb)

- [ ] By hand: three cross-entropies, and a softmax at two temperatures (7 min)
- [ ] Cross-entropy as a function (4 min)
- [ ] Three sets of predictions: which is best, and why (5 min)
- [ ] Softmax with a temperature (4 min)
- [ ] Sample 1,000 tokens at two temperatures and compare (5 min)
- [ ] ✱ Stretch: Find the temperature at which the top token is drawn half the time

#### [day4#capstone-kickoff] A second desalination plant: three short analyses in one notebook

*Capstone kickoff*

- **1 · Components.** Principal components of its 36 pumps: what the first two show, which pump stands apart.
- **2 · A fit.** Its energy curve by gradient descent: three loss curves, each read in a sentence.
- **3 · An alarm.** What its alarm means, by Bayes rule and by seeded simulation with its error.

- Each result beside a hand check, within a stated tolerance. Starter: `capstone_starter.ipynb`.
- Then a ten-minute oral: rework one step with new numbers, without an assistant.

#### [day4#wrap-up] What to keep

*Day 4 in three lines*

- **Count the base rate.** What a signal means depends on how rare the thing it signals is. Count 10,000 cases.
- **Simulate to check.** A seed, a model, many draws: an independent route to any probability you computed.
- **Report the error.** An estimate without a standard error is half a result. Half the error costs four times the sample.

#### [day4#next] Capstone day

*Next*

Finish the notebook on the second plant, push it to a public repository, and rework one step in front of the assessor.

- Bring your hand sheets from the four days: the oral draws on the same steps.
- After the course: twelve follow-up problems in `labs/followup`, checked automatically and reviewed by a tutor.
