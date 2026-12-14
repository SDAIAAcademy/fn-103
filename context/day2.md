---
course: "Mathematics for Machine Learning: Vectors, Gradients and Probability"
code: "FN-103"
version: "2027.1.0"
deck: "day2"
day: 2
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/fn-103/slides/day2.html"
---

# Mathematics for Machine Learning: Vectors, Gradients and Probability

## Day 2: Structure and fit

Least squares and principal components: two ways to find the structure in a table of readings

#### [day2#title] Structure and fit

*SDAIA Academy · Mathematics for Machine Learning: Vectors, Gradients and Probability*

Day 2: Least squares and principal components: two ways to find the structure in a table of readings

Data & AI Foundations Track · 4 teaching days + capstone day · 4 sessions · 4 labs · FN-103

#### [day2#agenda] Structure and fit

*Today*

- **Session 1 · Projection and least squares**: The best line through points as a projection, and the normal equations that find it
- **Session 2 · When least squares misbehaves**: Two inputs that say almost the same thing, the condition number, and the limits of floating-point numbers
- **Session 3 · Covariance and principal components**: Covariance as a table of how channels move together, and the directions that carry most of the variation
- **Session 4 · Language models use the same algebra**: A sentence as a vector of 384 numbers, and retrieval as the cosine of Day 1 applied to it

#### [day2#review-day1] Which line of code is wrong?

*Review of Day 1*

**Question:** X holds 40 pumps by 8 channels. The junior analyst wants the 8 by 8 table that compares every channel with every channel. Which expression gives it?

- A. X @ X.T
- B. X.T @ X
- C. X \* X
- D. X @ X

### Session 1: Projection and least squares

#### [day2#s1] Projection and least squares

*Session 1*

- Solve the normal equations for a line through four points by hand
- Fit energy against flow with array code
- Check that the residuals are orthogonal to every input column

#### [day2#best-line-question] How much energy does one more thousand cubic metres of water cost?

*The plant manager's question*

- 90 days of plant flow and energy: 90 points.
- A line through them: energy ≈ w0 + w1 × flow.
- The slope w1 is the answer the plant manager wants.
- No line passes through 90 points. Which one is **best**?

- **The data.** Flow between 5.5 and 14.5 thousand cubic metres a day; energy in megawatt hours a day. File `daily.csv`, synthetic.

#### [day2#residuals-squared] Least squares picks the line with the smallest sum of squared leftovers

*What best means*

- A **residual** is what the line leaves over on one day: r = E - (w0 + w1 q).
- Square each residual, add them up, make the sum as small as it can be.
- Squares punish a large miss more than two small ones, and make the answer a formula.

| Day | flow q | energy E |
| --- | --- | --- |
| 1 | 6 | 27 |
| 2 | 8 | 36 |
| 3 | 10 | 50 |
| 4 | 12 | 64 |

#### [day2#normal-equations] The best line solves two equations made of five sums

*The formula*

```text
  n  × w0 + Σq  × w1 = ΣE
  Σq × w0 + Σq² × w1 = ΣqE

  4 w0 +  36 w1 =  177
 36 w0 + 344 w1 = 1718
```

- **Slope.** w1 = **6.25**
- **Intercept.** w0 = **-12**

#### [day2#design-matrix] With a design matrix, the normal equations are one line

*The same thing in array code*

```python
X = np.column_stack([np.ones(n), q])   # (n, 2)
w = np.linalg.solve(X.T @ X, X.T @ y)
```

```text
X.T @ X = [  4   36 ]    X.T @ y = [  177 ]
          [ 36  344 ]              [ 1718 ]
```

- The column of ones carries the intercept.
- `X.T @ X` holds n, Σq and Σq²; `X.T @ y` holds ΣE and ΣqE: your five sums.
- More inputs are more columns. The line of code does not change.

#### [day2#orthogonal-residuals] The residuals are at a right angle to every input column

*The signature of a best fit*

| q | E | fitted | residual r | q × r |
| --- | --- | --- | --- | --- |
| 6 | 27 | 25.5 | 1.5 | 9 |
| 8 | 36 | 38 | -2 | -16 |
| 10 | 50 | 50.5 | -0.5 | -5 |
| 12 | 64 | 63 | 1 | 12 |
|  |  | sum | 0 | 0 |

- Σr = 0: the residuals are orthogonal to the ones column.
- Σ(q × r) = 0: and to the flow column.
- In code: `X.T @ r` is the zero vector.
- Nothing the inputs could still explain is left over.

#### [day2#plant-fit] On 90 days: about 7 MWh for each extra thousand cubic metres

*Lab 2.1, step 2*

- **6.95** slope, MWh per thousand cubic metres a day
- **-19.0** intercept, MWh

> **Do not read the intercept.** A plant that pumps nothing does not produce 19 MWh. The line is fitted on flows from 5.5 to 14.5 and says nothing outside them.

#### [day2#residuals-bend] Orthogonal is not patternless: the residuals bend

*Lab 2.1, step 4*

Figure: Residual in MWh against flow in thousand cubic metres a day, 90 days.

- Mean residual on the low, middle and high third of the flows: **+0.76, -1.59, +0.83**.
- The line is the best line. The model is too simple.
- With a squared-flow column the spread of the residuals falls from 2.15 to 1.21 MWh.

#### [day2#check-orthogonal] What does the zero prove?

*Checkpoint*

**Question:** The junior analyst fits energy against flow and finds that `X.T @ r` is zero to twelve digits. The maintenance lead concludes that the line describes the plant well. What can the junior analyst actually claim?

- A. That every residual is close to zero
- B. That the residuals show no pattern against flow
- C. That the line holds for any flow
- D. That no other line fits these days better

#### [day2#lab-2-1] Energy against flow by the normal equations

Lab 2.1 · 25 min

Fit a line through four points by hand, fit the plant's 90 days of energy against flow with the normal equations, and check that the residuals are orthogonal to the inputs.

[D2_1_normal_equations.ipynb](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_1_normal_equations.ipynb)

- [ ] By hand: the normal equations for four points (8 min)
- [ ] The design matrix and the normal equations in code (6 min)
- [ ] Residuals: orthogonal to the ones column and to flow (5 min)
- [ ] Look at the residuals against flow: what the line misses (6 min)
- [ ] ✱ Stretch: Add a squared-flow column and fit again

### Session 2: When least squares misbehaves

#### [day2#s2] When least squares misbehaves

*Session 2*

- Explain why nearly collinear inputs make coefficients unstable
- Measure a condition number and say what it predicts
- Show that the prediction stays stable while the coefficients swing

#### [day2#two-meters] The plant has two flow meters, so why not use both?

*A reasonable idea*

- **0.99992** correlation between meter A and meter B
- **0.025** mean difference, on flows near 10

- Day 1: an **exact** combination lowers the rank, and you remove the column.
- Today: a **near** copy. The rank is full, the fit runs, no error appears.

#### [day2#hand-swing] Two nearly equal equations pin down the sum and not the split

*By hand*

```text
w1 +      w2 = 2
w1 + 1.01 w2 = 2.01     ->  (1, 1)

w1 +      w2 = 2
w1 + 1.01 w2 = 2.02     ->  (0, 2)
```

- One number moved by half a percent.
- The answer moved from (1, 1) to (0, 2).
- In both, w1 + w2 = 2.

#### [day2#coefficients-swing] Fitted on two halves of the data, the coefficients change sign

*Lab 2.2, step 2*

| Fit on | intercept | meter A | meter B | A + B |
| --- | --- | --- | --- | --- |
| days 1 to 45 | -16.86 | -14.46 | 21.16 | 6.70 |
| days 46 to 90 | -21.13 | 10.35 | -3.17 | 7.18 |
| change |  | +24.81 | -24.33 | +0.48 |

> **What goes wrong.** "Meter B drives energy use and meter A reduces it" is a sentence written from noise.

#### [day2#prediction-stable] The prediction stays put while the coefficients swing

*What the data do determine*

- **50.13** MWh predicted at a flow of 10, first fit
- **50.64** MWh predicted at a flow of 10, second fit

- If you only **predict**, near-copies among the inputs do little harm.
- If you **explain**, by reading a coefficient as the effect of one input, they make the reading worthless.

#### [day2#condition-number] The condition number says how far a small change in the data can move the answer

*A number that warns you*

| Inputs, scaled | cond(X) | cond(X.T @ X) |
| --- | --- | --- |
| one flow | 1.0 | 1.0 |
| two meters | 156.6 | 24,530 |

- Near 1: safe. In the hundreds and above: look at your inputs.
- The normal equations use `X.T @ X`, whose condition number is the **square**.
- Library routines such as `np.linalg.lstsq` avoid forming `X.T @ X`.

#### [day2#floats] A float carries about 16 digits, and every operation rounds

*Why digits matter*

```python
0.1 + 0.2 == 0.3      # False
0.1 + 0.2             # 0.30000000000000004
(1e16 + 1) - 1e16     # 0.0
1 + 1e-16 == 1        # True
np.isclose(0.1 + 0.2, 0.3)   # True
```

- 0.1 has no exact binary form, as one third has no exact decimal form.
- Next to 1e16, a 1 is below the last stored digit.
- A condition number of a million leaves about ten good digits of sixteen.
- **Never compare floats with ==.** Use a tolerance.

#### [day2#cures] Three cures for inputs that say the same thing

*What to do about it*

- **Drop one.** Keep meter A. The slope is near 7 again and means something.
- **Combine them.** Fit on the average of the two meters. The stretch of lab 2.2 does it: 6.70 and 7.18.
- **Penalise size.** Make large coefficients cost something. Day 3, session 4.

> **First look, then fit.** Check the correlation between inputs, or the condition number, before reading any coefficient.

#### [day2#check-collinear] What can you report?

*Checkpoint*

**Question:** A fit of energy on two inlet temperature sensors with a correlation of 0.9999 gives coefficients +41 and -39. Refitted on last month's data it gives -12 and +14. Both fits predict energy equally well. What may the junior analyst report?

- A. The combined effect of about 2, and the predictions
- B. That the first sensor raises energy use and the second lowers it
- C. That the plant changed between the two months
- D. That the fitting routine has a bug

#### [day2#lab-2-2] Two flow meters that agree too well

Lab 2.2 · 25 min

Solve a nearly singular 2 by 2 system by hand, then fit energy on two flow meters that nearly agree, on two halves of the data, and record how far the coefficients swing.

[D2_2_collinear_sensors.ipynb](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_2_collinear_sensors.ipynb)

- [ ] By hand: one system, two right-hand sides, two very different answers (6 min)
- [ ] Fit on the two meters, first half and second half (7 min)
- [ ] Record the swing of each coefficient and of their sum (4 min)
- [ ] The condition number, and what squaring it costs (5 min)
- [ ] Floating point: three sums that are not what they seem (3 min)
- [ ] ✱ Stretch: Fit on the average and the difference of the two meters

### Session 3: Covariance and principal components

#### [day2#s3] Covariance and principal components

*Session 3*

- Compute a covariance matrix and its principal directions by hand for a small case
- Reduce eight channels to two components with array code
- Read a component plot: groups, and a point that fits none

#### [day2#covariance] Covariance is the average product of two centred channels

*Do two channels move together?*

- Centre both channels. Multiply them pump by pump. Add up, divide by n - 1.
- **Positive**: when one is above its mean, so is the other.
- **Negative**: one above, the other below.
- A channel with itself: its **variance**.

| Scaled channels, 40 pumps | covariance |
| --- | --- |
| pressure and power | 1.02 |
| pressure and flow | -0.84 |

#### [day2#covariance-matrix] The covariance matrix is one product: channel against channel

*All pairs at once*

```python
Z = U.scaled(X)               # (40, 8), mean 0
C = Z.T @ Z / (len(Z) - 1)    # (8, 8)
```

- Entry (i, j): the covariance of channels i and j.
- Symmetric: (i, j) equals (j, i).
- The diagonal holds the eight variances.

> **You have seen this product.** `X.T @ X` in the review question, and in the normal equations.

#### [day2#directions-hand] Some directions come back from the covariance matrix unchanged, only stretched

*By hand, four points*

```text
C = [ 3.33  2    ]
    [ 2     3.33 ]

C (1,  1) = 5.33 × (1,  1)
C (1, -1) = 1.33 × (1, -1)
```

- Such a direction is an **eigenvector**; its stretch factor is its **eigenvalue**.
- The eigenvalue is the variance of the points along that direction.
- Along (1, 1): 5.33 of a total of 6.67, or **80%**.

#### [day2#principal-components] Principal components are the eigenvectors of the covariance matrix, largest first

*The recipe*

1. **1 · Scale** each channel to mean 0 and spread 1
2. **2 · Covariance** one product, (8, 8)
3. **3 · Directions** `np.linalg.eigh`, sorted by eigenvalue
4. **4 · Project** `Z @ V[:, :2]`, (40, 2)

- The first component is the direction along which the pumps differ most.
- The second is the best direction at a right angle to the first.

#### [day2#explained-variance] Two directions carry 89% of the variation in eight channels

*Lab 2.3, step 3*

| Item | Value |
| --- | --- |
| Component 1 | 72.4% |
| Component 2 | 16.6% |
| Component 3 | 7.9% |
| Components 4 to 8 | 3.1% |

Each share is an eigenvalue divided by the sum of all eight. Eight channels do not hold eight independent stories: power follows flow and pressure, current follows power.

#### [day2#pca-plot] Forty pumps on two components: one group apart, one pump alone

*Lab 2.3, step 4*

Figure: Component 1 across, component 2 up. Squares: high-pressure. Circles: intake. Triangles: transfer.

- **Component 1** separates the high-pressure pumps: pressure, power and speed against flow.
- **Component 2** is wear: running hours and vibration.
- **P22** is a high-pressure pump far up the wear axis: 41 thousand hours, 7.1 mm/s.

#### [day2#what-two-miss] A two-component plot shows the two largest differences, not all of them

*Reading with care*

- Intake and transfer pumps overlap in the plot.
- They differ on **component 3**: flow against current. Their means there are -0.89 and +1.01.
- The sign of a component is arbitrary: a mirrored plot says the same thing.

- **The singular value decomposition, in brief.** Libraries compute components from the singular values of Z itself: each squared and divided by n - 1 is an eigenvalue. The stretch checks it: 5.94, 1.37, 0.65 both ways.

#### [day2#check-pca] What is the first component?

*Checkpoint*

**Question:** On another plant's scaled pump table the first component carries 60% of the variance and weighs heavily on vibration, bearing temperature and running hours. What is it?

- A. The vibration channel, the most variable sensor
- B. The group of worn pumps
- C. The direction along which pumps differ most, here a mix that reads as wear
- D. A split of the pumps into 60% and 40%

#### [day2#lab-2-3] Eight channels to two components

Lab 2.3 · 25 min

Find the principal directions of four points by hand, then reduce the eight channels of the 40 pumps to two components, plot the pumps and name what the plot shows.

[D2_3_principal_components.ipynb](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_3_principal_components.ipynb)

- [ ] By hand: covariance, two directions and the share each explains (8 min)
- [ ] Covariance of the eight scaled channels (4 min)
- [ ] Eigenvectors, sorted, and the share explained (5 min)
- [ ] Project and plot the 40 pumps on two components (5 min)
- [ ] Which pump fits no group, and which channels say so (3 min)
- [ ] ✱ Stretch: Get the same components from the singular value decomposition

### Session 4: Language models use the same algebra

#### [day2#s4] Language models use the same algebra

*Session 4*

- Rank texts against a query with one matrix product
- Explain what an embedding is, without the model
- Measure one way embeddings carry the habits of their training text

#### [day2#text-as-vector] An embedding turns a sentence into a row of numbers

*From readings to sentences*

- A language model reads a text and returns a vector: here 384 numbers.
- It was trained so that texts with a similar meaning point in a similar direction.
- Thirty notes become a (30, 384) matrix: the pump table again, with sentences for pumps.

- **In this lab.** The vectors are **supplied**: a file computed once with a small open multilingual model. The lab calls no model. Everything you do to the vectors is Day 1.

#### [day2#same-cosine] Ranking notes against a query is the cosine of Day 1 and a sort

*Search as algebra*

```python
Nn = unit_rows(N)        # (30, 384)
Qn = unit_rows(Q)        # (6, 384)
S = Qn @ Nn.T            # (6, 30)
order = np.argsort(-S[1])
```

- Scale each row to norm 1: a dot product is then a cosine.
- One product scores every query against every note.
- Sort each row of scores from high to low.

#### [day2#ranking-example] "membrane cleaning" finds the membrane note in both languages

*Lab 2.4, step 3*

| Score | Note | Language | Topic |
| --- | --- | --- | --- |
| 0.72 | N05 · Reverse-osmosis membranes fouled; chemical cleaning carried out. | English | membrane |
| 0.55 | N06 · انسداد أغشية التناضح العكسي؛ تم إجراء التنظيف الكيميائي. | Arabic | membrane |
| 0.49 | N24 · أعشاب بحرية تسد مصفاة المأخذ؛ نظف الغواصون المصفاة. | Arabic | intake |

- An English query reaches an Arabic note it shares no word with.
- The Arabic note says the same as N05 and scores 0.17 lower.

#### [day2#six-queries] A ranking is a list of candidates, not an answer

*Lab 2.4, step 4*

- **6 of 6** queries with the wanted topic in the top three
- **5 of 6** queries with the wanted topic ranked first

> **The miss.** «تسريب ماء من المضخة» (water leaking from the pump) puts a note on the conductivity of the product water first, 0.77, and the seal note second, 0.61. Both are about water.

#### [day2#language-gap] The same sentence in two languages has a cosine of 0.68, not 1

*Lab 2.4, step 5*

- **0.68** mean cosine of a note with its own translation, 15 pairs
- **0.45 to 0.89** the weakest and the strongest pair
- **0.31** mean cosine of two notes on different topics in one language

- Meaning is in the vectors: 0.68 is far above 0.31.
- So is the language, and the wording: a search will rank some notes lower for how they are written.

#### [day2#inherit] Embeddings carry the habits and the biases of the text they were trained on

*Responsible use*

- Which languages and dialects the model saw much of, and which little.
- Which words it saw together: an association in the training text becomes closeness in the vectors.
- None of it is visible in the 384 numbers.

- **What to do.** Measure before you rely on it: pairs that should be close, pairs that should not, in every language your users write. Replace the model when it fails your pairs; the algebra stays.

#### [day2#same-algebra] Inside a language model the work is the same: matrix products on vectors

*Where this goes*

- **Tokens as vectors.** Each piece of text is looked up as a row of a large matrix.
- **Layers as matrices.** Each layer multiplies, adds and compares with dot products.
- **Scores as dot products.** The score of each possible next token is one more dot product. Day 4 turns scores into probabilities.

FN-105, How Machine Learning and Language Models Work, opens the model. This course supplies the algebra, the gradients and the probability it runs on.

#### [day2#check-embeddings] Why did the search miss it?

*Checkpoint*

**Question:** A technician writes a note in Gulf dialect about a leaking seal. An engineer searches in English for "seal leak" and the note comes ninth, below eight English notes on other faults. What is the most likely reason?

- A. The cosine was computed wrongly
- B. The model places this dialect far from English text of the same meaning
- C. The note shares no word with the query
- D. The vectors have too few dimensions

#### [day2#lab-2-4] Ranking maintenance notes with supplied embeddings

Lab 2.4 · 25 min

Rank three toy notes against a query by hand, then rank 30 short Arabic and English maintenance notes against six queries with supplied embeddings, and measure how much the language of a note moves its score.

[D2_4_embedding_ranking.ipynb](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_4_embedding_ranking.ipynb)

- [ ] By hand: rank three notes against a query in two dimensions (5 min)
- [ ] Load the embeddings: shapes and norms (3 min)
- [ ] Rank all notes for one query with one product (6 min)
- [ ] Six queries: is the right note in the top three (5 min)
- [ ] The language gap: a note against its own translation (6 min)
- [ ] ✱ Stretch: Project the 30 notes on two principal components and colour by language

#### [day2#wrap-up] What to keep

*Day 2 in three lines*

- **A fit is a projection.** Least squares leaves residuals orthogonal to the inputs. Then you look at them.
- **Near-copies swing.** Inputs that say the same thing fix a sum and a prediction, never a split.
- **Directions summarise.** Principal components and embeddings both describe things by direction; both need a careful reader.

#### [day2#next] Day 3 · Gradients

*Tomorrow*

Today a formula gave the best line. Tomorrow you find the best curve the way a model does: by walking downhill.

- Bring paper: tomorrow has the longest hand calculation of the course.
- Recall from school: the slope of a straight line.
