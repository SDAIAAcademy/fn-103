---
course: "Mathematics for Machine Learning: Vectors, Gradients and Probability"
code: "FN-103"
version: "2027.6.1"
scope: "course"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/fn-103/"
---

# Mathematics for Machine Learning: Vectors, Gradients and Probability

Compute the mathematics that machine learning rests on twice, by hand and in array code, and trust the code because the two agree

Participants learn the minimum mathematics both badges assume and compute every idea twice: by hand on a small case and in array code. The case is a fictional desalination plant with synthetic pump and sensor readings. Vectors and matrices describe the readings and their similarity; least squares and principal components find structure; derivatives, the chain rule and gradient descent fit an energy curve; conditional probability, distributions and seeded simulation explain alarm rates and the uncertainty of an estimate. The capstone ties the three strands into one short analysis.

- **Audience:** Practitioners. Graduates and career changers entering the AI Engineering or Data Science track; computing and data graduates who pass the placement test skip the courses it covers.
- **Prerequisites:** FN-101 Python for Data and AI Work; Solves a linear equation and reads a function graph at secondary-school level; Pre-work: the algebra and functions refresher labs/P0_prework_refresher.ipynb, which ends in an entry quiz; Setup: a laptop with uv, or Google Colab. Nothing calls or downloads a model. Run 00_setup_check before Day 1; see labs/README.md.
- **Case study:** A seawater desalination plant: The case organisation is a fictional seawater reverse-osmosis desalination plant with 40 pumps of three kinds. Its synthetic log holds a profile of eight sensor channels per pump, an hourly log of ten tags, 90 days of flow and energy with two flow meters, a year of fault alarms, a year of daily failure counts and 30 maintenance notes in Arabic and English with supplied embeddings. All of it is generated with a fixed seed and carries planted problems that the labs find: a sensor mounted at an angle, two derived tags, two flow meters that agree too well, one worn pump and an alarm that is wrong four times in five. The capstone repeats the analysis on a second synthetic plant.

## Outcomes

- LO1 (Awareness): Explain dot products, norms, matrix products and rank as operations on data, and predict the shape of each result, given six small hand problems and their array-code versions
- LO2 (Applied): Compute cosine similarity, a least-squares fit and principal components with array code, checking each against a hand calculation, given synthetic readings from 40 pumps
- LO3 (Awareness): Describe derivatives, gradients and the chain rule on a computational graph, and trace one backward pass by hand, given a two-parameter model of energy use
- LO4 (Applied): Implement gradient descent for a small model and identify step-size problems from the loss curve, given the plant's energy and flow data
- LO5 (Applied): Compute the probability that an alarm signals a real fault with Bayes rule, and confirm it by seeded simulation, given the alarm's stated detection rate, false-alarm rate and fault rate
- LO6 (Applied): Check independence in a log and compute "at least one" by the complement, and use simulation to estimate an expectation and its Monte Carlo error, showing how the error shrinks with sample size, given a model of daily pump failures

## Day 1: Data as vectors

A reading is a vector, a table of readings is a matrix, and four operations on them do most of the work

#### [day1#title] Data as vectors

*SDAIA Academy · Mathematics for Machine Learning: Vectors, Gradients and Probability*

Day 1: A reading is a vector, a table of readings is a matrix, and four operations on them do most of the work

Data & AI Foundations Track · 4 teaching days + capstone day · 4 sessions · 4 labs · FN-103

#### [day1#agenda] Data as vectors

*Today*

- **Session 1 · Vectors and similarity**: A pump profile as a vector; the dot product, the norm and the cosine between two profiles
- **Session 2 · Matrices as transformations**: A matrix as a rule that turns one vector into another: scaling, rotation and their product
- **Session 3 · Loops versus vectorised code**: The same product written as a loop and as one array expression: what it costs and why the times differ
- **Session 4 · Rank and redundant sensors**: When a column of readings adds nothing: linear combinations, independence and rank

#### [day1#course-map] The course at a glance

*Mathematics for Machine Learning: Vectors, Gradients and Probability*

#### [day1#the-plant] A seawater desalination plant: 40 pumps, a log of readings

*The case study*

- **12 intake pumps.** Lift seawater. Large flow, low pressure, about 990 rpm.
- **16 high-pressure pumps.** Push water through the membranes at about 62 bar and 2,980 rpm.
- **12 transfer pumps.** Move the product water on. Medium flow, about 9 bar.

You work as **the junior analyst**, alongside the plant manager, the maintenance lead and the instrumentation engineer. Everything is synthetic.

#### [day1#twice] Every idea is computed twice: by hand, then in code

*The method of this course*

1. **1 · By hand** a small case on paper, no assistant
2. **2 · In code** the same case, checked against your hand value
3. **3 · On the plant** the same code on the plant's data

| Part of a lab | Assistant |
| --- | --- |
| The hand step | Off |
| The code steps | A tutor: hints, never answers |
| The capstone code | Free; the oral check is without it |

### Session 1: Vectors and similarity

#### [day1#s1] Vectors and similarity

*Session 1*

- Compute a dot product, a norm and a cosine by hand
- Explain why cosine ignores length and distance does not
- Compute every pairwise cosine of 40 profiles with one matrix product

Course map: Day 1 of 4, session 1 of 4

#### [day1#course-assumes] What this course assumes

*Refresher*

- In Python a **list** holds values in order, a **for loop** repeats a step for each, a **function** returns an output.
- The **mean** is the sum of n numbers divided by n.
- A **square root** undoes a square. **Pythagoras**: a right triangle's long side is √(a² + b²) for short sides a and b.

More in FN-101 and the pre-work notebook.

#### [day1#reading-is-vector] One pump is a list of eight numbers in a fixed order

*Data as numbers*

| Pump | flow m³/h | pressure bar | power kW | current A | vibration mm/s | bearing °C | speed rpm | run hours, thousands |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P01 | 959.6 | 3.8 | 128.1 | 222.8 | 2.39 | 60.4 | 986 | 26.0 |
| P02 | 786.3 | 4.14 | 109.4 | 190.1 | 2.61 | 57.4 | 1,002 | 14.3 |

- A vector is that list. Its **shape** is (8,): eight entries.
- Forty pumps stacked row on row make a matrix of shape (40, 8).
- In code, both are NumPy **arrays**: numbers of one type, side by side.

#### [day1#dot-product] The dot product multiplies entry by entry and adds up

*The one operation behind the rest*

| Pump | flow | pressure | vibration |
| --- | --- | --- | --- |
| A | 2 | 2 | 1 |
| B | 4 | 4 | 2 |
| C | 2 | -1 | 2 |

Three profiles on a common scale.

- **A · B.** 2×4 + 2×4 + 1×2 = **18**
- **A · C.** 2×2 + 2×(-1) + 1×2 = **4**

> **Two vectors in, one number out:** large when big entries line up in place and sign.

#### [day1#norm] The norm of a vector is the square root of its dot product with itself

*Length*

- **3** |A| = √(4 + 4 + 1)
- **6** |B| = √(16 + 16 + 4)
- **3** |C| = √(4 + 1 + 4)

- It is Pythagoras with more than two sides.
- Doubling every entry doubles the norm: B is A doubled, and 6 is twice 3.

#### [day1#cosine] The cosine similarity is the dot product with both lengths divided out

*Similarity*

```python
cos(a, b) = (a @ b) / (|a| * |b|)
```

| Pair | dot | norms | cosine |
| --- | --- | --- | --- |
| A, B | 18 | 3 × 6 | 1.000 |
| A, C | 4 | 3 × 3 | 0.444 |
| B, C | 8 | 6 × 3 | 0.444 |

- **1**: same direction. **0**: nothing in common. **-1**: opposite.
- It compares the shape of two profiles, not their size.

#### [day1#cosine-vs-distance] Is B like A? Two measures, two answers

*Two questions, two measures*

- **Cosine: the same kind of behaviour?** cos(A, B) = 1.000. B has the same proportions as A, at twice the size.
- **Distance: the same readings?** The norm of the difference: |A - B| = 3, |A - C| = 3.16. B is nearly as far from A as C is.

> **Neither is the right one.** A pump like its neighbours, only more so, is alike by cosine and far by distance.

#### [day1#scale-first] In raw units every pump looks like every other pump

*Comparing pumps*

**0.787 to 1.000** cosines of the 40 pumps in raw units

- A dot product is a sum over channels: the channel with the largest numbers decides it.
- Speed is near 1,000 to 3,000 for every pump; vibration is near 3.
- **Scaling**: subtract the channel's mean, divide by its standard deviation, the typical distance of a reading from that mean.

**-0.936 to 0.998** after scaling each channel

#### [day1#all-pairs] One line of code computes all 1,600 cosines

*From two pumps to forty*

```python
R = Z / np.sqrt((Z * Z).sum(axis=1, keepdims=True))
S = R @ R.T        # (40, 8) @ (8, 40)
```

- Divide each row by its norm: every row now has length 1.
- `R.T` turns rows into columns, so entry (i, j) of `R @ R.T` is row i dotted with row j: their cosine.
- The result has shape (40, 40).

> **Result:** every pump's most similar other pump is of the same kind.

#### [day1#check-cosine] What does the cosine see?

*Checkpoint*

**Question:** Two transfer pumps have scaled profiles u and w, and w is exactly 3 times u on every channel. The maintenance lead asks how similar they are. What do you report?

- A. Cosine 3, because every entry is tripled
- B. Cosine near 0, because the readings are far apart
- C. Cosine 1, and a distance that is not zero
- D. Cosine 1, so the two pumps have the same readings

#### [day1#lab-1-1] Cosine similarity, by hand and for 40 pumps

Lab 1.1 · 25 min

Compute the cosine between three small pump profiles by hand, then between all 40 pumps with one matrix product, and see why the channels are scaled first.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D1_1_cosine_similarity.ipynb)

- [ ] By hand: dot products, norms and cosines of three profiles (H1, H2) (7 min)
- [ ] The same three in array code, checked against your hand values (4 min)
- [ ] A cosine function for any two vectors (4 min)
- [ ] All 40 pumps: a 40 by 40 similarity matrix in one product (6 min)
- [ ] Raw units against scaled channels: which pumps look alike (4 min)
- [ ] ✱ Stretch: Find the pair that cosine calls alike and distance calls far apart

### Session 2: Matrices as transformations

#### [day1#s2] Matrices as transformations

*Session 2*

- Compute a matrix times a vector by hand
- Predict the shape of a product before running it
- Apply scaling and rotation matrices to a table of readings

Course map: Day 1 of 4, session 2 of 4

#### [day1#matrix-times-vector] Each entry of the result is one row of the matrix dotted with the vector

*A matrix acts on a vector*

```text
S = [ 2    0  ]     v = [ 3 ]
    [ 0   0.5 ]         [ 4 ]

S v = [ 2×3 + 0×4   ] = [ 6 ]
      [ 0×3 + 0.5×4 ]   [ 2 ]
```

- Two rows, so two dot products, so two entries.
- The matrix is a rule, a transformation: a vector goes in, another comes out.

#### [day1#scaling-is-units] A scaling matrix multiplies each channel by its own number

*Scaling as a matrix*

- Non-zero entries on the diagonal only. S doubled the first channel and halved the second.
- A change of units is a scaling: bar to kilopascal is a factor of 100 on one channel.
- So is session 1's scaling: one over each channel's standard deviation.

```python
D = np.diag(1 / X.std(axis=0))    # (8, 8)
Z = (X - X.mean(axis=0)) @ D      # (40, 8)
```

> **On the plant.** Speed gets 0.0011 and vibration 1.07: the loud channel shrinks, the quiet one stays.

#### [day1#rotation] A rotation changes the direction of a vector and keeps its length

*A matrix that turns*

```text
R = [ 0  -1 ]      v = [ 3 ]
    [ 1   0 ]          [ 4 ]

R v = [ -4 ]     |R v| = 5 = |v|
      [  3 ]
```

```python
def rotation(degrees):
    t = np.deg2rad(degrees)
    return np.array([[np.cos(t), -np.sin(t)],
                     [np.sin(t),  np.cos(t)]])
```

R is a quarter turn anticlockwise: `rotation(90)`. The general matrix is given, not derived.

#### [day1#products-compose] The product of two matrices does one transformation after the other

*Two rules, one matrix*

```text
M = R S = [ 0  -0.5 ]
          [ 2    0  ]

M v = [ -2 ]   the same as R (S v)
      [  6 ]
```

- Entry (i, j) of R S: row i of R dotted with **column** j of S.
- Read a product from the right: R S means first S, then R.
- **The order matters.** S R is a different matrix.

> **What goes wrong.** A swapped order can run without error and give another answer.

#### [day1#shape-rule] (m, n) @ (n, p) gives (m, p): the inner numbers must agree

*Predict before you run*

| Product | Shapes | Result | In words |
| --- | --- | --- | --- |
| `X @ D` | (40, 8) @ (8, 8) | (40, 8) | every pump, channels rescaled |
| `X @ w` | (40, 8) @ (8,) | (40,) | one weighted sum per pump |
| `X.T @ X` | (8, 40) @ (40, 8) | (8, 8) | channel against channel |
| `R @ V` | (2, 2) @ (240, 2) | error | 2 is not 240 |

> **The habit.** Write the shapes under the product before you run it.

#### [day1#rows-as-readings] Rotating 240 readings by -30 degrees puts a misaligned sensor right

*A sensor at an angle*

| Pump P17, two-axis vibration | spread, axis 1 | spread, axis 2 | axes moving together |
| --- | --- | --- | --- |
| As measured | 2.58 | 1.60 | 3.39 |
| Rotated back by 30 degrees | 2.93 | 0.82 | -0.09 |

- Readings are stored one per **row**, so the matrix goes on the right as its transpose, rows made columns: `V @ R.T`.
- No reading changed its length. The description changed: nearly all the vibration is horizontal.

#### [day1#check-shapes] What comes out?

*Checkpoint*

**Question:** The maintenance lead wants a single health score per pump: a weighted sum of the eight scaled channels. Z has shape (40, 8) and the weights w have shape (8,). What does `Z @ w` return?

- A. A vector of 40 numbers, one score per pump
- B. A (40, 8) matrix, each channel times its weight
- C. A vector of 8 numbers, one total per channel
- D. An error, because the shapes differ

#### [day1#lab-1-2] Scaling and rotation, shape first

Lab 1.2 · 25 min

Scale and rotate a small vector by hand, predict the shape of five products before running them, standardise the pump table with one diagonal matrix and rotate a misaligned vibration sensor back into place.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D1_2_scaling_rotation.ipynb)

- [ ] By hand: a scaling and a rotation applied to one vector (H3, H4) (6 min)
- [ ] Predict five shapes, then run them (5 min)
- [ ] A diagonal scaling matrix that standardises eight channels (6 min)
- [ ] A rotation matrix that undoes a sensor mounted at an angle (6 min)
- [ ] Scale then rotate, as one matrix (2 min)
- [ ] ✱ Stretch: Find the mount angle yourself from the readings

### Session 3: Loops versus vectorised code

#### [day1#s3] Loops versus vectorised code

*Session 3*

- Count the multiplications and additions of a matrix product
- Explain why an array expression runs faster than the same loop
- Predict the shape that broadcasting gives

Course map: Day 1 of 4, session 3 of 4

#### [day1#count-operations] How much arithmetic is in one matrix product?

*What a product costs*

- **(2, 3) @ (3, 2).** 4 entries × 3 = **12** multiplications
  4 entries × 2 = **8** additions

- An (m, n) by (n, p) product has m × p entries.
- Each is a dot product of n pairs: n multiplications, n - 1 additions.
- In all, **m × n × p** multiplications: floating-point operations, arithmetic on numbers with a decimal point.

#### [day1#cubic-growth] How much more work when both matrices double in size?

*Growth*

| Item | Value |
| --- | --- |
| n = 40 | 64,000 |
| n = 80 | 512,000 |
| n = 160 | 4,096,000 |

Multiplications for two (n, n) matrices: n × n × n. Large AI systems do products like these billions of times.

#### [day1#same-count] The same count of operations runs hundreds of times faster as an array expression

*Loop against array*

| n | multiplications | three loops, seconds | `A @ B`, seconds | ratio |
| --- | --- | --- | --- | --- |
| 40 | 64,000 | 0.013 | 0.0002 | 58 |
| 80 | 512,000 | 0.093 | 0.0002 | 410 |
| 160 | 4,096,000 | 0.635 | 0.0019 | 330 |

> **Read the ratio, not the seconds.** Timings vary by machine and run; the gap of two orders of magnitude does not.

#### [day1#why-faster] Vectorising, writing a loop as one array expression, moves the loop out of Python

*Who runs the loop*

- **A Python loop.** Every step looks up an object, checks its type and makes a new number; the arithmetic is a small part.
- **An array expression.** The numbers sit side by side in memory, all of one type. A compiled loop walks over them.

> **The rule.** If you are writing `for` over the entries of an array, look for the array expression that says the same thing.

#### [day1#broadcasting] Broadcasting repeats the smaller array until the shapes match

*Arithmetic between different shapes*

```python
X.shape                  # (40, 8)
X.mean(axis=0).shape     # (8,)
Xc = X - X.mean(axis=0)  # (40, 8)
```

- Each number of a shape counts entries along one **axis**. NumPy lines shapes up from the **last** axis: 8 against 8.
- The missing axis is filled by repeating: the eight means are used for all 40 rows.
- One line replaces a double loop over 320 entries.

#### [day1#broadcast-fails] (40, 8) minus (40,) fails: the last axes are 8 and 40

*When broadcasting fails*

```python
X - X.mean(axis=1)
# ValueError: operands could not be broadcast
# together with shapes (40,8) (40,)

X - X.mean(axis=1, keepdims=True)   # (40, 1): works
```

- One mean per pump has shape (40,). Lined up from the last axis, 40 meets 8.
- `keepdims=True` keeps an axis of length 1, and an axis of length 1 always stretches.

> **Worse than an error.** With a square table, the wrong axis broadcasts silently and subtracts the wrong means.

#### [day1#check-vectorise] What changed?

*Checkpoint*

**Question:** The junior analyst replaces a triple loop that multiplies two (160, 160) matrices with `A @ B`. The run time falls from 0.6 seconds to 0.002. What changed?

- A. The number of multiplications fell by a factor of 300
- B. The result became an approximation of the product
- C. Broadcasting skipped the entries that repeat
- D. The same arithmetic now runs in a compiled loop

#### [day1#lab-1-3] A loop against a vectorised product

Lab 1.3 · 25 min

Count the floating-point operations of a small product by hand, write the product as three loops, time it against the array operator and confirm that both do the same number of operations.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D1_3_loop_vs_vectorised.ipynb)

- [ ] By hand: the operations of one small product, and a broadcast shape (H5) (5 min)
- [ ] The product as three loops, with an operation counter (7 min)
- [ ] Time the loop against the array operator at three sizes (7 min)
- [ ] Broadcasting: centre eight channels without a loop (6 min)
- [ ] ✱ Stretch: Time a loop over rows only, between the two extremes

### Session 4: Rank and redundant sensors

#### [day1#s4] Rank and redundant sensors

*Session 4*

- Explain rank as the number of independent columns
- Compute the rank of a small matrix by hand
- Find which sensor tags are combinations of others, and which

Course map: Day 1 of 4, session 4 of 4

#### [day1#linear-combination] A linear combination is a weighted sum of columns

*A column built from others*

- Multiply each column by a number, add them up: that is all.
- A differential pressure is one: `dp = 1 × discharge - 1 × suction`.
- So is a unit conversion: a column in kilopascal is 100 times the column in bar.

- **Why it matters.** A column that is a combination of others carries no information of its own. A fit given both can behave worse.

#### [day1#independence] Columns are independent when none is a combination of the others

*Does this column add anything?*

```text
T = [ 1  2  3 ]
    [ 2  4  6 ]
    [ 1  0  1 ]
```

- Row 2 is twice row 1.
- Column 3 is column 1 plus column 2.
- Only **two** rows, and only two columns, say something of their own.

#### [day1#rank] The rank is the number of independent columns

*One number for it*

- **2** rank of T: three columns, one relation
- **10** the most a (720, 10) log can have
- **8** rank of the hourly log of train A, one process line

- Counting independent rows gives the same number.
- Each independent relation between columns lowers the rank by one.

#### [day1#which-columns] The rank says how many columns are redundant, not which

*Finding the relations*

- Try to write each tag (a column) as a combination of the other nine.
- Look at the **leftover**: the tag minus its best combination.
- A leftover of zero: the tag is in an exact relation.

| Tag | largest leftover |
| --- | --- |
| flow_m3h | 28.1 |
| bearing_temp_c | 4.02 |
| discharge_bar | 0.0000000000002 |
| current_a | 0.00000000000004 |

#### [day1#algebra-vs-plant] The algebra finds the relation; the plant says which tag is the computed one

*Algebra and the plant*

- **What the coefficients say.** `dp_bar = discharge_bar - suction_bar`
  `power_kw = 9.374 × current_a`
- **What they cannot say.** `suction_bar = discharge_bar - dp_bar` fits just as exactly. Which of the three is the derived tag is a fact about the plant.

> **Ask the person who knows the instruments.** A result of the mathematics is a question for the domain as often as an answer.

#### [day1#tolerance] On a computer, "zero" is any number smaller than a tolerance you choose

*Numbers in a computer*

- A float carries about 16 significant digits: an exact relation leaves a leftover near 1e-13 (10⁻¹³), not 0.
- Round the log to two decimals and the rank reports **10**.
- The relations are still there, nearly: two singular values of 0.08 where the next is 4.1.

- **Singular values, in one line.** How much the table stretches along each of ten directions. Near zero: a direction the table does not really have.

#### [day1#check-rank] How many tags can go?

*Checkpoint*

**Question:** A log from another train has 12 tags and rank 9. A fit of each tag on the others shows seven tags with no leftover. How many tags can the instrumentation engineer drop without losing information?

- A. Seven, the tags with no leftover
- B. Three, one from each relation
- C. Nine, the rank of the log
- D. None, the tags are all exact

#### [day1#lab-1-4] The two redundant sensors

Lab 1.4 · 25 min

Find the rank of a 3 by 3 matrix by hand, then find the two tags among the ten of the hourly log that are linear combinations of others and write each relation as an equation.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D1_4_rank_redundant_sensors.ipynb)

- [ ] By hand: the rank of a 3 by 3 matrix (H6) (5 min)
- [ ] The rank of the hourly log: ten columns, how many independent (4 min)
- [ ] Regress each tag on the other nine: which have no residual (8 min)
- [ ] Read the two relations from the coefficients (5 min)
- [ ] Drop the two derived tags and check the rank again (3 min)
- [ ] ✱ Stretch: Round the log to two decimals and see what the rank reports

#### [day1#wrap-up] What to keep

*Day 1 in three lines*

- **One operation.** The dot product. Norms, cosines and every matrix product are built from it.
- **Shapes first.** (m, n) @ (n, p) gives (m, p). Predict the shape, then run the code.
- **Information is counted.** The rank says how many columns say something of their own, with a tolerance.

> **Keep your paper:** the six hand problems are the evidence for the first outcome.

#### [day1#next] Day 2 · Structure and fit

*Tomorrow*

The best line through 90 days of energy and flow, what breaks it, and the directions in which pumps differ most.

- Bring paper again: every lab starts by hand.
- Reread step 3 of lab 1.4: tomorrow opens its fitting function.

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

Course map: Day 2 of 4, session 1 of 4

#### [day2#best-line-question] How much energy does one more thousand cubic metres of water cost?

*The plant manager's question*

- 90 days of plant flow and energy: 90 points.
- A line through them is our **model**: energy ≈ w0 + w1 × flow.
- The slope w1 is the answer the plant manager wants.
- No line passes through 90 points. Which one is **best**?

- **The data.** Flow 5.5 to 14.5 thousand m³ a day; energy in MWh a day. Synthetic.

> **Recap.** In y = m x + c, m is the **slope**, rise over run, and c the **intercept**, where the line meets the vertical axis.

#### [day2#residuals-squared] Least squares picks the line with the smallest sum of squared leftovers

*What best means*

- A residual is what the line leaves over on one day: r = E - (w0 + w1 q).
- Square each residual, add them up, make the sum as small as possible.
- Squares punish one large miss more than two small ones, and give a formula.

| Day | flow q | energy E |
| --- | --- | --- |
| 1 | 6 | 27 |
| 2 | 8 | 36 |
| 3 | 10 | 50 |
| 4 | 12 | 64 |

#### [day2#normal-equations] The best line solves two equations of five sums, the normal equations

*The formula*

```text
  n  × w0 + Σq  × w1 = ΣE
  Σq × w0 + Σq² × w1 = ΣqE

  4 w0 +  36 w1 =  177
 36 w0 + 344 w1 = 1718
```

- **Slope.** w1 = **6.25**
- **Intercept.** w0 = **-12**

> **Recap.** **Σ** means "add them all up".

#### [day2#design-matrix] In matrix form, the normal equations are one line

*In code*

```python
X = np.column_stack([np.ones(n), q])   # (n, 2)
w = np.linalg.solve(X.T @ X, X.T @ y)
```

```text
X.T @ X = [  4   36 ]    X.T @ y = [  177 ]
          [ 36  344 ]              [ 1718 ]
```

- X, the **design matrix**, has a column of ones for the intercept. `X.T @ X` and `X.T @ y` hold your five sums.
- More inputs, more columns; the code stays one line.

#### [day2#orthogonal-residuals] The residuals are at a right angle to every input column

*The signature of a best fit*

| q | E | fitted | residual r | q × r |
| --- | --- | --- | --- | --- |
| 6 | 27 | 25.5 | 1.5 | 9 |
| 8 | 36 | 38 | -2 | -16 |
| 10 | 50 | 50.5 | -0.5 | -5 |
| 12 | 64 | 63 | 1 | 12 |
|  |  | sum | 0 | 0 |

- Σr = 0: r dotted with the ones column is 0, so they are orthogonal.
- Σ(q × r) = 0: and to the flow column.
- In code, `X.T @ r` is zero: nothing the inputs could explain is left.

The fitted values are the projection of E: the closest point the columns reach.

#### [day2#plant-fit] On 90 days: about 7 MWh for each extra thousand cubic metres

*The plant's line*

- **6.95** slope, MWh per thousand cubic metres a day
- **-19.0** intercept, MWh

> **Do not read the intercept.** A plant that pumps nothing does not produce 19 MWh. The line is fitted on flows from 5.5 to 14.5 and says nothing outside them.

#### [day2#residuals-bend] Orthogonal is not patternless: the residuals bend

*What the line misses*

Figure: Residual in MWh against flow in thousand cubic metres a day, 90 days.

- Mean residual on the low, middle and high thirds of flow: **+0.76, -1.59, +0.83**.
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

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_1_normal_equations.ipynb)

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

Course map: Day 2 of 4, session 2 of 4

#### [day2#two-meters] The plant has two flow meters, so why not use both?

*A reasonable idea*

- **0.99992** correlation of meters A and B; at 1, two readings move in exact step
- **0.025** mean difference, on flows near 10

- Day 1: an **exact** combination lowers the rank, and you remove the column.
- Today: a **near** copy. The rank is full, the fit runs, no error appears.

#### [day2#hand-swing] What do two nearly equal equations pin down?

*By hand*

```text
w1 +      w2 = 2
w1 + 1.01 w2 = 2.01

w1 +      w2 = 2
w1 + 1.01 w2 = 2.02
```

- One number moved by half a percent.
- The answer moved from (1, 1) to (0, 2).
- In both, w1 + w2 = 2.

#### [day2#coefficients-swing] The two meters' coefficients, fitted on each half of the data

*Two halves of the data*

| Fit on | intercept | meter A | meter B | A + B |
| --- | --- | --- | --- | --- |
| days 1 to 45 | -16.86 | -14.46 | 21.16 | 6.70 |
| days 46 to 90 | -21.13 | 10.35 | -3.17 | 7.18 |
| change |  | +24.81 | -24.33 | +0.48 |

> **What goes wrong.** The coefficients change sign: "meter B drives energy use and meter A reduces it" is written from noise.

#### [day2#prediction-stable] The prediction stays put while the coefficients swing

*What the data do determine*

- **50.13** MWh predicted at a flow of 10, first fit
- **50.64** MWh predicted at a flow of 10, second fit

- If you only **predict**, near-copies among the inputs do little harm.
- If you **explain**, reading each coefficient as one input's effect, they make the reading worthless.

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
- A condition number of a million leaves about ten good digits of sixteen.
- **Never compare floats with ==.** Use a tolerance.

#### [day2#cures] Three cures for inputs that say the same thing

*What to do about it*

- **Drop one.** Keep meter A. The slope is near 7 again and means something.
- **Combine them.** Fit on the average of the two meters: 6.70 and 7.18 on the two halves.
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

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_2_collinear_sensors.ipynb)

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

Course map: Day 2 of 4, session 3 of 4

#### [day2#covariance] Covariance is the average product of two channels, each minus its mean

*Do two channels move together?*

- Subtract each channel's mean. Multiply pump by pump. Add up, divide by n - 1.
- **Positive**: when one is above its mean, so is the other.
- **Negative**: one above, the other below.
- A channel with itself: its variance.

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

> **Seen twice today:** `X.T @ X` in the review question and the normal equations.

#### [day2#directions-hand] Some directions come back from the covariance matrix unchanged, only stretched

*By hand, four points*

```text
C = [ 3.33  2    ]
    [ 2     3.33 ]

C (1,  1) = 5.33 × (1,  1)
C (1, -1) = 1.33 × (1, -1)
```

- Such a direction is an eigenvector; its stretch factor is its eigenvalue.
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

*Share of the variation*

| Item | Value |
| --- | --- |
| Component 1 | 72.4% |
| Component 2 | 16.6% |
| Component 3 | 7.9% |
| Components 4 to 8 | 3.1% |

Each share is an eigenvalue divided by the sum of all eight. Eight channels do not hold eight independent stories: power follows flow and pressure, current follows power.

#### [day2#pca-plot] Forty pumps on the first two components

*Reading the plot*

Figure: Component 1 across, component 2 up. Squares: high-pressure. Circles: intake. Triangles: transfer.

- **Component 1** separates the high-pressure pumps: pressure, power and speed against flow.
- **Component 2** is wear: running hours and vibration.
- **P22** is a high-pressure pump far up the wear axis: 41 thousand hours, 7.1 mm/s.

#### [day2#what-two-miss] A two-component plot shows the two largest differences, not all of them

*Reading with care*

- Intake and transfer pumps overlap in the plot.
- They differ on **component 3**, flow against current: means -0.89 and +1.01.
- The sign of a component is arbitrary: a mirrored plot says the same thing.

- **The singular value decomposition, in brief.** Libraries compute components from the singular values of Z: each squared and divided by n - 1 is an eigenvalue.

#### [day2#check-pca] What does the first component describe?

*Checkpoint*

**Question:** On another plant's scaled pump table the first component carries 60% of the variance and weighs heavily on vibration, bearing temperature and running hours. What is it?

- A. The vibration channel, the most variable sensor
- B. The group of worn pumps
- C. The direction along which pumps differ most, here a mix that reads as wear
- D. A split of the pumps into 60% and 40%

#### [day2#lab-2-3] Eight channels to two components

Lab 2.3 · 25 min

Find the principal directions of four points by hand, then reduce the eight channels of the 40 pumps to two components, plot the pumps and name what the plot shows.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_3_principal_components.ipynb)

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

Course map: Day 2 of 4, session 4 of 4

#### [day2#text-as-vector] An embedding turns a sentence into a row of numbers

*From readings to sentences*

- A language model, a program trained on much text, turns a text into a vector: here 384 numbers, its **dimensions**.
- Texts with a similar meaning point in a similar direction.
- Thirty notes become a (30, 384) matrix: the pump table, with sentences for pumps.

- **In this lab.** The vectors are **supplied**, computed once with a small open multilingual model. The lab calls no model.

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

*One query*

| Score | Note | Language | Topic |
| --- | --- | --- | --- |
| 0.72 | N05 · Reverse-osmosis membranes fouled; chemical cleaning carried out. | English | membrane |
| 0.55 | N06 · انسداد أغشية التناضح العكسي؛ تم إجراء التنظيف الكيميائي. | Arabic | membrane |
| 0.49 | N24 · أعشاب بحرية تسد مصفاة المأخذ؛ نظف الغواصون المصفاة. | Arabic | intake |

- An English query reaches an Arabic note it shares no word with.
- The Arabic note says the same as N05 and scores 0.17 lower.

#### [day2#six-queries] A ranking is a list of candidates, not an answer

*Six queries*

- **6 of 6** queries with the wanted topic in the top three
- **5 of 6** queries with the wanted topic ranked first

> **The miss.** «تسريب ماء من المضخة» (water leaking from the pump) puts a note on the conductivity of the product water first, 0.77, and the seal note second, 0.61. Both are about water.

#### [day2#language-gap] The same sentence in two languages has a cosine of 0.68, not 1

*Measuring the gap*

- **0.68** a note against its translation, mean of 15 pairs
- **0.45 to 0.89** the weakest and the strongest pair
- **0.31** two notes on different topics, same language

- Meaning is in the vectors: 0.68 is far above 0.31.
- So are language and wording: some notes rank lower for how they are written.

#### [day2#inherit] Embeddings carry the habits and biases of their training text

*Responsible use*

- Which languages and dialects the model saw much of, and which little.
- Which words it saw together: an association in the text becomes closeness in the vectors.

- **What to do.** Measure before you rely on it: pairs that should be close and pairs that should not, in every language your users write.

#### [day2#same-algebra] Inside a language model the work is the same: matrix products on vectors

*Where this goes*

- **Tokens as vectors.** Each token, a piece of text, is looked up as a row of a large matrix.
- **Layers as matrices.** Each layer, one stage of the model, multiplies, adds and compares with dot products.
- **Scores as dot products.** The score of each possible next token is one more dot product. Day 4 turns scores into probabilities.

#### [day2#check-embeddings] Why did the search miss it?

*Checkpoint*

**Question:** A technician writes a note in Gulf dialect about a leaking seal. An engineer searches in English for "seal leak" and the note comes ninth, below eight English notes on other faults. What is the most likely reason?

- A. The cosine was computed wrongly
- B. The model places this dialect far from English text of the same meaning
- C. The search needs a shared word, and this note has none
- D. The vectors have too few dimensions

#### [day2#lab-2-4] Ranking maintenance notes with supplied embeddings

Lab 2.4 · 25 min

Rank three toy notes against a query by hand, then rank 30 short Arabic and English maintenance notes against six queries with supplied embeddings, and measure how much the language of a note moves its score.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_4_embedding_ranking.ipynb)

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
- Day 3 starts from the slope of a straight line.

## Day 3: Gradients

How a model finds its parameters: slopes, the chain rule and many small steps downhill

#### [day3#title] Gradients

*SDAIA Academy · Mathematics for Machine Learning: Vectors, Gradients and Probability*

Day 3: How a model finds its parameters: slopes, the chain rule and many small steps downhill

Data & AI Foundations Track · 4 teaching days + capstone day · 4 sessions · 4 labs · FN-103

#### [day3#agenda] Gradients

*Today*

- **Session 1 · Derivatives as local slopes**: The derivative as the slope at a point, partial derivatives, and what a computer can measure of them
- **Session 2 · The chain rule on a graph**: A computation drawn as a graph, and the chain rule applied to it from the end back to the start
- **Session 3 · Gradient descent**: Repeat a small step against the gradient; the step size decides whether it crawls, converges or blows up
- **Session 4 · Penalties and their effect**: A penalty on the size of the coefficients, what it buys and costs, and the shape of the loss it leaves

#### [day3#review-day2] What did the fit leave over?

*Review of Day 2*

**Question:** The junior analyst fitted a straight line of energy against flow by least squares. The residuals average +0.76 at low flow, -1.59 in the middle and +0.83 at high flow. What should she do next?

- A. Rerun the fit, because the solver made an error
- B. Remove the days with the largest residuals
- C. Change the model, because the data bend and a line cannot
- D. Nothing, because the residuals sum to zero

### Session 1: Derivatives as local slopes

#### [day3#s1] Derivatives as local slopes

*Session 1*

- Compute a derivative by hand and by finite differences
- Explain why the step can be too large and too small
- Compute the two partial derivatives of a two-parameter model

Course map: Day 3 of 4, session 1 of 4

#### [day3#slope-of-curve] A line has one slope; a curve has a slope at every point

*From a line to a curve*

- Yesterday's line: about 7 MWh per thousand cubic metres, everywhere.
- The plant's curve, E(q) = 14 + 0.35 q², gets steeper as the flow rises.
- The derivative E'(q) is the slope of the curve at the flow q: the slope of the line that just touches it there. Finding it is **differentiating**.

| flow q | slope E'(q) = 0.7 q |
| --- | --- |
| 6 | 4.2 |
| 10 | 7.0 |
| 14 | 9.8 |

#### [day3#three-rules] Three rules differentiate every model of this week

*All the calculus this course needs*

- **Powers.** The derivative of q² is 2q. Of q it is 1. Of a constant, 0.
- **Sums and factors.** Differentiate term by term; a constant factor stays. So 2 + 1.5 q² gives 3q.
- **Chains.** A function of a function: multiply the slopes. Session 2.

> **By hand in lab 3.1.** E(q) = 2 + 1.5 q², so E'(q) = 3q and E'(3) = 9.

#### [day3#finite-difference] A finite difference estimates the slope from two nearby points

*How a computer measures a slope*

```python
def forward(f, q, h):
    return (f(q + h) - f(q)) / h

def central(f, q, h):
    return (f(q + h) - f(q - h)) / (2 * h)
```

| E(q) = 2 + 1.5 q² at q = 3 | estimate | error |
| --- | --- | --- |
| forward, h = 1 | 10.5 | 1.5 |
| forward, h = 0.1 | 9.15 | 0.15 |
| exact | 9 | 0 |

Ten times smaller step, ten times smaller error. No formula for the derivative is needed: only the function.

#### [day3#two-errors] How small should the step be?

*Choosing the step*

Figure: Error of the estimate of E'(10) against the step h. Both axes are logarithmic: equal distances are equal ratios.

- **Too large**: the curve bends inside the step, a **truncation error** that shrinks with h.
- **Too small**: E(q + h) and E(q) share nearly all 16 digits; the difference is rounding noise over a tiny h.
- Forward: best near h = 1e-7, error 6e-8.

#### [day3#partial-derivative] A partial derivative moves one input and holds the others still

*More than one input*

- The model's parameters a and b set its curve: a + b q². Its loss L(a, b) is the mean squared residual over the 90 days.
- L has two inputs, so two slopes: ∂L/∂a and ∂L/∂b.
- Stacked into a vector they are the gradient. It points where the loss rises fastest.

| At a = 10, b = 0.30 | value |
| --- | --- |
| loss | 89.26 |
| ∂L/∂a | -18.22 |
| ∂L/∂b | -2,083 |

> **Read the signs.** Both are negative: raising a or b lowers the loss from here.

#### [day3#what-is-varied] To fit a model, differentiate the loss with respect to the parameters

*A change of question*

- **The engineer's derivative.** E'(q): how energy changes with **flow**. The parameters a and b are fixed; the flow moves.
- **The learner's derivative.** ∂L/∂a, ∂L/∂b: how the **error** changes with the parameters. The data are fixed; a and b move.

Same rules, different question. From here to the end of the day, the data stay still and the parameters move.

#### [day3#check-step-size] Why did the smaller step do worse?

*Checkpoint*

**Question:** The junior analyst checks a derivative whose exact value is 7. A forward difference gives 7.0000006 with h = 1e-8 and 6.9996 with h = 1e-11. Why is the smaller step worse?

- A. The two function values agree in nearly all their digits, so their difference is mostly rounding
- B. The curve bends more inside a smaller step
- C. The forward difference is only valid for steps above 1e-8
- D. The step is too small to be stored as a float

#### [day3#lab-3-1] Analytic against finite-difference derivatives

Lab 3.1 · 25 min

Differentiate the energy model by hand at one flow, then compare forward and central finite differences with the analytic value across five step sizes and find where each is most accurate.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D3_1_finite_differences.ipynb)

- [ ] By hand: the derivative at one point and two forward differences (6 min)
- [ ] The analytic derivative and a forward difference in code (5 min)
- [ ] Five step sizes: the error table (6 min)
- [ ] The central difference, and why it is better (5 min)
- [ ] Partial derivatives of the loss by finite differences (3 min)
- [ ] ✱ Stretch: Check your hand derivative with a symbolic algebra system

### Session 2: The chain rule on a graph

#### [day3#s2] The chain rule on a graph

*Session 2*

- Draw a computation as a graph and run it forward
- Trace one backward pass by hand
- Check a hand gradient against finite differences and automatic differentiation

Course map: Day 3 of 4, session 2 of 4

#### [day3#computation-as-graph] A loss is a chain of small steps, drawn as a computational graph

*One day of the model, step by step*

1. **u = q²** square the flow
2. **v = b × u** the part that grows
3. **p = a + v** predicted energy
4. **r = p - E** the residual
5. **L = r²** the loss

- The **leaves** are what goes in: the data q and E, the parameters a and b.
- Every box is one operation you can differentiate with the three rules.

#### [day3#forward-pass] The forward pass computes each box from the ones before it

*Forward*

**u = 9** 3² → **v = 13.5** 1.5 × 9 → **p = 15.5** 2 + 13.5 → **r = -4.5** 15.5 - 20 → **L = 20.25** (-4.5)²

One day: flow q = 3, measured energy E = 20, parameters a = 2 and b = 1.5.

The model predicts 15.5 where 20 was measured.

#### [day3#chain-rule] Along a chain, slopes multiply

*The rule*

- If r changes 1 for each unit of p, and L changes 2r for each unit of r, then L changes 2r × 1 for each unit of p.
- Each box knows only its **local slope**: how its output moves with each input.
- The chain rule: the slope of the loss for anything is the product of the local slopes on the path to it.

| Box | Local slopes |
| --- | --- |
| L = r² | dL/dr = 2r |
| r = p - E | dr/dp = 1 |
| p = a + v | dp/da = 1, dp/dv = 1 |
| v = b × u | dv/db = u, dv/du = b |

#### [day3#backward-pass] The backward pass starts at the loss and multiplies its way to the leaves

*Backward*

**dL/dL = 1** start → **dL/dr = -9** 1 × 2r → **dL/dp = -9** -9 × 1 → **dL/dv = -9** -9 × 1 → **dL/db = -81** -9 × u

- At the box p = a + v the value -9 also goes to the leaf a: **dL/da = -9**.
- dL/db is nine times dL/da, because b is multiplied by u = 9 on its way to the loss.

#### [day3#tape] The bookkeeping is mechanical, so a program does it

*Gradients in code*

```python
def __mul__(self, other):
    return Var(self.value * other.value,
               [(self, other.value), (other, self.value)])

def backward(self):
    ...
    for node in reversed(order):
        for parent, slope in node.inputs:
            parent.grad += node.grad * slope
```

- Each value remembers its inputs and the local slope to each.
- `backward` walks from the loss to the leaves and multiplies: your arrows.
- About 30 lines. You write the rule for × and for the square.

#### [day3#autodiff] Automatic differentiation gives every gradient in one backward walk

*The chain rule in code*

```python
import jax, jax.numpy as jnp

def model_loss(w):
    return (w[0] + w[1] * 3.0 ** 2 - 20.0) ** 2

jax.grad(model_loss)(jnp.array([2.0, 1.5]))
# [ -9. -81.]
```

| Route | dL/da | dL/db |
| --- | --- | --- |
| by hand | -9 | -81 |
| finite differences | -9.0000 | -81.0000 |
| your code | -9.0 | -81.0 |
| a library | -9.0000 | -81.0000 |

> **Why it matters.** Finite differences cost two loss evaluations per parameter; one backward walk serves a million. Training a **neural network**, a model of many layers, rests on this backward walk, there called backpropagation.

#### [day3#check-chain] What goes back along the arrow?

*Checkpoint*

**Question:** On another day the forward pass gives u = 16 and r = -4, with the same graph. What is dL/db?

- A. -8
- B. -64
- C. -12
- D. -128

#### [day3#lab-3-2] One backward pass by hand

Lab 3.2 · 25 min

Draw the graph of the two-parameter energy model for one day, pass values forward and partial derivatives backward by hand, then check them with finite differences, with a small tape you complete and with an automatic differentiation library.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D3_2_backward_pass.ipynb)

- [ ] By hand: draw the graph, forward values, then every partial derivative (9 min)
- [ ] Check the two gradients with finite differences (4 min)
- [ ] Complete a small tape: the backward rule of two operations (7 min)
- [ ] The same gradient from an automatic differentiation library (5 min)
- [ ] ✱ Stretch: Add a second day to the loss and trace how the gradients add

### Session 3: Gradient descent

#### [day3#s3] Gradient descent

*Session 3*

- Carry out gradient descent steps by hand
- Implement gradient descent for a two-parameter model
- Identify a step size that is too small or too large from the loss curve

Course map: Day 3 of 4, session 3 of 4

#### [day3#downhill] The gradient points uphill, so step the other way

*The idea*

- Picture the loss as a landscape over the parameters. You stand somewhere on it, in fog.
- The gradient tells you which way is up, where you stand.
- Take a small step the opposite way. Measure the gradient again. Repeat.

```python
for _ in range(steps):
    w = w - rate * gradient(w)
```

> **That is the whole algorithm,** gradient descent. The step size `rate` is the learning rate.

#### [day3#one-parameter] On L(w) = (w - 3)², each step multiplies the distance to 3 by 1 - 2 × rate

*By hand*

| Step size | start | after 1 step | after 2 steps | factor |
| --- | --- | --- | --- | --- |
| 0.1 | 0 | 0.6 | 1.08 | 0.8: steady |
| 0.5 | 0 | 3 | 3 | 0: there in one step |
| 1.1 | 0 | 6.6 | -1.32 | -1.2: overshoots, farther each time |

The update is w ← w - rate × 2 (w - 3). The lowest point is w = 3.

#### [day3#scale-the-input] Scale the input, or the valley is too narrow to walk

*Before descending*

- Raw q² runs from 30 to 210. The loss is then a hundred times steeper along b than along a.
- A rate small enough for the steep side crawls along the flat one.
- Scaled to mean 0 and spread 1, both directions are equally steep.

| Input | rate | steps | loss |
| --- | --- | --- | --- |
| raw q² | 0.3 | 5 | 1.7e42 |
| raw q² | 0.00005 | 200,000 | 1.556 |
| scaled | 0.3 | 10 | 1.468 |

#### [day3#three-curves] Three learning rates draw three shapes of loss curve

*Loss curves*

Figure: Loss against step, 60 steps; on the logarithmic vertical axis each mark is ten times the one below. Energy curve of the plant, 90 days.

| rate | step 0 | step 10 | step 59 |
| --- | --- | --- | --- |
| 0.005 | 2,760 | 2,258 | 844 |
| 0.3 | 2,760 | 1.468 | 1.468 |
| 1.05 | 2,760 | 18,560 | 211 million |

#### [day3#reading-curves] The loss curve tells you what is wrong with the step size

*Three shapes to recognise*

- **Still sloping down.** Rate 0.005: the loss falls and has not flattened when the steps run out. Too small, or too few steps.
- **Falls, then flat.** Rate 0.3: at the floor within ten steps. Good. The floor, 1.468, is the noise.
- **Rising.** Rate 1.05: every step overshoots and lands higher. Too large: lower it first.

> **The floor is not zero.** A loss of 1.468 is a typical miss of 1.21 MWh a day: what no curve of this form can explain.

#### [day3#same-answer] Descent arrives where the normal equations said it would

*Descent against the formula*

- **13.77 + 0.3513 q²** fitted by gradient descent at rate 0.3, in the plant's units
- **14 + 0.35 q²** what the synthetic data were made with

- This model is linear in a and b, so Day 2's formula gives the same answer in one step.
- Descent is for the models with no formula: it needs only a loss and its gradient.

#### [day3#check-loss-curve] What does this curve say?

*Checkpoint*

**Question:** The junior analyst fits the energy curve of another plant. The loss at steps 0, 20, 40 and 60 reads 3,100, 2,400, 1,900 and 1,500, and she knows the floor is near 2. What should she try first?

- A. A smaller learning rate, because the run is unstable
- B. A larger learning rate, because the loss is falling slowly and steadily
- C. Nothing, because the loss is falling
- D. A different model, because 1,500 is a poor fit

#### [day3#lab-3-3] Three learning rates, three loss curves

Lab 3.3 · 25 min

Take gradient descent steps on a one-parameter loss by hand at three step sizes, then fit the plant's energy curve with three learning rates, plot each loss curve and write one line on what each shows.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D3_3_gradient_descent.ipynb)

- [ ] By hand: two steps at each of three step sizes (6 min)
- [ ] The loss and its gradient for the energy curve (5 min)
- [ ] The descent loop (5 min)
- [ ] Three learning rates: plot and read each loss curve (6 min)
- [ ] Compare with the least-squares answer (3 min)
- [ ] ✱ Stretch: Skip the scaling of the input and find a learning rate that still works

### Session 4: Penalties and their effect

#### [day3#s4] Penalties and their effect

*Session 4*

- Explain what a penalty on coefficient size does to a fit
- Add a penalty to a loss and to its gradient
- Measure the effect of the penalty on the fit and on the coefficients

Course map: Day 3 of 4, session 4 of 4

#### [day3#penalty-idea] A penalty makes large coefficients cost something

*Changing what "best" means*

```text
J(w) = fit error + λ × size of w

J(w) = mean(r²) + λ (w1² + w2²)
```

- The loss now has two parts that pull against each other.
- λ (lambda) sets the exchange rate: how much fit you give up for smaller coefficients.
- λ = 0 is plain least squares.

#### [day3#shrinkage-hand] With one coefficient, the penalty shrinks 3 to 3 / (1 + λ)

*By hand*

| λ | best w | fit part (w - 3)² |
| --- | --- | --- |
| 0 | 3 | 0 |
| 0.5 | 2 | 1 |
| 2 | 1 | 4 |

J(w) = (w - 3)² + λ w². Its slope is 2 (w - 3) + 2 λ w; set to zero, w = 3 / (1 + λ).

> **The trade, in one table.** A penalty buys a smaller coefficient and pays in fit.

#### [day3#penalty-on-meters] A small penalty removes the arbitrary split and costs almost no fit

*The two meters again*

| λ | meter A | meter B | A + B | fit error, MWh |
| --- | --- | --- | --- | --- |
| 0 | -12.58 | 27.42 | 14.84 | 2.119 |
| 0.01 | 7.22 | 7.55 | 14.77 | 2.135 |
| 0.1 | 7.05 | 7.08 | 14.13 | 2.248 |
| 1 | 4.95 | 4.95 | 9.89 | 5.388 |

- λ = 0.01: the split becomes even, the sum and the fit barely move. What was removed was noise.
- λ = 1: the sum itself shrinks by a third and the fit error more than doubles. Now the real effect is being shrunk.

#### [day3#flat-valley] Near-copies make a valley with a flat floor; a penalty tilts it

*The same problem as a landscape*

- Raise one meter's coefficient and lower the other's: the loss hardly changes. The floor is flat that way.
- Least squares picks the lowest point of an almost level floor, wherever the noise put it. Descent crawls.
- A penalty tilts the floor towards small coefficients: one clear lowest point, reached quickly.

- **Day 2 called it.** A condition number of 156.6. Day 3 calls it a flat valley: one fact about the inputs.

#### [day3#convexity] Does descent always find the lowest point?

*One valley or several*

- **Convex: one valley.** Every loss of this week so far, with or without the penalty. From any start, descent with a sensible rate reaches the same lowest point.
- **Not convex: several valleys.** f(w) = w⁴ - 3w² + w. From -2 descent ends at w = -1.30 with f = -3.51. From +2 it ends at w = 1.13 with f = -1.07: a local minimum.

Descent sees only the slope where it stands. Neural network losses are not convex: the start and the step change where you end.

#### [day3#choosing-lambda] The penalty strength is a choice, and the data used to fit cannot make it

*A dial you must defend*

- On the data you fit, the fit error is always lowest at λ = 0: the two-meter table says so.
- The honest test is data the fit has not seen: fit on days 1 to 45, measure on days 46 to 90.
- Choose the λ that predicts the unseen days best, and report how you chose.

> **Carry this forward.** Holding data back to choose a setting is a central habit of building models.

#### [day3#check-penalty] What did the penalty cost?

*Checkpoint*

**Question:** Raising λ from 0.1 to 1 moves the two coefficients from 7.05 and 7.08 to 4.95 and 4.95, and the fit error from 2.25 to 5.39 MWh. What happened?

- A. The model improved, because the coefficients are smaller and equal
- B. Gradient descent failed to converge
- C. The penalty now shrinks the real effect of flow, not only the arbitrary split
- D. The learning rate became too large

#### [day3#lab-3-4] A penalty on coefficient size

Lab 3.4 · 25 min

Work out by hand how a penalty shrinks one coefficient, add the penalty to the gradient descent of the two-flow-meter fit of Day 2, and measure the fit error and the coefficients at four penalty strengths.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D3_4_penalty.ipynb)

- [ ] By hand: the minimiser with a penalty, at two strengths (5 min)
- [ ] The penalised loss and its gradient (5 min)
- [ ] Fit at four penalty strengths (6 min)
- [ ] Fit error and coefficients against the penalty: one table (5 min)
- [ ] Fit on two halves of the data: does the swing shrink (4 min)
- [ ] ✱ Stretch: Run descent on a loss with two valleys from two starting points

#### [day3#wrap-up] What to keep

*Day 3 in three lines*

- **Slopes multiply.** The chain rule on a graph, walked backward, gives every gradient at once.
- **Read the loss curve.** Still falling, flat at a floor, or rising: the step size is too small, good, or too large.
- **Check every gradient.** A central difference is slow and nearly always right. Use it to check the fast way.

#### [day3#next] Day 4 · Probability and simulation

*Tomorrow*

An alarm that catches 95% of faults goes off: how likely is a real fault? Then: how to check any calculation by letting the computer roll the dice.

- Bring paper, once more.
- The capstone is introduced at the end of the day.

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

**Question:** A gradient descent run prints the loss every ten steps: 2,760, then 18,560, then 125,000. What do you change first?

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

- Forty pumps that each fail rarely **is** a count of rare events: the two agree to within 0.005.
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
| careful: 40% to 70% on its choice | 8 of 8 | 0.544 |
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

## Capstone: Capstone: a second plant and the oral check

Each participant hands in a notebook on the second plant and reworks one step with new numbers in a ten-minute oral check

#### [capstone#title] Capstone: a second plant and the oral check

*SDAIA Academy · Mathematics for Machine Learning: Vectors, Gradients and Probability*

Capstone: Each participant hands in a notebook on the second plant and reworks one step with new numbers in a ten-minute oral check

Data & AI Foundations Track · 4 teaching days + capstone day · 10 min talk and demo · FN-103

#### [capstone#agenda] How the day runs

*Capstone*

- **Expectations and final prep**: the rubric, the oral check, a last run of the notebook from a fresh copy
- **Oral checks**: ten minutes each: walk through the notebook, then rework one step on paper
- **Review and closing**: what the analyses of the second desalination plant showed, the follow-up problem set, what next

#### [capstone#rubric] The rubric

*How the capstone is scored*

| Item | Value |
| --- | --- |
| Correctness | 35% |
| Hand checks | 20% |
| Interpretation | 25% |
| Reproducibility | 20% |

> **Every result stands beside a hand check.** State the tolerance, and say in one sentence what the number means for the plant.

#### [capstone#format] 10 minutes for each oral check

*Format*

- **1 · Walk through · 4 min.** Open your notebook. One result per part: the number, its hand check, what it means for the second plant.
- **2 · Rework · 6 min.** The assessor names one step and gives new numbers. You redo it on paper and say each line aloud.
- **3 · On your own.** Pen, paper and a calculator. No assistant, no notebook and no notes during the rework.

> **The three steps that can be asked.** A 2 by 2 covariance from four points; one backward pass on the energy graph; the alarm table of 10,000 pump-days.

#### [capstone#running-order] Who is assessed when

*Running order*

| # | Participant | Repository |
| --- | --- | --- |
| 1 |  |  |
| 2 |  |  |
| 3 |  |  |
| 4 |  |  |
| 5 |  |  |
| 6 |  |  |
| 7 |  |  |
| 8 |  |  |

#### [capstone#final-prep] Final prep · 20 minutes

*Before the first oral check*

Run your notebook once from a fresh copy of your repository. Do the numbers repeat?

#### [capstone#now-presenting] Walk through

*Oral check*

##### Rework on paper

#### [capstone#review] What the analyses of the second plant showed

*Trainer review*

- **Strongest patterns.** What several analyses got right.
- **Common gaps.** Which hand check or reading was missed most.
- **One surprise.** Something nobody expected.

#### [capstone#what-next] Keep going

*After the course*

- **Your analysis stays yours:** keep the repository reproducible, with its seed and its hand checks
- **The follow-up:** twelve problems in `labs/followup`, checked automatically and reviewed by a tutor; hand in the passing run
- **The habit to keep:** a small case by hand before you trust the code, and an error bar on every simulated number
- **Next:** the first courses of either badge track, which take this mathematics as given

#### [capstone#thanks] Thank you

*SDAIA Academy*

Mathematics for Machine Learning: Vectors, Gradients and Probability
