---
course: "Mathematics for Machine Learning: Vectors, Gradients and Probability"
code: "FN-103"
version: "2027.3.0"
deck: "day1"
day: 1
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/fn-103/slides/day1.html"
---

# Mathematics for Machine Learning: Vectors, Gradients and Probability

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
- [ ] ✱ Stretch: Find the pair that cosine calls identical and distance calls far apart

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
