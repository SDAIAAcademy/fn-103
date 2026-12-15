---
course: "Mathematics for Machine Learning: Vectors, Gradients and Probability"
code: "FN-103"
version: "2027.3.0"
deck: "day3"
day: 3
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/fn-103/slides/day3.html"
---

# Mathematics for Machine Learning: Vectors, Gradients and Probability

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
- Forward: best near h = 1e-8, error 6e-7.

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

**Question:** The junior analyst checks a derivative whose exact value is 7. A forward difference gives 7.0000006 with h = 1e-8 and 7.0004 with h = 1e-11. Why is the smaller step worse?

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
- b is nine times as large as a, because it is multiplied by u = 9 on its way to the loss.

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
