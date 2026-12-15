---
course: "Mathematics for Machine Learning: Vectors, Gradients and Probability"
code: "FN-103"
version: "2027.2.0"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/fn-103/index.html"
---

# Mathematics for Machine Learning: Vectors, Gradients and Probability

الرياضيات لتعلم الآلة: المتجهات والتدرجات والاحتمال

Data & AI Foundations Track · 4 teaching days + capstone day · 26 hours · Level 100

Compute the mathematics that machine learning rests on twice, by hand and in array code, and trust the code because the two agree

Participants learn the minimum mathematics both badges assume and compute every idea twice: by hand on a small case and in array code. The case is a fictional desalination plant with synthetic pump and sensor readings. Vectors and matrices describe the readings and their similarity; least squares and principal components find structure; derivatives, the chain rule and gradient descent fit an energy curve; conditional probability, distributions and seeded simulation explain alarm rates and the uncertainty of an estimate. The capstone ties the three strands into one short analysis.

**Who it is for:** Beginners. Graduates and career changers entering the AI Engineering or Data Science track; computing and data graduates who pass the placement test skip the courses it covers.

**Format:** Intensive: 4 teaching days of four sessions and a capstone day, with guided pre-work and a tracked follow-up task

## The case study

**A seawater desalination plant.** The case organisation is a fictional seawater reverse-osmosis desalination plant with 40 pumps of three kinds. Its synthetic log holds a profile of eight sensor channels per pump, an hourly log of ten tags, 90 days of flow and energy with two flow meters, a year of fault alarms, a year of daily failure counts and 30 maintenance notes in Arabic and English with supplied embeddings. All of it is generated with a fixed seed and carries planted problems that the labs find: a sensor mounted at an angle, two derived tags, two flow meters that agree too well, one worn pump and an alarm that is wrong four times in five. The capstone repeats the analysis on a second synthetic plant.

## The course

### Day 1: Data as vectors

Slides: https://sdaiaacademy.github.io/fn-103/slides/day1.md

- **Session 1: Vectors and similarity**
  - Compute a dot product, a norm and a cosine by hand
  - Explain why cosine ignores length and distance does not
  - Compute every pairwise cosine of 40 profiles with one matrix product
  - [Lab 1.1: Cosine similarity, by hand and for 40 pumps (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D1_1_cosine_similarity.ipynb)
- **Session 2: Matrices as transformations**
  - Compute a matrix times a vector by hand
  - Predict the shape of a product before running it
  - Apply scaling and rotation matrices to a table of readings
  - [Lab 1.2: Scaling and rotation, shape first (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D1_2_scaling_rotation.ipynb)
- **Session 3: Loops versus vectorised code**
  - Count the multiplications and additions of a matrix product
  - Explain why an array expression runs faster than the same loop
  - Predict the shape that broadcasting gives
  - [Lab 1.3: A loop against a vectorised product (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D1_3_loop_vs_vectorised.ipynb)
- **Session 4: Rank and redundant sensors**
  - Explain rank as the number of independent columns
  - Compute the rank of a small matrix by hand
  - Find which sensor tags are combinations of others, and which
  - [Lab 1.4: The two redundant sensors (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D1_4_rank_redundant_sensors.ipynb)

### Day 2: Structure and fit

Slides: https://sdaiaacademy.github.io/fn-103/slides/day2.md

- **Session 1: Projection and least squares**
  - Solve the normal equations for a line through four points by hand
  - Fit energy against flow with array code
  - Check that the residuals are orthogonal to every input column
  - [Lab 2.1: Energy against flow by the normal equations (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_1_normal_equations.ipynb)
- **Session 2: When least squares misbehaves**
  - Explain why nearly collinear inputs make coefficients unstable
  - Measure a condition number and say what it predicts
  - Show that the prediction stays stable while the coefficients swing
  - [Lab 2.2: Two flow meters that agree too well (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_2_collinear_sensors.ipynb)
- **Session 3: Covariance and principal components**
  - Compute a covariance matrix and its principal directions by hand for a small case
  - Reduce eight channels to two components with array code
  - Read a component plot: groups, and a point that fits none
  - [Lab 2.3: Eight channels to two components (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_3_principal_components.ipynb)
- **Session 4: Language models use the same algebra**
  - Rank texts against a query with one matrix product
  - Explain what an embedding is, without the model
  - Measure one way embeddings carry the habits of their training text
  - [Lab 2.4: Ranking maintenance notes with supplied embeddings (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_4_embedding_ranking.ipynb)

### Day 3: Gradients

Slides: https://sdaiaacademy.github.io/fn-103/slides/day3.md

- **Session 1: Derivatives as local slopes**
  - Compute a derivative by hand and by finite differences
  - Explain why the step can be too large and too small
  - Compute the two partial derivatives of a two-parameter model
  - [Lab 3.1: Analytic against finite-difference derivatives (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D3_1_finite_differences.ipynb)
- **Session 2: The chain rule on a graph**
  - Draw a computation as a graph and run it forward
  - Trace one backward pass by hand
  - Check a hand gradient against finite differences and automatic differentiation
  - [Lab 3.2: One backward pass by hand (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D3_2_backward_pass.ipynb)
- **Session 3: Gradient descent**
  - Carry out gradient descent steps by hand
  - Implement gradient descent for a two-parameter model
  - Identify a step size that is too small or too large from the loss curve
  - [Lab 3.3: Three learning rates, three loss curves (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D3_3_gradient_descent.ipynb)
- **Session 4: Penalties and their effect**
  - Explain what a penalty on coefficient size does to a fit
  - Add a penalty to a loss and to its gradient
  - Measure the effect of the penalty on the fit and on the coefficients
  - [Lab 3.4: A penalty on coefficient size (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D3_4_penalty.ipynb)

### Day 4: Probability and simulation

Slides: https://sdaiaacademy.github.io/fn-103/slides/day4.md

- **Session 1: Conditional probability and base rates**
  - Compute the probability that an alarm means a fault by counting and by Bayes rule
  - Confirm the result with a seeded simulation and its error
  - State in plain words what the alarm can and cannot support
  - [Lab 4.1: What an alarm means, by hand and by simulation (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D4_1_alarm_bayes.ipynb)
- **Session 2: Independence and distributions**
  - Check in a log whether two events are independent before multiplying their probabilities
  - Compute "at least one" by the complement, and Poisson and binomial probabilities by hand
  - Match observed counts and measurement noise to a candidate distribution, and check it by simulating with a seed
  - [Lab 4.2: Which distribution fits (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D4_2_distributions.ipynb)
- **Session 3: Expectation and Monte Carlo error**
  - Compute an expectation and a variance by hand
  - Estimate an expectation by simulation with its Monte Carlo error
  - Show that the error shrinks with the square root of the sample size
  - [Lab 4.3: Expected monthly downtime with error bars (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D4_3_monte_carlo_downtime.ipynb)
- **Session 4: Probability inside models**
  - Compute a cross-entropy by hand
  - Compare sets of predicted probabilities by their cross-entropy
  - Sample from a distribution at two temperatures with a seed and compare the frequencies
  - [Lab 4.4: Cross-entropy and sampling at two temperatures (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D4_4_cross_entropy_sampling.ipynb)

### Capstone: Capstone: a second plant and the oral check

Slides: https://sdaiaacademy.github.io/fn-103/slides/capstone.md

## Capstone

A short analysis of a second synthetic plant: principal components of its sensors, a gradient-descent fit of its energy curve and a simulated alarm-rate estimate with its error, submitted as a notebook in a public repository and defended in a ten-minute oral check in which the participant reworks one step with new numbers

**What you submit:** A link to a public GitHub repository with the notebook on the second plant (principal components, the gradient-descent fit and the simulated alarm estimate with its error), the hand checks beside each result, and the run history. The ten-minute oral check follows: four minutes to walk through the notebook, six to rework one step with numbers the assessor supplies.

**Rubric:**

- Correctness: 35%
- Hand checks: 20%
- Interpretation: 25%
- Reproducibility: 20%

## Outcomes

- **LO1** Explain dot products, norms, matrix products and rank as operations on data, and predict the shape of each result, given six small hand problems and their array-code versions (Awareness) Evidence: worked answers and shapes, at least five of six correct, confirmed by running the code
- **LO2** Compute cosine similarity, a least-squares fit and principal components with array code, checking each against a hand calculation, given synthetic readings from 40 pumps (Applied) Evidence: a notebook in which every computed result agrees with its hand check within a stated tolerance
- **LO3** Describe derivatives, gradients and the chain rule on a computational graph, and trace one backward pass by hand, given a two-parameter model of energy use (Awareness) Evidence: a hand-drawn graph with each partial derivative, matching a finite-difference check
- **LO4** Implement gradient descent for a small model and identify step-size problems from the loss curve, given the plant's energy and flow data (Applied) Evidence: loss curves for three step sizes with a short reading of each
- **LO5** Compute the probability that an alarm signals a real fault with Bayes rule, and confirm it by seeded simulation, given the alarm's stated detection rate, false-alarm rate and fault rate (Applied) Evidence: a hand calculation and a simulation that agree within the simulation's error
- **LO6** Check independence in a log and compute "at least one" by the complement, and use simulation to estimate an expectation and its Monte Carlo error, showing how the error shrinks with sample size, given a model of daily pump failures (Applied) Evidence: an independence check, and estimates with error bars at three sample sizes beside the analytic value

## Tools

- **Array computing and automatic differentiation:** NumPy with SciPy, JAX, PyTorch
- **Notebook environment:** JupyterLab, marimo, a free hosted notebook service
- **Symbolic algebra for checking:** SymPy, Maxima
- **Plotting:** Matplotlib, Plotly
- **Problem-set checking:** nbgrader, pytest
- **Hint-only tutor:** an open-weight model behind a tutor instruction, an approved assistant with a tutor instruction

## Prerequisites

- FN-101 Python for Data and AI Work
- Solves a linear equation and reads a function graph at secondary-school level
- Pre-work: the algebra and functions refresher labs/P0_prework_refresher.ipynb, which ends in an entry quiz
- Setup: a laptop with uv, or Google Colab. Nothing calls or downloads a model. Run 00_setup_check before Day 1; see labs/README.md.

## Sources

### National references

- [Academic Programs Standards Framework (SDAIA)](https://sdaia.gov.sa/en/MediaCenter/KnowledgeCenter/ResearchLibrary/Academic-Programs-Standards-Framework-Q3.pdf)
- [AI Ethics Principles (SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Documents/ai-principles.pdf)

### Libraries used in the labs

- [NumPy: broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html)
- [NumPy: linear algebra (numpy.linalg)](https://numpy.org/doc/stable/reference/routines.linalg.html)
- [NumPy: random generators and seeds](https://numpy.org/doc/stable/reference/random/generator.html)
- [JAX: automatic differentiation](https://docs.jax.dev/en/latest/automatic-differentiation.html)
- [SymPy: calculus](https://docs.sympy.org/latest/tutorials/intro-tutorial/calculus.html)
- [pytest: getting started](https://docs.pytest.org/en/stable/getting-started.html)

### The embedding model behind lab 2.4

- [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (model card, Apache 2.0)](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
- [FastEmbed (the library the trainer's tool uses to compute the supplied embeddings)](https://qdrant.github.io/fastembed/)

### Further reading

- [Deisenroth, Faisal and Ong: Mathematics for Machine Learning (free book)](https://mml-book.github.io/)
- [Goldberg (1991): What every computer scientist should know about floating-point arithmetic](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html)

---

SDAIA Academy · Data & AI Foundations Track · Mathematics for Machine Learning: Vectors, Gradients and Probability

Course version 2027.2.0 · engine 1.0.3 · built 2026-12-15 · commit 464b5ee
