<!-- academy:title -->
# Mathematics for Machine Learning: Vectors, Gradients and Probability

الرياضيات لتعلم الآلة: المتجهات والتدرجات والاحتمال

Data & AI Foundations Track · SDAIA Academy · FN-103 · Level 100

Compute the mathematics that machine learning rests on twice, by hand and in array code, and trust the code because the two agree

Participants learn the minimum mathematics both badges assume and compute every idea twice: by hand on a small case and in array code. The case is a fictional desalination plant with synthetic pump and sensor readings. Vectors and matrices describe the readings and their similarity; least squares and principal components find structure; derivatives, the chain rule and gradient descent fit an energy curve; conditional probability, distributions and seeded simulation explain alarm rates and the uncertainty of an estimate. The capstone ties the three strands into one short analysis.

**Format:** Intensive: 4 teaching days of four sessions and a capstone day, with guided pre-work and a tracked follow-up task

**Course page:** https://sdaiaacademy.github.io/fn-103/
<!-- /academy:title -->

## Outcomes

| | Outcomes | Level | Evidence |
|---|---|---|---|
| LO1 | Explain dot products, norms, matrix products and rank as operations on data, and predict the shape of each result, given six small hand problems and their array-code versions | Awareness | worked answers and shapes, at least five of six correct, confirmed by running the code |
| LO2 | Compute cosine similarity, a least-squares fit and principal components with array code, checking each against a hand calculation, given synthetic readings from 40 pumps | Applied | a notebook in which every computed result agrees with its hand check within a stated tolerance |
| LO3 | Describe derivatives, gradients and the chain rule on a computational graph, and trace one backward pass by hand, given a two-parameter model of energy use | Awareness | a hand-drawn graph with each partial derivative, matching a finite-difference check |
| LO4 | Implement gradient descent for a small model and identify step-size problems from the loss curve, given the plant's energy and flow data | Applied | loss curves for three step sizes with a short reading of each |
| LO5 | Compute the probability that an alarm signals a real fault with Bayes rule, and confirm it by seeded simulation, given the alarm's stated detection rate, false-alarm rate and fault rate | Applied | a hand calculation and a simulation that agree within the simulation's error |
| LO6 | Check independence in a log and compute "at least one" by the complement, and use simulation to estimate an expectation and its Monte Carlo error, showing how the error shrinks with sample size, given a model of daily pump failures | Applied | an independence check, and estimates with error bars at three sample sizes beside the analytic value |

<!-- academy:units -->
## Units

| Unit | Title | Sessions | Slides |
|---|---|---|---|
| Day 1 | Data as vectors | Vectors and similarity; Matrices as transformations; Loops versus vectorised code; Rank and redundant sensors | [`slides/day1.html`](slides/day1.html) |
| Day 2 | Structure and fit | Projection and least squares; When least squares misbehaves; Covariance and principal components; Language models use the same algebra | [`slides/day2.html`](slides/day2.html) |
| Day 3 | Gradients | Derivatives as local slopes; The chain rule on a graph; Gradient descent; Penalties and their effect | [`slides/day3.html`](slides/day3.html) |
| Day 4 | Probability and simulation | Conditional probability and base rates; Independence and distributions; Expectation and Monte Carlo error; Probability inside models | [`slides/day4.html`](slides/day4.html) |
| Capstone | Capstone: a second plant and the oral check |  | [`slides/capstone.html`](slides/capstone.html) |
<!-- /academy:units -->

## Case study

**A seawater desalination plant (the case organisation).** A fictional reverse-osmosis plant with 40 pumps of three kinds. Its synthetic log holds eight sensor channels per pump, an hourly log of ten tags, 90 days of flow and energy with two flow meters, a year of fault alarms and of daily failure counts, and 30 maintenance notes in Arabic and English with supplied embeddings.

All of it is generated with a fixed seed by `labs/prepare_data.py` and carries planted problems that the labs find: a sensor mounted at an angle, two computed tags, two flow meters that agree too well, one worn pump, and an alarm that is wrong four times in five. No real plant, reading or person is in the data. The participant works as a junior analyst for the plant's manager, its maintenance lead and its instrumentation engineer.

<!-- academy:labs -->
## Labs

Every lab is a notebook in `labs/`. Open it in Google Colab from the course page, or run it locally with `uv`. Exercises raise `NotImplementedError` until they are done; the reference versions are in `labs/solutions/`.

| | Session | Lab | File |
|---|---|---|---|
| 1.1 | Day 1 · Session 1 | Cosine similarity, by hand and for 40 pumps | [`D1_1_cosine_similarity.ipynb`](labs/D1_1_cosine_similarity.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D1_1_cosine_similarity.ipynb) |
| 1.2 | Day 1 · Session 2 | Scaling and rotation, shape first | [`D1_2_scaling_rotation.ipynb`](labs/D1_2_scaling_rotation.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D1_2_scaling_rotation.ipynb) |
| 1.3 | Day 1 · Session 3 | A loop against a vectorised product | [`D1_3_loop_vs_vectorised.ipynb`](labs/D1_3_loop_vs_vectorised.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D1_3_loop_vs_vectorised.ipynb) |
| 1.4 | Day 1 · Session 4 | The two redundant sensors | [`D1_4_rank_redundant_sensors.ipynb`](labs/D1_4_rank_redundant_sensors.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D1_4_rank_redundant_sensors.ipynb) |
| 2.1 | Day 2 · Session 1 | Energy against flow by the normal equations | [`D2_1_normal_equations.ipynb`](labs/D2_1_normal_equations.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_1_normal_equations.ipynb) |
| 2.2 | Day 2 · Session 2 | Two flow meters that agree too well | [`D2_2_collinear_sensors.ipynb`](labs/D2_2_collinear_sensors.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_2_collinear_sensors.ipynb) |
| 2.3 | Day 2 · Session 3 | Eight channels to two components | [`D2_3_principal_components.ipynb`](labs/D2_3_principal_components.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_3_principal_components.ipynb) |
| 2.4 | Day 2 · Session 4 | Ranking maintenance notes with supplied embeddings | [`D2_4_embedding_ranking.ipynb`](labs/D2_4_embedding_ranking.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_4_embedding_ranking.ipynb) |
| 3.1 | Day 3 · Session 1 | Analytic against finite-difference derivatives | [`D3_1_finite_differences.ipynb`](labs/D3_1_finite_differences.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D3_1_finite_differences.ipynb) |
| 3.2 | Day 3 · Session 2 | One backward pass by hand | [`D3_2_backward_pass.ipynb`](labs/D3_2_backward_pass.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D3_2_backward_pass.ipynb) |
| 3.3 | Day 3 · Session 3 | Three learning rates, three loss curves | [`D3_3_gradient_descent.ipynb`](labs/D3_3_gradient_descent.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D3_3_gradient_descent.ipynb) |
| 3.4 | Day 3 · Session 4 | A penalty on coefficient size | [`D3_4_penalty.ipynb`](labs/D3_4_penalty.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D3_4_penalty.ipynb) |
| 4.1 | Day 4 · Session 1 | What an alarm means, by hand and by simulation | [`D4_1_alarm_bayes.ipynb`](labs/D4_1_alarm_bayes.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D4_1_alarm_bayes.ipynb) |
| 4.2 | Day 4 · Session 2 | Which distribution fits | [`D4_2_distributions.ipynb`](labs/D4_2_distributions.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D4_2_distributions.ipynb) |
| 4.3 | Day 4 · Session 3 | Expected monthly downtime with error bars | [`D4_3_monte_carlo_downtime.ipynb`](labs/D4_3_monte_carlo_downtime.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D4_3_monte_carlo_downtime.ipynb) |
| 4.4 | Day 4 · Session 4 | Cross-entropy and sampling at two temperatures | [`D4_4_cross_entropy_sampling.ipynb`](labs/D4_4_cross_entropy_sampling.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D4_4_cross_entropy_sampling.ipynb) |
<!-- /academy:labs -->

## Capstone

A short analysis of a second synthetic desalination plant in three parts: the principal components of its pumps, a gradient-descent fit of its energy curve, and an estimate by simulation of what its alarm means, with the error of the estimate. Each result stands beside a hand check within a stated tolerance and two or three sentences for the plant's manager. The starter is `labs/capstone_starter.ipynb`; the data are in `labs/data/capstone/`.

**Submission:** a link to a public GitHub repository with the notebook, the hand checks beside each result and the run history. A ten-minute oral check follows: four minutes to walk through the notebook and six to rework one step on paper with numbers the assessor supplies.

| Criterion | Weight |
|---|---|
| Correctness | 35 |
| Hand checks | 20 |
| Interpretation | 25 |
| Reproducibility | 20 |

## Assessment

| Part | Share |
|---|---|
| Supervised paper check of 60 minutes, without an assistant: hand computations across the three strands | 40% |
| Capstone notebook, by the rubric above | 40% |
| Oral rework of one step with new numbers | 20% |

A pass needs 70% overall and at least 60% on the paper check. The items of the paper check are not in this repository. The paper check is supervised; in the oral check the assessor supplies the new numbers; the notebook's run history stays in the participant's repository. The certificate records completion with assessed work.

The practice questions on the course page (`assessments/bank.json`, 70 questions) are for self-study and do not count.

## How assistants are used

- **Off** for every hand calculation, which comes first in each lab, for the paper check and for the oral check.
- **As a hint-only tutor** for the array-code steps of each lab: `labs/tutor_instruction.md` is an instruction to paste into an approved assistant, which then gives hints tied to the instructor's worked solution in `labs/solutions/` and never the finished code.
- **Freely** for the code of the capstone. The hand checks and the oral check remain the participant's own.

No lab calls or downloads a model. The embeddings of lab 2.4 are supplied as a file; they carry the biases of the text their model was trained on, and the lab measures one of them: a note and its translation are near but not equal.

## Before and after

- **Pre-work:** `labs/P0_prework_refresher.ipynb`, an algebra and functions refresher that ends in an entry quiz, and `labs/00_setup_check.ipynb`.
- **Follow-up:** `labs/followup/problem_set.py`, twelve problems checked automatically with `uv run pytest followup -q` from `labs/`, then reviewed by a tutor.

## Prerequisites

- FN-101 Python for Data and AI Work
- Solves a linear equation and reads a function graph at secondary-school level

<!-- academy:tools -->
## Tools

Each line is a capability; the examples are interchangeable.

- **Array computing and automatic differentiation:** NumPy with SciPy, JAX, PyTorch
- **Notebook environment:** JupyterLab, marimo, a free hosted notebook service
- **Symbolic algebra for checking:** SymPy, Maxima
- **Plotting:** Matplotlib, Plotly
- **Problem-set checking:** nbgrader, pytest
- **Hint-only tutor:** an open-weight model behind a tutor instruction, an approved assistant with a tutor instruction
<!-- /academy:tools -->

<!-- academy:sources -->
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
<!-- /academy:sources -->

## National alignment

- [SDAIA Data & AI Academic Programs Standards Framework](https://sdaia.gov.sa/en/MediaCenter/KnowledgeCenter/ResearchLibrary/Academic-Programs-Standards-Framework-Q3.pdf): the bridging units MSF-Linear and MSF-Probability, at Explain level.
- [SDAIA AI Ethics Principles](https://sdaia.gov.sa/en/SDAIA/about/Documents/ai-principles.pdf): reliability and safety, in the base-rate exercise of Day 4, where participants write for the plant's manager what an alarm can and cannot support.

## Trainers

Speaker notes are on every teaching slide. The planted problems, the hand answers and the expected numbers of every lab and of the capstone are in `labs/solutions/answer_key.md`. `labs/README.md` says how to run, regenerate and check the labs.
