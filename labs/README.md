# Mathematics for Machine Learning: labs

Hands-on notebooks for the SDAIA Academy course **FN-103 Mathematics for Machine Learning: Vectors, Gradients and Probability (الرياضيات لتعلّم الآلة: المتجهات والتدرّجات والاحتمالات)**. Every lab works on the synthetic log of **Al-Marjan Desalination Plant**, a fictional reverse-osmosis plant with 40 pumps. Every lab computes its idea twice: step 1 by hand on paper, the rest in array code that is checked against the hand value. Each lab starts from supplied files, so none depends on an earlier one.

**Nothing here calls or downloads a model, and no key is needed.** A laptop processor or a free Colab runtime is enough.

## Quick start

**Google Colab.** Open a notebook from the [course page](https://sdaiaacademy.github.io/fn-103/). Its first cell clones this repository and installs `requirements-colab.txt`.

**Locally, with uv.**

```bash
git clone https://github.com/SDAIAAcademy/fn-103
cd fn-103/labs
uv sync                    # creates the environment from pyproject.toml (uv.lock pins every version)
uv run jupyter lab
```

Run `00_setup_check.ipynb` once before Day 1.

**How a lab works.** Step 1 is on paper, without an assistant. You type your hand answers into `my_hand_answers`; a check cell compares them with what the code computes and prints ✅ or ❌ per answer. Exercises are marked **✏️ Exercise** and raise `NotImplementedError` until you write them; the cell after each exercise has a safety net, so the rest of the notebook runs if you skip one. Complete reference versions are in `solutions/`. Cells marked **✱ Stretch** are optional.

**The tutor.** For the array-code steps you may use an assistant as a hint-only tutor: paste the text of [`tutor_instruction.md`](tutor_instruction.md) into an assistant your organisation has approved. Hand calculations, the paper check and the oral check are done without one.

## Notebooks

| Unit | Session | Notebook |
|---|---|---|
| Before | Setup | [`00_setup_check.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/00_setup_check.ipynb) |
| Before | Pre-work: algebra and functions refresher, with an entry quiz | [`P0_prework_refresher.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/P0_prework_refresher.ipynb) |
| Day 1 | Session 1 · Vectors and similarity | [`D1_1_cosine_similarity.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D1_1_cosine_similarity.ipynb) |
| Day 1 | Session 2 · Matrices as transformations | [`D1_2_scaling_rotation.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D1_2_scaling_rotation.ipynb) |
| Day 1 | Session 3 · Loops versus vectorised code | [`D1_3_loop_vs_vectorised.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D1_3_loop_vs_vectorised.ipynb) |
| Day 1 | Session 4 · Rank and redundant sensors | [`D1_4_rank_redundant_sensors.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D1_4_rank_redundant_sensors.ipynb) |
| Day 2 | Session 1 · Projection and least squares | [`D2_1_normal_equations.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_1_normal_equations.ipynb) |
| Day 2 | Session 2 · When least squares misbehaves | [`D2_2_collinear_sensors.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_2_collinear_sensors.ipynb) |
| Day 2 | Session 3 · Covariance and principal components | [`D2_3_principal_components.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_3_principal_components.ipynb) |
| Day 2 | Session 4 · Language models use the same algebra | [`D2_4_embedding_ranking.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D2_4_embedding_ranking.ipynb) |
| Day 3 | Session 1 · Derivatives as local slopes | [`D3_1_finite_differences.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D3_1_finite_differences.ipynb) |
| Day 3 | Session 2 · The chain rule on a graph | [`D3_2_backward_pass.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D3_2_backward_pass.ipynb) |
| Day 3 | Session 3 · Gradient descent | [`D3_3_gradient_descent.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D3_3_gradient_descent.ipynb) |
| Day 3 | Session 4 · Penalties and their effect | [`D3_4_penalty.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D3_4_penalty.ipynb) |
| Day 4 | Session 1 · Conditional probability and base rates | [`D4_1_alarm_bayes.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D4_1_alarm_bayes.ipynb) |
| Day 4 | Session 2 · Distributions for counts and measurements | [`D4_2_distributions.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D4_2_distributions.ipynb) |
| Day 4 | Session 3 · Expectation and Monte Carlo error | [`D4_3_monte_carlo_downtime.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D4_3_monte_carlo_downtime.ipynb) |
| Day 4 | Session 4 · Probability inside models | [`D4_4_cross_entropy_sampling.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/D4_4_cross_entropy_sampling.ipynb) |
| Capstone | A short analysis of a second plant, Al-Sadaf | [`capstone_starter.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-103/blob/main/labs/capstone_starter.ipynb) |
| After | Follow-up: a twelve-item problem set, checked automatically and reviewed by a tutor | `followup/problem_set.py` |

The notebooks are generated from the percent-format sources in `labs/_src/` by `labs/_tools/py2nb.py` (`uv run python _tools/py2nb.py` from `labs/`), which also writes the solutions to `labs/solutions/`. Edit the sources, not the notebooks.

## The case study: Al-Marjan Desalination Plant

Synthetic and deterministic (seed 103), written by `prepare_data.py`. No real plant, reading or person.

| Data | File | Contents |
|---|---|---|
| Pump profiles | `data/pumps.csv` | 40 pumps of three kinds (12 intake, 16 high-pressure, 12 transfer), eight channels each: flow, pressure, power, current, vibration, bearing temperature, speed, running hours |
| A two-axis vibration sensor | `data/vibration_xy.csv` | 240 readings from pump P17 |
| Hourly log | `data/hourly.csv` | 720 hours of high-pressure train A, ten tags |
| Daily totals | `data/daily.csv` | 90 days: plant flow, the two flow meters, energy |
| The fault alarm | `data/alarm_rates.json`, `data/alarm_log.csv` | The supplier's three rates; one year of fault and alarm per pump per day |
| Failures and noise | `data/failures_daily.csv`, `data/pressure_noise.csv`, `data/fault_types.json`, `data/downtime_model.json` | 365 daily failure counts; 2,000 errors of a pressure transmitter; fault types; the repair-time model |
| Model outputs | `data/fault_predictions.json`, `data/next_token.json` | Three sets of predicted fault-type probabilities for eight failures; six candidate tokens with scores written by hand |
| Maintenance notes | `data/notes.json`, `data/notes_embeddings.npz` | 30 short notes (15 topics, each in English and in Arabic), six queries, and their embeddings: 384 numbers each |
| The second plant | `data/capstone/` | Al-Sadaf: 36 pumps, 120 days of flow and energy, its alarm's rates |
| Reference results | `data/reference/` | What each exercise returns in the solution run; the safety nets read it |

The planted problems and the expected numbers of every lab are in `solutions/answer_key.md`, for the trainer.

**The embeddings of lab 2.4** were computed once with the open model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` by the trainer's tool `_tools/make_embeddings.py` and are committed. Participants never run that tool. When the model is replaced, rerun it, rerun the solution of lab 2.4 and update the slides of Day 2, session 4, that quote its numbers.

## Helpers: `marjan.py`

| Helper | What it does |
|---|---|
| `pumps()`, `scaled(X)` | Names, kinds and the (40, 8) table; the table with each channel at mean 0 and spread 1 |
| `hourly()`, `vibration_xy()`, `daily()` | The hourly tags, the sensor readings, the daily arrays by name |
| `alarm_log()`, `failures_daily()`, `pressure_noise()`, `notes()`, `js(name)` | The other files |
| `hand_check(hand, computed, tol)` | Compares your hand answers with the code's values |
| `check(ok, what)` | Prints ✅ or ❌ |
| `reference(lab, name)` | The reference result of an exercise, for the safety nets |
| `pick(full, quick)` | The small value in quick mode |
| `plt()`, `table(header, rows)` | Plotting with the course defaults; a small aligned table |

| Variable | Effect |
|---|---|
| `FN103_QUICK=1` | Smaller matrices and fewer simulated cases, for a slow machine |
| `FN103_STRICT=1` | A failed check stops the run (the trainer's solution runs) |
| `FN103_WRITE_REF=1` | With a solution run, writes `data/reference/` again |

## For the trainer

```bash
cd labs
uv run python prepare_data.py                                        # rewrites data/ (same bytes every run)
FN103_STRICT=1 uv run python _src/D1_1_cosine_similarity.py          # one solution, as a script
FN103_STRICT=1 uv run jupyter execute solutions/D1_1_cosine_similarity.ipynb
FN103_PROBLEM_SET=problem_set_solution uv run pytest followup -q     # the follow-up's reference answers
```

Timings in lab 1.3 and the last digits of floating-point errors in labs 1.4 and 3.1 differ from machine to machine; the slides say so. After changing an exercise, run its solution in both modes with `FN103_WRITE_REF=1` so the safety nets stay in step.

**Windows and long folder paths.** If an import fails with a message that a file name is too long, keep the virtual environment in a short folder: set `UV_PROJECT_ENVIRONMENT` to a short path before `uv sync`.
