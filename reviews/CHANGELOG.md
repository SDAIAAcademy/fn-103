# Changes

## 2027.6.1 (2026-12-24)

No slide, lab, data, outcome or question changed.

- The audience line now opens with "Practitioners", the word the Academy uses for people who do, or are training to do, the hands-on work of a field. It said "Beginners". Who the course is for has not changed.

## 2027.6.0 (2026-12-22)

No outcome, lab, data, checkpoint key or practice question changed.

- A pass needs 70% overall, with at least 60% on the capstone notebook (it was 70% overall alone). The README and the notes of the last slide of day 4 say so. The 60% is counted on the notebook's own marks, not on the oral rework.

## 2027.5.0 (2026-12-20)

Source: the Director's decision of 20 Dec 2026: the public text promises only what the course has. No outcome, lab step, data, checkpoint key or practice question changed.

- The supervised paper check of 60 minutes is removed from the README, the labs' README, the tutor instruction and the trainer notes: the course holds no items for it. It was run outside the decks, so no day changes.
- Its 40% is shared among the other parts in proportion: the capstone notebook counts 65% (was 40%) and the oral rework 35% (was 20%). The points inside the notebook rubric stay.
- A pass needs 70% overall. The condition of 60% on the paper check went with the check.
- Assistants stay off for every hand calculation and for the oral check.

## 2027.4.1 (2026-12-20)

Source: a check of every figure and claim against the lab runs. What the course teaches is unchanged; no answer key, data or lab computation changed.

- Corrected (day 2): the notes of `residuals-bend`, `wrap-up` and `next` (which problems are planted, which labs use the energy curve), and of `same-cosine` (what a vector database does).
- Corrected (day 3): the best forward step in `two-errors` is near 1e-7, with an error of 6e-8, and its figure description says the central error only rises; `check-step-size` quotes 6.9996; `backward-pass` compares the slopes dL/db and dL/da, not b and a; the curve for rate 1.05 in `three-curves` leaves the chart instead of running flat along its top; the notes of `agenda` and `lab-3-3`.
- Corrected (day 4): the losses in `review-day3` are those of one run (the third is 125,000); Poisson and binomial agree to within 0.005 in `counts-table`; the careful model gives 40% to 70% in `three-models`.
- Corrected (labs): the "Look at" texts of labs 2.2, 2.3, 3.1 and 4.2, the stretch comment in the solution of lab 1.4, and the stretch of lab 1.1 (the pair cosine calls "alike"). Notebooks regenerated; every result is the same.
- Reworded: option C of `check-embeddings`; practice questions `q-rank-02`, `q-emb-02` and `q-gd-03`, so that only the key is right and the numbers follow from each other.
- Corrected: the number of practice questions in the README (70), the strands of the follow-up problem set, and the day 1 note on planted problems.

## 2027.4.0 (2026-12-20)

Source: a check of the questions in the speaker notes against what the slide already shows. What the course teaches is unchanged.

- Changed: the notes of `reading-is-vector` (day 1) no longer ask what one row is, which the heading answers; they ask what would go wrong if one pump's numbers were written in another order.

## 2027.3.0 (2026-12-16)

Source: the editorial pass on pacing (the course stands alone, no term before its introduction, ideas revealed at an even pace). What the course teaches is unchanged.

- Added: `course-assumes` (day 1), a refresher of what the course assumes: Python lists, loops and functions; the mean and Σ; square roots and Pythagoras.
- Added: recap lines for slope and intercept (day 2), and for e, k! and the natural logarithm (day 4), where they are first used.
- Changed: every technical term is introduced with `<dfn>` on the slide where it is first used; headings that named a term before introducing it, or gave away a result the room is asked to predict, are reworded. Kickers name ideas, not lab steps.
- Changed: slides reveal their points in speaking order (fragments), with speaker notes that follow the presses. On-slide text trimmed to keep each day within its word band.
- Changed: Lab 1.1 no longer presumes FN-101 ("A Python list holds values in order"); notebooks regenerated.
- Added: the course map after the Day 1 agenda, and the course's list of introduced terms (`terms` in `course.json`), so the engine checks that each is used only after its introduction.

## 2027.2.0 (2026-12-14)

Source: the alignment of the AI Engineering and Data Science tracks (one owner per concept, exam-style practice items, pace).

- Re-aimed: Day 4 Session 2 is now "Independence and distributions". This course owns independence, "at least one" by the complement and conditional probability; later courses build on them.
- Added: `independence-check` (day 4): two pumps on one feed, the observed joint share against the product of the shares, and P(P08 given P07).
- Added: `at-least-one` (day 4): one minus "none" at the plant (0.564 against 0.556 observed), and why adding the chances (0.822) overcounts.
- Changed: Lab 4.2 step 1 adds the independence check by hand; step 2 adds "at least one" at the plant; steps re-timed to 7, 5, 6, 4 and 3 minutes. Reference results and the answer key updated.
- Changed: the Session 2 checkpoint is `check-at-least-one`; the former distribution checkpoint is covered by the practice questions.
- Merged: `temperature` and `sampling` (day 4) into one slide: this course keeps the softmax with a temperature and the draw; what temperature does to a language model's answers is FN-105's.
- Changed: outcome LO6 (adds the independence check and "at least one"); the outcomes of Day 4 Session 2.
- Tightened: on-slide text of all four days (pace).
- Added: twenty exam-style practice questions, at least one per teaching session; `q-gd-04`, `q-pen-02` and `q-pen-03` now have four options, and `q-pen-02` chooses the penalty on unseen days.
- Renamed: the case organisation is described instead of named ("a seawater desalination plant", then "the plant"; the capstone's "second desalination plant"), and the case text no longer names a real coast. The helper is now `labs/plant.py` (`import plant as U`) and the capstone data are `labs/data/capstone/pumps.csv`, `daily.csv` and `alarm.json`. Data and reference results are unchanged; notebooks regenerated.
- Fixed (review): `q-mat-04` now has four different outcomes (an error, a (3, 500) layout, the opposite rotation, the right answer), and the keys of `q-gd-04` and `q-ce-01` moved for a better spread of positions. The Lab 2.3 orthogonality check uses a tolerance of 1e-6, so it also passes on the stored reference, which is rounded to 8 decimals.
