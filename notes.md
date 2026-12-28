# Notes — Cholec80 tool presence

My own account of what I did and what I found. Written in my words, not the README's.

---

## 1. What was the task, and what did I actually build?

**Task:** given one frame of laparoscopic video, say which of seven instruments are in view.
Seven independent yes/no outputs, not one choice of seven — instruments appear together.

**Built:** ResNet-18 pretrained on ImageNet, final layer replaced with 7 logits,
trained with BCEWithLogits and per-class `pos_weight` clipped at 20.

**Data:** 20 of the 80 Cholec80 operations, 1 fps → 46,079 labelled frames.
Train 37,073 frames (16 operations) / test 9,006 frames (4 operations: 11, 15, 17, 19).

**Result:** macro F1 of 0.661 across four held-out operations.
The per-instrument numbers and the failure analysis are below, and the failures
are the interesting part.

<!-- In your own words: why tool presence, and why you picked it as a first problem. 2–3 sentences. -->

---

## 2. Why did I split by operation instead of by frame?

Frames one second apart are near-duplicates — same patient, same camera, same anatomy.
A random frame split puts a near-twin of almost every test frame into training, so the
model gets scored on recognising the operation rather than the instrument.

<!-- In your own words: what you think the score would have been with a random split,
     and why a high number there would have been worthless. 2–3 sentences. -->

---

## 3. Where does it fail, and why?

| Instrument   | Prec  | Recall | F1    |
|--------------|-------|--------|-------|
| Hook         | 0.943 | 0.940  | 0.941 |
| Grasper      | 0.822 | 0.928  | 0.872 |
| SpecimenBag  | 0.634 | 0.816  | 0.713 |
| Clipper      | 0.973 | 0.518  | 0.676 |
| Bipolar      | 0.533 | 0.849  | 0.655 |
| Scissors     | 0.794 | 0.256  | 0.388 |
| Irrigator    | 0.245 | 0.835  | 0.379 |

Two instruments fail at almost the same F1 in opposite directions:
- **Scissors** — 13 false positives, 145 false negatives. Precise but silent.
- **Irrigator** — 684 false positives, 44 false negatives. Loud but wrong.

The twelve highest-loss scissors false negatives all scored exactly `p = 0.00`.
Not uncertain — confident and wrong.

Going back to the training data: scissors appear a median of ~32 frames per operation,
almost always as one unbroken 20–30 second episode. So 857 training frames are really
about **16–25 distinct moments**, sampled a few dozen times each.

Base-rate-corrected, only two confusions survive: Scissors→Clipper (46% vs 3.1% base, 15×)
and Bipolar→Clipper (26% vs 3.1%, 8×). Both land on the clip applier — the one instrument
in the same thirty-second window of the operation.

<!-- In your own words: what the p = 0.00 result told you that a low recall number alone
     would not have. This is the part a PI will ask about. 3–4 sentences. -->

---

## 4. What would I do differently, and what would I do next?

**Differently:** hold out a fifth operation for validation. I tuned decision thresholds
on the test set — four of seven instruments gain >0.05 F1, and the macro reaches 0.757 at
per-class optima — but because those thresholds were picked on test, 0.757 is an upper
bound, not a result.

**Next, in order:**
1. Use the other sixty operations — more distinct episodes, not more epochs.
2. Hold out a validation operation so the calibration becomes reportable.
3. Sample by episode rather than by frame during training.
4. Add temporal context — scissors follow clipping, and a single-frame model throws that away.

<!-- In your own words: which of these you'd bet actually moves scissors recall, and why.
     Commit to a prediction — it's more useful than hedging. 2–3 sentences. -->
