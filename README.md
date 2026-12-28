# Surgical tool presence from laparoscopic video

A convolutional classifier that reads a single frame of laparoscopic
cholecystectomy and reports which of seven instruments are in view. Trained on
Cholec80, evaluated on four operations the model has never seen.

**Macro F1 0.661 at a fixed threshold, 0.757 with per-instrument thresholds.**
The gap between those two numbers, and the two instruments that fail in opposite
directions, are what this README is actually about.

---

## Why tool presence

Tool presence is the bottom layer of surgical video understanding. Phase
recognition, skill assessment, operative-note generation and intra-operative
warning systems all sit on top of a system that already knows what is in frame.

It is also a harder test of the question I am asking elsewhere — whether a
machine can be made precise enough to trust — because here I control nothing.
The data is real surgery performed by thirteen surgeons, the ground truth was
written by a senior surgeon, and the evaluation is on patients the model has
never met.

## Data

[Cholec80](https://camma.unistra.fr/datasets/), from the CAMMA group at
Université de Strasbourg: 80 cholecystectomies captured at 25 fps, released
under CC-BY-NC-SA 4.0. Tool presence is annotated at 1 fps for seven
instruments. A tool counts as present when at least half of its tip is visible.

This project uses the first 20 operations: **46,079 labelled frames**, extracted
at 1 fps with ffmpeg — the rate the annotations are given at — and resized to
256px on the short side.

### Class balance

| Instrument | Frames present | Prevalence |
|---|---:|---:|
| Grasper | 30,157 | 65.4% |
| Hook | 26,084 | 56.6% |
| SpecimenBag | 3,005 | 6.5% |
| Irrigator | 2,513 | 5.5% |
| Bipolar | 2,105 | 4.6% |
| Clipper | 1,392 | 3.0% |
| Scissors | 857 | 1.9% |

**A 34× spread between the most and least common instrument.**

A model that always answers "no scissors" scores 98.1% accuracy on that
instrument. Accuracy is therefore not a usable metric here, and neither is a
micro average, which the grasper would dominate. Every number below is reported
per instrument, with macro F1 as the only summary.

## The split

**Whole operations are held out. Never individual frames.**

This is the decision that determines whether the headline number means anything.
Frames one second apart within an operation are nearly identical — same patient,
same anatomy, same camera, same lighting, often the same instrument in nearly
the same position. A random frame-level split puts near-duplicates on both sides
of the partition, so the model can score well by recognising *the surgery*
rather than *the instrument*, and the reported figure describes nothing a new
patient would ever experience.

| Split | Operations | Frames |
|---|---:|---:|
| Train | 16 | 37,073 |
| Held out | 4 — video11, video15, video17, video19 | 9,006 |

## Method

| | |
|---|---|
| Backbone | ResNet-18, ImageNet-initialised |
| Head | single linear layer to 7 logits |
| Loss | binary cross-entropy per instrument |
| Class weighting | positive weight = negative/positive ratio, clipped at 20 |
| Augmentation | random resized crop to 224, colour jitter |
| Optimiser | AdamW, one-cycle schedule, lr 3e-4 |
| Epochs | 3 |
| Batch size | 64 |

**Binary cross-entropy per instrument, not softmax.** Several tools are in view
at once — the grasper appears in two thirds of all frames, usually alongside
something else — so the labels are not mutually exclusive.

**Weighted positives, and the clip matters.** The computed weights were:

```
Grasper 1.0   Hook 1.0   SpecimenBag 13.3   Irrigator 15.5
Bipolar 19.4   Clipper 20.0   Scissors 20.0
```

Scissors and Clipper both hit the clip. Their true negative/positive ratios are
roughly 53 and 32, so the two rarest instruments are deliberately
*under*-corrected. That choice has consequences, discussed below.

## Results

On four held-out operations, 9,006 frames.

| Instrument | Precision | Recall | F1 | Support | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Hook | 0.943 | 0.940 | **0.941** | 5,298 | 299 | 320 |
| Grasper | 0.822 | 0.928 | **0.872** | 6,162 | 1,237 | 445 |
| SpecimenBag | 0.634 | 0.816 | **0.713** | 412 | 194 | 76 |
| Clipper | 0.973 | 0.518 | **0.676** | 282 | 4 | 136 |
| Bipolar | 0.533 | 0.849 | **0.655** | 284 | 211 | 43 |
| Scissors | 0.794 | 0.256 | **0.388** | 195 | 13 | 145 |
| Irrigator | 0.245 | 0.835 | **0.379** | 266 | 684 | 44 |

**Macro F1: 0.661**

### Per operation

| Operation | Frames | Macro F1 |
|---|---:|---:|
| video17 | 1,304 | 0.803 |
| video19 | 2,424 | 0.748 |
| video11 | 3,220 | 0.573 |
| video15 | 2,058 | 0.505 |

**Spread: 0.298 across four operations.** With a test set this small, that spread
is the honest indication of how wide the confidence interval on 0.661 really is.

## Failure analysis

### The class weighting fixed learning and broke calibration

| Instrument | Best threshold | F1 at 0.5 | F1 at best |
|---|---:|---:|---:|
| Grasper | 0.50 | 0.872 | 0.872 |
| Hook | 0.50 | 0.941 | 0.941 |
| SpecimenBag | 0.85 | 0.713 | 0.780 |
| Clipper | 0.15 | 0.676 | 0.719 |
| Scissors | 0.15 | 0.388 | 0.513 |
| Bipolar | 0.90 | 0.655 | **0.872** |
| Irrigator | 0.95 | 0.379 | **0.603** |

Four of seven instruments gain more than 0.05 from moving the threshold, and two
gain more than 0.2. Macro F1 at per-instrument thresholds is **0.757** against
0.661 at a fixed 0.5 — a ten-point swing from the decision rule alone.

This is a different failure from not recognising the instrument. The model ranks
bipolar and irrigator frames well; it simply outputs probabilities shifted
upward, because weighting the positive class is exactly a shift of the operating
point. The two instruments needing a *lower* threshold (scissors, clipper at
0.15) and the two needing a *higher* one (bipolar 0.90, irrigator 0.95) are
separate problems that a single global cut cannot serve.

**These thresholds were chosen on the test set, which is not a legitimate
result.** The correct procedure is to hold out a fifth operation as a validation
set, select thresholds there, and report on the remaining three. 0.757 is an
upper bound on what calibration could buy, not a number I have earned.

### Two rare instruments, opposite pathologies

| | Precision | Recall | FP | FN | Weight |
|---|---:|---:|---:|---:|---:|
| Scissors | 0.794 | **0.256** | 13 | 145 | 20.0 (clipped from ~53) |
| Irrigator | **0.245** | 0.835 | 684 | 44 | 15.5 |

Similar prevalence, similar weights, inverted failures.

**Scissors:** the model almost never claims it, and is usually right when it
does. It misses 145 of 195. Its weight was clipped at 20 against a true ratio of
53, so it received under half the correction the imbalance called for.

**Irrigator:** the model shouts irrigator constantly — 684 false positives
against 266 true instances. Here the weighting over-corrected.

The clip is implicated in one and not the other, which means a single clipping
rule is the wrong instrument for this job.

### The scissors failure is diversity, not imbalance

Every one of the twelve most-confident scissors misses scored **p = 0.00**. Not
borderline — the model was certain. Yet its precision is 0.794, so it has
learned *a* scissors representation, just an extremely narrow one.

The misses cluster in time rather than scattering:

- video19 — frames 1589, 1590, 1610, 1617 (a 28-second window)
- video11 — frames 2120, 2360, 2373, 2374, 2378
- video15 — frames 483, 487, 752

Checking the full dataset explains why. Scissors appear a median of **32 frames
per operation**, range 13 to 84, and in many operations as a single unbroken
episode — video01 (19 frames, 100% dense), video03 (21, 100%), video05 (33,
100%), video10 (13, 100%), video13 (34, 100%). In others they appear in two or
three scattered moments. The instrument is used once, to divide the cystic duct
after clipping, and then put down.

**So the 857 training frames are not 857 independent examples.** They are
roughly 16 to 25 distinct scissors episodes, each sampled a few dozen times at
one-second intervals. Frames one second apart in the same cut are near-duplicates
of each other.

The model has seen scissors in about twenty situations, and the four held-out
operations are not among them. More weighting, or lifting the clip from 20 to
53, would make it *predict* scissors more often without making it *recognise*
them better. This is a data-diversity problem, and the fix is the other 60
operations in Cholec80, not more epochs or a larger backbone.

Looking at the frames supports this: in most of them the obvious, dominant
instrument is a grasper holding tissue, with surgical clips already visible on
the duct, and the scissors is a second instrument entering from the upper right
— frequently at the edge of the circular endoscope view or partly occluded.

### What the model confuses, corrected for base rate

Raw co-occurrence is misleading here. The analysis reports that 52% of the
grasper's false positives have the hook present — but the hook is present in
58.8% of all test frames, so that is *below* base rate and means nothing. The
same applies to most of the table.

Correcting for prevalence leaves two real confusions:

| False positive on | Actually present | Share | Base rate | Lift |
|---|---|---:|---:|---:|
| Scissors | Clipper | 46% | 3.1% | **15×** |
| Bipolar | Clipper | 26% | 3.1% | **8×** |

One cluster, and it is the clip-applier family. Scissors, bipolar and clipper
are all thin shafts terminating in a small hinged metal jaw, and at 224×224 the
feature that separates them is a few pixels wide. This points at input
resolution or an instrument-centred crop, not at more data.

### video15

video15 scores 0.505 against video17's 0.803. Nearly a third of a point of
spread across four operations, which is more variance than the headline number
admits. Identifying what is different about that operation — lens clarity,
bleeding, camera angle, an instrument used atypically — is the next thing I
would do, and it is not yet done.

### What I would do next, in order

1. **Per-instrument thresholds chosen on a validation operation.** Worth up to
   0.10 macro F1, costs one more held-out surgery, and makes the number
   defensible.
2. **Replace the fixed clip with per-instrument weight tuning.** Scissors and
   irrigator need corrections in opposite directions; one rule cannot do both.
3. **All 80 operations, not 20.** The scissors analysis says the limit is the
   number of distinct episodes seen, and that scales with operations, not
   frames.
4. **Higher input resolution or an instrument-centred crop**, to attack the
   clip-applier confusion specifically.
5. **Temporal context.** Every decision here is made from a single frame. A
   surgeon knows scissors are imminent because clips were just placed — and the
   clips are visible in these very frames. A model with a few seconds of history
   should not miss an entire cutting episode.

Not on this list: a bigger backbone, or more epochs. Nothing in the failures
points there.

## Reproducing this

```bash
# 1. Cholec80, 69.7 GB. Videos and annotations sit at the top level of the zip.
curl -L -o cholec80.zip https://s3.unistra.fr/camma_public/datasets/cholec80/cholec80.zip
unzip -q cholec80.zip "*tool_annotations*" "*videos/video0*" "*videos/video1*" "*videos/video20*"

# 2. Frames at 1 fps, joined to their labels
python3 prep.py --root . --out ./data --videos 20

# 3. Train, holding out whole operations
python3 train_tools.py --data ./data --epochs 3 --test-videos 4

# 4. Failure analysis
python3 analyse.py --data ./data --out ./analysis
```

Frame extraction takes about 45 minutes on two CPU cores; training runs in under
an hour on a single T4.

## Limitations

- **20 of 80 operations.** The result may not hold across all thirteen surgeons
  in the full dataset.
- **Four held-out operations.** The 0.298 per-operation spread is the honest
  measure of how uncertain 0.661 is.
- **The 0.757 figure is not earned.** Thresholds were selected on the test set;
  treat it as an upper bound on what calibration could achieve.
- **Single-frame classification.** The model has no access to what came before,
  which is information a surgeon uses constantly.
- **Presence, not localisation.** This reports what is in frame, not where.

## Licence and attribution

Cholec80 is released by the CAMMA group, Université de Strasbourg, under
CC-BY-NC-SA 4.0. Non-commercial use only.

> A. P. Twinanda, S. Shehata, D. Mutter, J. Marescaux, M. de Mathelin, N. Padoy,
> *EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos*,
> IEEE Transactions on Medical Imaging, 2017.

Code in this repository is mine.
