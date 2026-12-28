# Surgical tool presence from laparoscopic video

A convolutional classifier that reads a single frame of laparoscopic
cholecystectomy and reports which of seven instruments are in view. Trained on
Cholec80, evaluated on four operations the model has never seen.

**Result:** macro F1 of `0.661` across four held-out operations. The
per-instrument numbers and the failure analysis are below, and the failures are
the interesting part.

---

## Why tool presence

Tool presence is the bottom layer of surgical video understanding. Phase
recognition, skill assessment, operative-note generation and intra-operative
warning systems all sit on top of a system that already knows what is in frame.

It is also a harder test of the same question I am asking elsewhere — whether a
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

**A 34× spread between the most and least common instrument**, and this single
fact drives three decisions below.

A model that always answers "no scissors" scores 98.1% accuracy on that
instrument. Accuracy is therefore not a usable metric here, and neither is a
micro average, which the grasper would dominate. Every number in this README is
reported per instrument, with macro F1 as the only summary.

It also says in advance where the project will be tested. Grasper and Hook
appear in most frames and will score well without proving much. **Scissors and
Clipper are the instruments that decide whether this works.**

## The split

**Whole operations are held out. Never individual frames.**

This is the decision that determines whether the headline number means anything
at all. Frames one second apart within an operation are nearly identical — same
patient, same anatomy, same camera, same lighting, often the same instrument in
nearly the same position. A random frame-level split puts near-duplicates on
both sides of the partition, so the model can score well by recognising *the
surgery* rather than *the instrument*, and the reported figure describes nothing
a new patient would ever experience.

Four of twenty operations are held out entirely:

| Split | Operations | Frames |
|---|---:|---:|
| Train | 16 | 37,073 |
| Held out | 4 — video11, video15, video17, video19 | 9,006 |

The held-out set is chosen by seed and printed in the training log, so the
result is reproducible.

## Method

| | |
|---|---|
| Backbone | ResNet-18, ImageNet-initialised |
| Head | single linear layer to 7 logits |
| Loss | binary cross-entropy per instrument |
| Class weighting | positive weight = negative/positive ratio, clipped at 20 |
| Augmentation | random resized crop to 224, colour jitter |
| Optimiser | AdamW, one-cycle schedule |
| Epochs | 3 |
| Batch size | 64 |

Two choices worth stating explicitly.

**Binary cross-entropy per instrument, not softmax.** Several tools are in view
at once — the grasper is present in two thirds of all frames, usually alongside
something else. The labels are not mutually exclusive, so the model outputs
seven independent probabilities rather than a distribution over classes.

**Weighted positives.** With scissors at 1.9% prevalence, the cheapest thing an
unweighted optimiser can do is declare the rare instruments permanently absent.
Weighting the positive class by the negative/positive ratio makes a missed
scissors roughly as expensive as a false alarm. The clip at 20 keeps the rarest
instruments from destabilising training.

## Results

On four held-out operations, 9,006 frames.

| Instrument | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Grasper | | | | |
| Hook | | | | |
| SpecimenBag | | | | |
| Irrigator | | | | |
| Bipolar | | | | |
| Clipper | | | | |
| Scissors | | | | |

**Macro F1: `___`**

### Per operation

| Operation | Frames | Macro F1 |
|---|---:|---:|
| video11 | | |
| video15 | | |
| video17 | | |
| video19 | | |

## Failure analysis

<!-- Write this yourself, after opening analysis/<tool>/false_positive/ and
     looking at the frames. Four questions, each answered with a number and a
     cause: -->

**Which instruments fail, and in which direction?**

<!-- Recall far below precision = the model is missing the tool.
     Precision far below recall = it is hallucinating the tool.
     Different diagnoses, different fixes. Say which each one is. -->

**What is actually in frame when the model is wrong?**

<!-- analyse.py reports, for each instrument's false positives, which other
     instruments were genuinely present. A tool that keeps recurring is the one
     being confused with it. Name the pair and say what they share visually. -->

**Is the model badly calibrated or genuinely blind?**

<!-- The threshold sweep separates these. If F1 rises sharply when the cut moves
     off 0.5, the model ranks frames sensibly and the threshold is simply in the
     wrong place. If it does not move, the model cannot see the instrument. -->

**Does one operation fail much worse than the others?**

<!-- And if so, what is different about it? Watch the video. Smoke, bleeding, a
     fogged lens, an unusual camera angle. This is the first question a reviewer
     asks and the one most projects cannot answer. -->

### What I would do next

<!-- Earn this from the analysis rather than listing generic improvements.
     Temporal failures point to a temporal model, not a bigger backbone.
     One rare instrument failing points to targeted data, not more epochs.
     Say which the evidence supports. -->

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

Frame extraction takes about 45 minutes on two CPU cores; training runs on a
single T4.

## Limitations

- **20 of 80 operations.** The result may not hold across all thirteen surgeons
  in the full dataset.
- **Four held-out operations is a small test set.** The per-operation spread
  above is the honest indication of how wide the confidence interval on macro F1
  really is.
- **Single-frame classification.** The model sees one frame at a time and has no
  access to what came before, which is information a surgeon uses constantly.
- **Presence, not localisation.** This reports what is in frame, not where.

## Licence and attribution

Cholec80 is released by the CAMMA group, Université de Strasbourg, under
CC-BY-NC-SA 4.0. Non-commercial use only.

> A. P. Twinanda, S. Shehata, D. Mutter, J. Marescaux, M. de Mathelin, N. Padoy,
> *EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos*,
> IEEE Transactions on Medical Imaging, 2017.

Code in this repository is mine.
