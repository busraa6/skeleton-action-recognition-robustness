# Skeleton action recognition under corrupted input

ST-GCN and CTR-GCN trained on the official NTU RGB+D 60 benchmarks, and tested on what real skeleton trackers
deliver: a moved camera, jittery coordinates, missing joints, occluded body parts, frozen frames and actions
that are only partly observed. Both models share one backbone, so any difference comes from the graph
convolution alone. A second pair of models is trained with corruption-aware augmentation to measure how much of
the lost accuracy can be recovered.

- Original project: spring 2026, YZV 416E Computer Vision, Istanbul Technical University, team SeeAI with
  Gonca Kaplan and Umut Çalıkkasap.
- Rebuilt: December 2026. The rebuild trains on the official cross-subject and cross-view splits with two
  bodies and full-length sequences, puts both models on a matched backbone, extends the robustness test to 24
  conditions, adds corruption-aware training, and makes the whole experiment one reproducible Kaggle notebook.
- **Data: NTU RGB+D 60** (Kinect v2 skeletons recorded at the ROSE Lab, Nanyang Technological University;
  released 2016), 56,578 sequences of 60 actions by 40 subjects from 80 camera viewpoints. All numbers below are
  on the official test splits of this release.

![One test sequence of "throw" under each corruption, with each model's prediction](docs/figures/corruptions.gif)

One cross-subject test sequence under five corruptions. Grey shows the clean skeleton where joints were moved or
removed; below each panel is every model's prediction for the whole sequence. With 5 cm noise or the right arm
occluded, the two standard models predict the wrong action, while the corruption-aware CTR-GCN keeps it.

## Techniques

| Technique | Where it is used |
|---|---|
| Spatial-temporal graph convolution | Skeleton as a graph of 25 joints; graph convolution over joints in each frame, then a 9 x 1 temporal convolution over frames (10 blocks, 64-128-256 channels) |
| ST-GCN | Fixed skeleton graph split into three partitions (self, towards the centre, away from the centre) with learnable edge-importance weights |
| CTR-GCN | Channel-wise topology refinement: per sample and per channel group, a learned correlation between joints (tanh of feature differences) is added to the skeleton graph |
| Joint and bone streams | Bones (joint minus parent joint) computed inside the model from the input joints, so a corrupted joint also corrupts its bones; 6 input channels |
| Two-person input | Both bodies pass the backbone, features are averaged over bodies (19% of the sequences have two people) |
| Temporal resampling | Each sequence's valid frames resampled to 128 stored frames (float16), model input of 64 frames cut and resampled on the GPU |
| Augmentation | Random temporal crop (50-100% of the sequence) and random 3D rotation; corruption-aware training adds rotation up to 45 degrees about the vertical axis and one random corruption per sequence with probability 0.5 |
| Training | SGD with Nesterov momentum, warm-up and cosine schedule, weight decay on weights only, mixed precision (fp16), two GPUs used for two runs at a time |
| Robustness benchmark | 24 test conditions drawn from fixed random seeds, so every model sees exactly the same corrupted sequences |
| Early recognition | The model sees only the first 25, 50 or 75% of the action, resampled to the full input length |

## Results

| Model | Training | Parameters | X-Sub top-1 | X-Sub top-5 | X-View top-1 | X-View top-5 | Training time (T4) |
|---|---|---|---|---|---|---|---|
| ST-GCN | standard | 3.14 M | 88.9% | 98.2% | 93.6% | 99.2% | 84 min |
| CTR-GCN | standard | 3.38 M | **89.4%** | 98.1% | **94.6%** | 99.3% | 177 min |
| ST-GCN | corruption-aware | 3.14 M | 87.6% | 97.8% | | | 85 min |
| CTR-GCN | corruption-aware | 3.38 M | 89.2% | 98.2% | | | 178 min |

30 epochs, one run each (seed 0), last epoch reported; the test set is never used for model selection.

**Robustness (cross-subject, top-1).** Mean is over the 20 corruption conditions (all except clean and early
observation).

| Condition | ST-GCN | CTR-GCN | ST-GCN, corruption-aware | CTR-GCN, corruption-aware |
|---|---|---|---|---|
| clean | 88.9% | 89.4% | 87.6% | 89.2% |
| camera moved 90 degrees | 83.9% | 86.3% | 85.6% | 88.1% |
| noise 1 cm | 64.0% | 78.0% | 86.8% | 88.1% |
| noise 5 cm | 13.9% | 9.0% | 81.3% | 83.5% |
| 5 joints missing | 58.5% | 34.1% | 84.9% | 86.4% |
| right arm occluded | 67.4% | 59.5% | 71.7% | 73.7% |
| torso and head occluded | 67.1% | 54.2% | 85.2% | 86.8% |
| 50% of frames frozen | 50.4% | 55.7% | 74.8% | 78.1% |
| first 50% observed | 69.8% | 73.9% | 68.3% | 73.4% |
| **mean of 20 corruptions** | 65.5% | 61.6% | 83.4% | **85.3%** |

All 24 conditions for all six models are in [results/robustness.csv](results/robustness.csv).

![Top-1 accuracy under each corruption, cross-subject](docs/figures/robustness.png)

- **On clean data the two models are close.** CTR-GCN is 0.5 points better on cross-subject and 1.0 point
  better on cross-view, at about twice the training time on the same backbone.
- **Both standard models are fragile to sensor errors.** Gaussian noise of 2 cm per coordinate drops ST-GCN to
  34% and CTR-GCN to 54%, and 5 cm leaves both near chance. With five joints missing, CTR-GCN keeps 34%
  against 59% for ST-GCN, and it loses more under every occlusion. A likely reason is that CTR-GCN computes its
  joint-to-joint topology from the input features of each sample, so a zeroed joint corrupts the connections
  of every other joint, while ST-GCN's fixed graph contains the damage to the neighbours.
- **Corruption-aware training removes most of the gap at almost no cost.** The mean over the 20 corruptions
  rises from 61.6% to 85.3% for CTR-GCN and from 65.5% to 83.4% for ST-GCN, while clean accuracy drops by
  only 0.3 and 1.4 points. With this training, CTR-GCN is the more robust of the two in every condition.
  Occluding the right arm stays the hardest case (74%), because most actions in NTU are performed with the
  right hand.
- **Viewpoint matters little.** Rotating every test sequence by 90 degrees costs the standard models 3 to 5
  points, as both are already trained with small random rotations.
- **Half of an action is enough for most classes.** After 50% of the sequence both models reach 70 to 74%, and
  after 75% they are within 1.5 points of the full sequence. Corruption-aware training does not help here,
  since a cut-off action is not a corruption it has seen.

![Recognising an action before it ends](docs/figures/early.gif)

**Per action.** The hardest actions are those whose difference lies in the hands and fingers, which the 25
Kinect joints barely capture: writing (52% for both models), playing with a phone, typing and reading. The most
common confusions are writing and typing, writing and reading, and putting on and taking off a shoe, where the
skeleton motion is nearly the same played forwards or backwards.

![The 15 hardest actions](docs/figures/hardest_actions.png)

![Showcase test sequences as motion trails](docs/figures/gallery.png)

The animated figures use, for each showcase action, the first cross-subject test sequence that the standard
CTR-GCN classifies correctly on clean input; their predictions under corruption are not selected.

## Data

[NTU RGB+D 60](https://rose1.ntu.edu.sg/dataset/actionRecognition/) by the ROSE Lab at Nanyang Technological
University, Singapore, available for academic research under its release agreement. The experiment uses the
preprocessed skeleton files `NTU60_CS.npz` and `NTU60_CV.npz` from the Kaggle dataset
[jarex616/ntu-rgb-d-60-skeleton-data-npz](https://www.kaggle.com/datasets/jarex616/ntu-rgb-d-60-skeleton-data-npz)
(the layout used by CTR-GCN: up to 300 frames, two bodies, 25 joints, coordinates in metres centred on the
spine of the first frame). No data is stored in this repository.

| Split | Train | Test | Rule |
|---|---|---|---|
| Cross-subject (X-Sub) | 40,091 | 16,487 | 20 subjects for training, the other 20 for testing |
| Cross-view (X-View) | 37,646 | 18,932 | cameras 2 and 3 for training, camera 1 for testing |

Sequences have a median of 75 to 80 frames (32 to 300). A missing body or joint is stored as zeros, and the
corruptions use the same convention.

## Method

**Models.** Both models use the same ten blocks (channels 64, 64, 64, 64, 128, 128, 128, 256, 256, 256, with
temporal stride 2 at the first 128 and 256 block), batch normalisation of the input per joint and coordinate,
residual connections, global average pooling over frames, joints and bodies, and a linear classifier. Only the
graph convolution differs:

- **ST-GCN** multiplies the features by three normalised adjacency matrices (self, inward and outward edges), each
  scaled by a learnable edge-importance mask.
- **CTR-GCN** adds to each of the three matrices a refined topology computed per sample: features are reduced to
  one eighth of the channels, averaged over time, and the correlation between joints i and j is
  tanh(f(x_i) - g(x_j)) per channel, scaled by a learnable factor.

**Training.** 30 epochs, batch size 64, SGD with Nesterov momentum 0.9, learning rate 0.1 with 5 warm-up epochs
and cosine decay, weight decay 4e-4 on weights only, mixed precision, cross-entropy loss. Each sequence is
stored once at 128 frames; every training step cuts a random window and resamples it to 64 frames on the GPU.

**Test conditions.** Applied to the 64-frame input of every test sequence, with a random generator seeded per
condition:

| Condition | Levels |
|---|---|
| viewpoint: rotation about the vertical axis | 15, 30, 45, 60, 90 degrees |
| Gaussian noise on every coordinate | 1, 2, 5, 10 cm |
| missing joints (random joints set to zero in all frames) | 1, 3, 5, 10 |
| occluded body part (all its joints set to zero) | left arm, right arm, legs, torso and head |
| frozen frames (a random block repeats the frame before it) | 10, 25, 50% of the frames |
| early observation (only the first part of the action, resampled to 64 frames) | 25, 50, 75% |

**Corruption-aware training.** Rotation about the vertical axis of up to 45 degrees instead of 17, and with
probability 0.5 one corruption per sequence: noise up to 5 cm, 1 to 8 missing joints, one occluded body part,
or 10 to 50% frozen frames. Early observation is not part of it, so that condition measures transfer.

## Reproduce

The experiment runs on Kaggle (GPU T4 x2, about 8 hours for all six runs). The notebook builder writes the
package into a notebook together with the commands:

```bash
pip install -r requirements.txt
python kaggle/make_notebook.py --stage smoke --out build/smoke            # 150 steps per model, a few minutes
python kaggle/make_notebook.py --stage full --epochs 30 --out build/full  # the six runs and the evaluation
kaggle kernels push -p build/full
```

Attach the dataset `jarex616/ntu-rgb-d-60-skeleton-data-npz`. The notebook writes `results/` (merged
`robustness.csv`, `per_class.json`, `summary.json`) and `runs/` (model weights, logs and training history per
run). The animated figures need the trained models and a few test sequences, so they come from a second,
CPU-only notebook that reads the first notebook's output:

```bash
python kaggle/make_notebook.py --stage demo --out build/demo
kaggle kernels push -p build/demo
```

The figures are then drawn locally:

```bash
python -m skeleton_robustness.plots --results results --figures docs/figures
python -m skeleton_robustness.animate --demo demo --figures docs/figures
```

## Repository layout

```text
skeleton_robustness/
  graph.py       NTU skeleton graph, body parts, action names
  data.py        loading the official splits, resampling, float16 cache
  models.py      shared backbone with ST-GCN or CTR-GCN graph convolution, joint and bone streams
  transforms.py  GPU augmentation and the test corruptions
  train.py       training loop
  evaluate.py    robustness benchmark, per-class accuracy and confusion, merging of runs
  demo.py        predictions on showcase sequences for the animated figures
  plots.py       result figures
  animate.py     animated skeleton figures
kaggle/make_notebook.py   builds the Kaggle notebooks
results/                  merged results and the history and log of every run
docs/figures/             figures in this README
```

## Changes from the original project

| Original (spring 2026) | Rebuild (December 2026) |
|---|---|
| Preprocessed 30-frame, single-body skeletons with a random train/test split | Official NTU RGB+D 60 cross-subject and cross-view splits, two bodies, full-length sequences |
| ST-GCN baseline and a lightweight four-block CTR-GCN | Ten-block backbone shared by both models, so the comparison isolates the graph convolution |
| Bone stream precomputed from clean joints | Bones computed inside the model, so corruptions reach joints and bones consistently |
| Tests for missing joints, noise and shortened sequences | 24 conditions with fixed seeds, identical inputs for every model, plus viewpoint, occlusion and frozen frames |
| Early recognition by keeping the first 15 frames | The observed part of the action resampled to the full input length |
| One training recipe with mild augmentation | Standard and corruption-aware training compared as separate models |
| Notebook | Python package and a reproducible Kaggle notebook |

## References

- A. Shahroudy, J. Liu, T.-T. Ng, G. Wang. NTU RGB+D: A Large Scale Dataset for 3D Human Activity Analysis. CVPR 2016.
- S. Yan, Y. Xiong, D. Lin. Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition. AAAI 2018.
- Y. Chen, Z. Zhang, C. Yuan, B. Li, Y. Deng, W. Hu. Channel-wise Topology Refinement Graph Convolution for Skeleton-Based Action Recognition. ICCV 2021.

The models here are reimplementations following these papers, not the authors' code.

## Authors

- Büşra Şahin ([busraa6](https://github.com/busraa6)): data curation and preprocessing in the original project; the rebuild.
- Gonca Kaplan ([itu-itis23-kaplang22](https://github.com/itu-itis23-kaplang22)): model pipeline and training in the original project.
- Umut Çalıkkasap: evaluation, analysis and report in the original project.

## License

MIT, see [LICENSE](LICENSE). The NTU RGB+D data is not covered by this license.
