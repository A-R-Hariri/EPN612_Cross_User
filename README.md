# Cross-User Zero-Shot EMG Gesture Classification on EMG-EPN-612

Research code for zero-shot cross-user surface EMG gesture classification. Models are trained on one group of users and tested on a different group of users. At test time, no calibration data, no fine-tuning, and no per-user statistics of any kind are used.

This code is part of the MSc thesis at the Institute of Biomedical Engineering, University of New Brunswick, on user-invariant, calibration-free myoelectric control.

This repository is the **offline** part of the work. The **online** part, a real-time Fitts' law test with a Myo armband, is in [Fitts_Law_with_Physics](https://github.com/A-R-Hariri/Fitts_Law_with_Physics).

## Paper

This paper uses both repositories (paper 1): https://doi.org/10.48550/arXiv.2610.24802

- This repository: trains the calibration-free (cross-user) models and gives the offline results.
- [Fitts_Law_with_Physics](https://github.com/A-R-Hariri/Fitts_Law_with_Physics): runs the online study with those models and gives the online results.

## Goal

Normal myoelectric classifiers need a calibration session for each user, because surface EMG is different between users: amplitude, electrode position over the muscles, fat under the skin, and frequency content all change. The question here is: can one fixed model, trained on hundreds of users, work for a new user with zero calibration data?

Mean accuracy alone is not the goal. Take a model with 90 percent mean accuracy, where some users get 100 percent and others drop to 60 percent. We consider it worse than a model with 82 percent mean, where every user is between 75 and 90 percent. For mouse control or a prosthesis, a user at the low end has a device that does not work, no matter how high the mean is. So the main metric is balanced accuracy per test user over the 280 test users, reported as mean and standard deviation together. The spread matters as much as the mean.

## Dataset

EMG-EPN-612, recorded with the Myo armband: 8 channels, 200 Hz, signed 8-bit ADC.

Five classes are used: NM (rest, no motion), HC (hand close, fist), FX (flexion, waveIn), EX (extension, waveOut), HO (hand open). The dataset also has a pinch gesture (class 5). It is removed during preprocessing.

After windowing there are many more rest windows than gesture windows. So rest windows are subsampled 4:1 in every preprocessing variant. This is also why balanced accuracy is the main metric.

Put the raw dataset in `EPN612/` in the repository root. The dataset is shared by its original authors.

### Fixed split

The split is fixed and never shuffled. This keeps results comparable with earlier EPN-612 work and across runs of this repository.

| Split | User IDs (from 1) | Subject IDs in code (from 0) | Count | Use |
|---|---|---|---|---|
| Train | 1 to 306 | 0 to 305 | 306 | Training |
| Validation | 307 to 332 | 306 to 331 | 26 | Early stopping, learning rate schedule, model selection |
| Test | 333 to 612 | 332 to 611 | 280 | Zero-shot testing |

`VAL_CUTOFF = 332` is the boundary between validation and test (counting from 0). Per-user result arrays use the index `subject_rel = subject - VAL_CUTOFF`.

Seeds only change the weight initialization and the batch order. We also tried random user splits with six seeds. The variance between splits was smaller than the sampling error from the finite number of test users. So we use the fixed split everywhere and not K-fold.

### Input scaling

Every raw-input model divides its input by `128.0` inside `forward`. This only scales the signed 8-bit Myo values. It is not normalization. The network sees the original EMG waveform.

Per-window and per-channel z-score normalization were both tested, and both were worse than raw input with this encoder. Per-user normalization is not allowed, because any per-user statistic breaks the zero-shot setup. The only adaptive method kept is `RunningNorm`, which estimates channel statistics online from unlabeled streaming data. It is explained below.

## Files

```
EPN612.py             LibEMG Dataset class for EMG-EPN-612; converts JSON to HDF5
process_epn612.py     Windowing; makes the four preprocessing variants
models.py             Model architectures and loss functions
utils.py              Hyperparameters, data loaders, samplers, training loops, evaluation,
                      RunningNorm, feature extraction, GPU augmentation

cross_feats.py        Feature set grid search, 11 groups x 4 shallow models (DDP)
cross_models.py       Architecture comparison on the fixed split (DDP)
cross_mhcnn.py        Proposed model, full loss comparison, RunningNorm evaluation
inc_mhcnn.py          Sweep over number of users and number of repetitions
inc_mhcnn_aug.py      Same sweep with data augmentation on the GPU

within_mhcnn.py       Within-user MHCNN, all 612 users, repetition sweep, optional fine-tuning
within_cnnhcf.py      Within-user CNN on sub-window features
within_lstmhcf.py     Within-user LSTM on sub-window features
within_mlp.py         Within-user MLP on full-window features
within_lda.py         Within-user LDA baseline

analysis_pca.py       PCA plots of the embedding space from saved checkpoints
analysis_taxonomy.py  Per-user failure-mode analysis (ASI and RLI) and population statistics
eval_sgt_cross.py     Tests the cross-user models on the calibration data of the online study participants
paper1_offline.py     Reproduces the offline numbers of Paper 1
```

`models.py` is the same file as in [Fitts_Law_with_Physics](https://github.com/A-R-Hariri/Fitts_Law_with_Physics), so models trained here load directly in the online test.

## Requirements

```bash
pip install torch numpy scipy scikit-learn pandas matplotlib h5py libemg tqdm filelock statsmodels
```

`cross_feats.py` and `cross_models.py` run with `torchrun`. `analysis_pca.py` also needs `torchview` and `cairosvg` for the architecture graph.

## Data pipeline

### Step 1: JSON to HDF5

`EPN612.py` defines `EMGEPN612`, a LibEMG `Dataset` class. The first call to `prepare_data()` converts the JSON file of each user into an HDF5 file in `EPN612_PROCESSED/`. Each repetition has the raw EMG, gesture label, subject ID, repetition number, and the activity start and end points `pb` and `pe` from the JSON `groundTruth` field. The training and testing repetition blocks of the original dataset are merged into one repetition list per user.

### Step 2: Windowing

```bash
python process_epn612.py
```

Run it once. It also does Step 1 if needed. Windows have shape `(N, 8, 40)`: 8 channels and 40 samples at 200 Hz (200 ms), with a step of `INC = 5` samples (25 ms). Rest windows are subsampled 4:1 in all four variants. The four variants are:

| Variant | How it is made |
|---|---|
| `raw` | Windows over the full repetition, with no cutting in time. Default for training and for the main test set. |
| `segmented` | For each gesture repetition, an energy-based detector finds the active part: squared amplitude of the channel with the most energy, smoothed, with a relative threshold of 0.25. Frames outside the active part are removed. Rest repetitions are not changed. |
| `relabeled` | Same boundaries as `segmented`, but the frames before the start and after the end are labeled as rest instead of removed. This adds realistic transition data to the rest class. |
| `standard` | One population amplitude threshold (training rest mean plus 3 standard deviations), used with a sliding-window energy detector. The threshold comes only from training data and is used the same way on all splits. |

Each variant is saved in `pickles/`:

```
{train,val,test}_windows_{variant}.npy    (N, 8, 40) float32
{train,val,test}_meta_{variant}.npy       dict: classes, subjects, reps, base_class
{train,val,test}_data_{variant}.npy       pickled OfflineDataHandler, used by the within-user scripts
```

## Models

All models are in `models.py`. Raw-input models apply `x / 128.0` inside the model.

**MHCNN** (proposed, about 89k parameters). Three parallel `Conv1d` branches on the raw 8-channel window, kernel size 8, dilations 1, 2, and 4. This gives time spans of about 40, 80, and 160 ms at the same time, instead of one after another. The branch outputs are joined into 96 channels and go through a fourth `Conv1d` with kernel size 4, then `AdaptiveAvgPool1d(1)`, a 128-unit GELU layer, and a 128-dimensional embedding. The classifier is one linear layer on the embedding. Because of the adaptive pooling over time, the model does not care where in the window the contraction is.

**MHCNN_GRL**. MHCNN with a gradient reversal layer and a 306-class user identity head, for adversarial training against user identity.

**CNN**. One-scale `Conv1d` stack (kernels 4, 3, 3). Ablation that shows how much the parallel dilated branches help.

**LSTM**. Three-layer bidirectional LSTM over the 40 raw time steps.

**MLP**. Three-layer fully connected network on hand-crafted features from the full window.

**LSTM_HCF**. Three-layer LSTM on sub-window features. The 40-sample window is split into `N_SUB = 4` sub-windows of 10 samples, which gives a `(4, F)` sequence.

**CNN_HCF**. 1D CNN on the same sub-window features, transposed to `(B, F, 4)` so features are channels and sub-windows are time.

## Loss functions

All losses take `(logits, labels, ...)` or `(emb, logits, labels)`. You can switch between them with the `CONFIGS` dictionary in the training scripts.

| Key | Class | Description |
|---|---|---|
| `base` | `BaseLoss` | Cross entropy |
| `rest` | `RestLoss` | CE with more weight on wrong gesture predictions and on rest predicted as a gesture |
| `act` | `ActiveLoss` | CE with more weight on gesture samples |
| `cvar` | `CVaRLoss` | CE only on the hardest `alpha` part of each batch (default 0.3) |
| `std` | `STDLoss` | Class-balanced CE plus a penalty on the standard deviation of the batch loss |
| `sbj` | `PerSubjectLoss` | Mean loss per user plus standard deviation of loss per user, inside the batch |
| `proto` | `PrototypeLoss` | CE plus a term that pulls each class toward its prototype, no push between classes |
| `1va` | `OneVsAllLoss` | CE plus prototype CE on negative squared distances to class means, with pull and push |
| `ang` | `AngularLoss` | CE plus supervised contrastive term plus an angle penalty between gesture directions, measured from the rest prototype |
| `trp` | `TripletLoss` | CE plus batch-hard triplet loss, with a sampler that gives positives from other users and negatives from the same user |
| `grl` | `MHCNN_GRL` + CE | Adversarial confusion of user identity with gradient reversal |

`AngularLoss` exists because the embedding space is radial, not spherical. Gestures spread out from the rest cluster in different directions. A stronger or weaker contraction moves a window along its direction but does not change its class. Losses that expect round clusters punish this normal intensity spread.

## Augmentation

`AugConfig` and `EMGAugment` in `utils.py` do data augmentation on the GPU. Each transform copies a physical source of difference between users, which otherwise would need more training users:

- **rotate**: shifts the channels in a circle. This copies wearing the armband at a different rotation around the forearm.
- **gain**: scales the amplitude per channel and per sample (log-uniform). This copies electrode contact, tissue thickness, and effort. It targets the user-specific amplitude cue that the encoder otherwise learns.
- **warp**: a smooth multiplying envelope from random points. This copies effort that changes inside a 200 ms window.
- **noise**: zero-mean Gaussian noise at a set SNR per channel, plus a minimum level.

All transforms work on the raw ADC values. They are applied per sample with boolean masks and `torch.where`, with no CPU-GPU sync, and the result is clipped back to the signed 8-bit range. `train_aug` builds the augmented batch with `n_aug` copies, and can also keep one clean copy.

## Training scripts

In every script, the first argument is the GPU index.

### `cross_mhcnn.py`

Proposed model plus the full loss comparison, tested on all four test variants.

```bash
python cross_mhcnn.py <GPU> <TAG> <norm|nonorm> <variant[,variant,...]|all> <train|eval>
```

```bash
# all loss variants, raw windows
python cross_mhcnn.py 0 raw nonorm all train

# only two variants
python cross_mhcnn.py 0 raw nonorm base,trp train

# load checkpoints and test with RunningNorm
python cross_mhcnn.py 0 raw norm base eval
```

Run names are `cross_mhcnn_{TAG}_{variant}`, with `-rn` at the end when `RunningNorm` is on.

`RunningNorm` is a streaming per-channel normalizer. It starts from population statistics computed on the training windows and is updated with an exponential moving average at test time. `TAU = inf` gives an exact cumulative mean, and a finite `tau` gives a fixed-length moving average. It adapts to the channel statistics of a new user without labels, so the setup stays calibration-free. It is the only per-user adaptation in this code. `RN_PRIOR_WEIGHT` sets how strongly the population statistics resist the first batches.

### `cross_feats.py`

Feature set grid search with DDP: LDA, MLP, LSTM_HCF, and CNN_HCF on 11 feature groups (WENG, RMS, HTD, DFTR, ITD, LS4, TDAR, COMB, MSWT, TDPSD, LS9).

```bash
torchrun --nproc_per_node=<N> cross_feats.py <GPU> <TAG> <FEAT[,FEAT,...]>
```

WENG (wavelet energy, one feature per channel) was chosen from this search. It is fixed in the later feature-based scripts.

### `cross_models.py`

Architecture comparison on the fixed split with DDP: LDA, MLP, LSTM_HCF, CNN_HCF, LSTM, CNN, MHCNN, each on WENG features or raw windows.

```bash
torchrun --nproc_per_node=<N> cross_models.py <GPU>
```

### `inc_mhcnn.py` and `inc_mhcnn_aug.py`

Data sweep over the number of training users (1, 2, 4, 8, 16, 32, 64, 128, 196, 306) and repetitions per gesture (1, 2, 4, 8, 16, 24, 32, 40, 50), for three ways of ordering the users.

```bash
python inc_mhcnn.py <GPU> <TAG> <run[,run,...]> <loss_variant>
python inc_mhcnn_aug.py <GPU> <TAG> <run[,run,...]> <loss_variant>
```

Run 0 adds the worst users first, run 1 adds the best users first, and runs above 2 use fixed random orders. Runs 0 and 1 rank users by their within-user balanced accuracy from `checkpoints/within_mhcnn_raw_base/results-15.npy`, so you must run `within_mhcnn.py` first. Batch size is made smaller for small subsets. Results for each cell are added to `figures/{name}-{run}.csv`.

`inc_mhcnn_aug.py` is the same sweep with `EMGAugment` on (`N_AUG = 2`, `KEEP_CLEAN = True`). It shows how much synthetic variation can replace real users.

### Within-user scripts

Within-user models give the best possible accuracy for each user, and the user difficulty ranking used in other scripts.

```bash
python within_mhcnn.py <GPU> <TAG> <rep[,rep,...]> <ft|noft>
python within_cnnhcf.py <GPU> <TAG> <rep[,rep,...]> <ft|noft>
python within_lstmhcf.py <GPU> <TAG> <rep[,rep,...]> <ft|noft>
python within_mlp.py <GPU> <TAG> <rep[,rep,...]> <ft|noft>
python within_lda.py <rep[,rep,...]>
```

One model per user, for all 612 users. The repetition argument sets how many repetitions per gesture are used for training. The other repetitions are used for validation and test. `ft` starts from a cross-user checkpoint instead of random weights. This shows how useful a calibration-free model is as a starting point. These scripts change some global hyperparameters: `BATCH_SIZE = 64`, `PATIENCE = 5`, `LR_PATIENCE = 3`.

## Evaluation

`eval_test` computes four metrics for each test user, and then summarizes them over users:

- accuracy over all windows
- active accuracy, only on non-rest windows
- balanced accuracy, the mean of per-class recall
- macro F1

Per-user values are saved as a `(4, n_subjects)` array in this order, so index 2 is balanced accuracy. Outputs:

```
checkpoints/{name}/results_{tag}.npy    (4, n_subjects) per-user metrics
checkpoints/{name}/preds_{tag}.npy      window-level predictions
checkpoints/{name}/labels_{tag}.npy     window-level labels
checkpoints/{name}/{name}.pt            best-epoch weights
figures/{name}/{tag}.jpg                per-user bar charts, sorted by balanced accuracy
figures/results.csv                     one summary row added per run and test set
```

A model trained on one variant is tested on all four test variants. This shows how much of the result comes from cutting the test data, and not from the model.

Statistical comparison between models follows the same method as the papers: Friedman test over per-subject scores, Wilcoxon signed-rank test for all pairs, Holm-Bonferroni correction, and Cohen's d effect sizes. All tests are paired over the 280 test users.

## Analysis

### `analysis_pca.py`

```bash
python analysis_pca.py <GPU> <TAG> <LOSS>
```

Loads the per-epoch checkpoints of a `cross_mhcnn.py` run, fits PCA on the test embeddings of the best epoch, and saves the plots to `figures/{name}_PCAs_{dims}/`. It is used to check if hard users sit in a separate region of the embedding space or are mixed with the others.

### `analysis_taxonomy.py`

```bash
python analysis_taxonomy.py <GPU> <SPACE[,SPACE]> <RESULTS_TAG>
```

Per-user failure-mode analysis in hand-crafted feature space. It runs separately for each feature space (WENG and HTD by default). For each test user, features are projected onto four principal components, with both a within-user basis and a population basis. Polar coordinates are then taken around the median of that user's rest class. Two indices are computed:

- **ASI**, angular separability index: cosine silhouette over the four gesture classes, using unit directions from the rest origin. Rest is not included, so it only measures gesture identity. We use cosine and not Euclidean distance, because the gesture identity is the angle in the fan. Euclidean distance would count intensity spread as poor class compactness. Low ASI means Type 1 failure: the signals of the gestures cannot be separated.
- **RLI**, rest leakage index: the part of gesture-labeled windows whose radius falls inside the rest region, defined by the 90th percentile of rest radii. The direction matters: it counts gesture windows that fall into rest, not rest windows that spread into gestures. High RLI means Type 2 failure: leakage from behavior or segmentation, which is the part that can be removed.

Thresholds come from the reference group (top quarter of users by cross-user balanced accuracy): ASI at the 25th percentile of reference ASI, and RLI at the 75th percentile of reference RLI. The hard group is the bottom quarter, about 70 users. Thresholds are computed again for each feature space.

The script writes `figures/taxonomy/taxonomy_indices.csv`, `taxonomy_report.txt`, a quadrant figure for each feature space, and index-versus-accuracy scatter plots. It also reports the change in RLI from raw to segmented with a Wilcoxon test, to confirm that segmentation removes the leakage it should remove.

### `eval_sgt_cross.py`

```bash
python eval_sgt_cross.py <GPU>
```

Applies the cross-user checkpoints trained on EPN-612 to the screen-guided training data of the online Fitts' law study participants. This data is collected with `collect.py` in [Fitts_Law_with_Physics](https://github.com/A-R-Hariri/Fitts_Law_with_Physics) and is placed in `user_sgt/{user_id}/`. The held-out validation repetition is used. The script handles the different class order between the online collection and EPN-612. It can also apply the same energy segmentation as the `segmented` variant, and can wrap the model in `RunningNorm` with the population statistics set at the top of the file. This script connects the EPN-612 offline results to the online study participants.

## Reproduce Paper 1 (offline part)

You need:

- the trained cross-user models from `cross_models.py` and `cross_mhcnn.py` (`cross_mhcnn_raw_base`),
- the within-user models from the `within_*.py` scripts (5 repetitions, and the fine-tuned MHCNN with 1 and 5 repetitions),
- the online participants' calibration data in `user_sgt/`, collected with [Fitts_Law_with_Physics](https://github.com/A-R-Hariri/Fitts_Law_with_Physics).

Then run:

```bash
python paper1_offline.py
```

It writes the offline numbers of Paper 1 to `paper1/paper1_offline_report.txt`: MHCNN size, cross-user balanced accuracy of all models with Friedman and Holm-corrected Wilcoxon tests, and within-user balanced accuracy on the test users. It also runs `eval_sgt_cross.py` and writes `paper1/per_subject_model_sgt.csv`. Copy this file to `fitts_results/` in Fitts_Law_with_Physics for the online part.

## Hyperparameters

Defined in `utils.py`. The within-user scripts change some of them, as noted above.

| Parameter | Value | Meaning |
|---|---|---|
| `SEQ` | 40 | Window length in samples (200 ms at 200 Hz) |
| `INC` | 5 | Window step in samples (25 ms) |
| `CH` | 8 | Channels |
| `CLASSES` | 5 | Gesture classes |
| `N_SUB` | 4 | Sub-windows for feature-sequence models |
| `VAL_CUTOFF` | 332 | Validation and test boundary (counting from 0) |
| `BATCH_SIZE` | 2048 | Training batch size |
| `EPOCHS` | 300 | Maximum epochs |
| `PATIENCE` | 15 | Early-stopping patience on validation loss |
| `LR_INIT` | 5e-4 | Adam starting learning rate |
| `LR_FACTOR` | 0.6 | ReduceLROnPlateau factor |
| `LR_PATIENCE` | 7 | ReduceLROnPlateau patience |
| `LR_MIN` | 1e-6 | Minimum learning rate |
| `DROPOUT` | 0.2 | Dropout rate |
| `MARGIN` | 0.5 | Triplet margin |
| `W_HARD`, `W_SOFT` | 1.0, 0.0 | Batch-hard and soft-margin triplet weights |
| `ALPHA_START`, `ALPHA_END`, `WARMUP` | 0.01, 0.25, 25 | Triplet term ramp |
| `TAU` | inf | RunningNorm time constant (inf gives a cumulative mean) |
| `RN_PRIOR_WEIGHT` | 1 | Weight of the population statistics in RunningNorm |
| `SEED` | 13 | Base seed in every script |

Training uses Adam, AMP autocast with `GradScaler`, gradient clipping, `ReduceLROnPlateau` on validation loss, and early stopping that restores the best-epoch weights.

## Main findings

- Parallel dilated branches with adaptive pooling over time on raw EMG work better than the hand-crafted feature pipelines and the one-scale and recurrent models on the cross-user split.
- WENG was as good as or better than every multi-feature set tested, so the feature search ends with one wavelet-energy feature per channel.
- The loss comparison shows where the cross-user limit comes from: the encoder learns user-specific amplitude patterns at the input. The taxonomy and the input-handling work address this.
- The per-user taxonomy finds two different groups of hard users. Type 1 users have low angular separability, and their gestures cannot be separated in feature space. Type 2 users have high rest leakage, which active-region segmentation removes.

Numbers, statistics, and figures are in the thesis and the papers, not in this repository.

## Related repository

[Fitts_Law_with_Physics](https://github.com/A-R-Hariri/Fitts_Law_with_Physics) is the real-time Fitts' law test where the models from this repository are used online with a Myo armband. It also collects the participants' calibration data used by `eval_sgt_cross.py`.

## Author

Amir Reza Hariri, Institute of Biomedical Engineering, University of New Brunswick.

## License

MIT. See [LICENSE](LICENSE).