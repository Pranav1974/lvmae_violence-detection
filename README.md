# Temporal anomaly detection on XD-Violence

## Repository inspection

- `data_preprocess/extract_xd.py` samples eight frames per five-second window, feeds them to LanguageBind Video Huge V1.5 FT, and saves one 1,024-dimensional video vector with integer start and end seconds. It drops a final window shorter than one second and rounds a retained partial window's end down. The existing features therefore limit the precision of the detector's timestamps.
- `data_preprocess/build_xd_csv.py` records each video's feature paths and takes the first label in the filename for the seven-class task. `data/CombinedData.py` randomly crops videos, repeats embeddings for short videos, L2-normalizes the vectors, and pads them. Those sampling choices are useful to know when reproducing pretraining but would distort a detector's timeline.
- `data/event_span_masking.py` proposes change points using adjacent cosine distance above an adaptive threshold estimated from real transitions. It spaces accepted boundaries at least two clips apart. Each span's distance from the video mean influences its Gumbel ranking. The sampler hides a contiguous subspan of each selected event subject to the cap, then uniformly fills any remaining budget. Videos shorter than eight segments use change-weighted segment sampling. `main_pretrain.py` updates the temperature each epoch.
- `models_mae.py` treats feature vectors as temporal tokens and uses fixed sinusoidal positions. The standard project job config uses a 32-block, 16-head encoder and an eight-block, 512-wide decoder. The encoder receives retained tokens at their original positions plus CLS. The decoder projects those tokens, inserts learned mask tokens, restores temporal order, and predicts the original embeddings. `engine_pretrain.py` optimizes masked-position MSE by default. The detector's reconstruction adapter preserves the upstream decoder's full-length padding requirement.
- `test_ap.py` runs a frozen LV-MAE with the mask off, adds a trainable attention block and classifies its CLS token. Its video-level classification output has no event boundaries.

## Supervision and detector

The official 3,954 training videos supply weak video labels. The 800-video test split supplies anomaly frame boundaries. The [official annotation file](https://roc-ng.github.io/XD-Violence/images/annotations.txt) contains 500 abnormal-video rows, with one or more start/end frame pairs per row. Class codes in a filename describe the video, and the interval pairs carry no per-interval class field. Keep the test intervals for final evaluation. Sources include the [dataset page](https://roc-ng.github.io/XD-Violence/) and [annotation format](https://roc-ng.github.io/XD-Violence/images/ReadMe.md).

The detector uses binary labels and treats the videos as bags of segments. For an abnormal video it applies positive logistic loss to the mean of the highest-scoring logits. For a normal video it penalizes each segment logit. A small total-variation term encourages neighboring scores to agree across contiguous segments. The default dilated temporal convolutional head incorporates nearby context. A linear per-segment head provides a simpler comparison. A frozen LV-MAE backbone optionally supplies contextual tokens with CLS removed. Long videos use overlapping context windows and emit each core segment once. A fixed top fraction trades coverage against dilution on long videos with brief events. Evaluate it alongside max-style pooling or varied fractions before committing to a training configuration.

At inference, contiguous segments above the chosen threshold form events with start/end seconds and peak score. This is offline, class-agnostic detection on the extraction grid. If finer localization is needed, extract shorter or overlapping features and validate them on separately annotated training or development videos. An available, independent interval-labeled training set would enable segment BCE or focal loss plus a start/end head trained against boundary targets. The official weak training labels support the implemented MIL objective.

## Event-Span Masking experiment

Reconstructing contiguous, distinctive spans can encourage the encoder to learn what precedes and follows an event. Changes in viewpoint or scene can also be distinctive. The event proposals enter the self-supervised masking objective as a sampling bias, while the MIL head learns the anomaly scores. Optional reconstruction features come from two complementary held-out masks, so every covered segment is predicted with its own embedding hidden. The scorer can learn how much weight to assign the residual. One-segment windows carry an explicit residual-unavailable flag.

Run the same temporal head and training split with raw LanguageBind, frozen LV-MAE, and matched uniform and Event-Span continued pretraining. Start both adaptation arms from the same checkpoint and hold the ratio, epochs, seed, head, and feature coverage fixed. Toggle reconstruction separately for each frozen backbone. Repeat with multiple seeds and compare frame PR-AUC and event AP at the same tIoUs. With an Event-Span checkpoint as the starting point, this experiment tests the effect of **continued** masking. To test masking throughout pretraining, use a common randomly initialized LV-MAE checkpoint as the starting point. Include a shot-change-heavy negative subset and short events if independently labeled development data are available. The repo's masking sampler supports those comparisons; the effect on XD-Violence is an empirical question.

## Run

Run from the repository root in an environment with Python 3.10+, PyTorch 2.5+, NumPy, scikit-learn and a PyTorch-compatible torchvision and timm pair. CPU integration was designed around PyTorch 2.5.1 and timm 0.5.4. Keep the existing extraction/classification environment if needed for the original pipeline. Use the CSVs created by the original dataset preparation. Add `--embedding-root /local/features` to relocate old manifest paths to `/local/features/<video_id>/<start-end>/langbind_output.pt`.

```bash
python -m detection train --manifest xd_train.csv --output raw.pt --device cuda
python -m detection adapt --manifest xd_train.csv --mae start.pth --masking uniform --output uniform.pt --device cuda
python -m detection adapt --manifest xd_train.csv --mae start.pth --masking event --output event.pt --device cuda
python -m detection train --manifest xd_train.csv --mae event.pt --output event_detector.pt --device cuda
python -m detection train --manifest xd_train.csv --mae event.pt --reconstruction --output event_residual_detector.pt --device cuda
python -m detection predict --manifest xd_test.csv --checkpoint event_detector.pt --output predictions.jsonl --device cuda --threshold 0.5
python -m detection evaluate --predictions predictions.jsonl --annotations annotations.txt --timebase xd_test_timebase.csv
python -m unittest detection.test_detection -v
```

The adaptation commands accept legacy pretraining checkpoints and produce reusable MAE weights. Adaptation updates all MAE parameters and is more memory-intensive than training the frozen detector. Select hyperparameters using a development split held out from official training data, grouped by source film or online video ID where possible. A weak development split supports video-level model selection. Use a prespecified event threshold, such as 0.5, when independent temporal development labels are unavailable.

For evaluation, supply a CSV with columns `video_filename,annotation_fps,frame_count` from the official test inventory, including normal videos. Use the verified annotation-timebase FPS and frame count for the release being evaluated. With a guaranteed constant-rate frame-for-frame source, these may be read from the source videos. Transcodes and sampled feature counts require independent alignment checks. The evaluator uses zero-based half-open frame ranges by default, with `--inclusive-end` available for an inclusive-end convention. Frames with missing feature coverage receive score zero and remain in the denominator for included videos. Missing videos are listed explicitly and metrics then describe the available subset.

The evaluator reports frame PR-AUC using the trapezoidal convention in the [official evaluator](https://github.com/Roc-Ng/XDVioDet/blob/master/test.py), plus average precision and ROC-AUC. It projects scores using stored time intervals, so confirm exact frame grid and split coverage before quoting an official benchmark comparison. Event AP uses confidence-ranked detections and one-to-one matching at tIoU 0.1, 0.3 and 0.5. Event precision, recall, and matched start/end MAE are also reported. Event AP is computed on the proposals emitted at the chosen decoding threshold, and boundary MAE is conditional on a match. Report recall alongside it.


## Integrated Event-Span Masking during temporal detector training

The `--event-masking` option connects the repository's original
`data/event_span_masking.py` sampler to the temporal detector training loop.
For each video, training now performs both:

1. Full-sequence LV-MAE encoding followed by the existing TCN and video-level MIL loss.
2. Original Event-Span Masking on each LV-MAE-capacity window, followed by LV-MAE
   reconstruction and masked-position reconstruction loss.

The combined objective is:

`L_total = L_MIL + reconstruction_weight * L_event_reconstruction`

With `--event-masking`, LV-MAE parameters are fine-tuned jointly using the
reconstruction objective and the temporal MIL objective. The TCN remains trainable.
Without the flag, the previous frozen-backbone training behavior is retained.
The output checkpoint records `training.event_span_masking=true` when this path
was enabled. Training logs also print `event_span_masking=ON`, the current
temperature, and the masked reconstruction loss.

Example (start from an existing LV-MAE checkpoint, not a detector checkpoint):

```bash
python -m detection train \\
  --manifest /home/s_divya2/XD_Violence/xd_train.csv \\
  --mae /path/to/lvmae_pretrained_or_adapted_checkpoint.pth \\
  --event-masking \\
  --mask-ratio 0.5 \\
  --reconstruction-weight 1.0 \\
  --mae-lr 1e-5 \\
  --head tcn --hidden 128 \\
  --epochs 20 --lr 1e-3 --device cuda \\
  --output outputs/temporal_detection/event_span_detector.pth
```

This is a new training run. It does not overwrite the supplied LV-MAE checkpoint
or any previously trained detector. Use a copied output path. The original
masking sampler is invoked inside every detector-training video iteration;
the training log and saved checkpoint metadata provide execution evidence.
