# Design Changes

This document records the changes that can be tested against the original prototype. The audit files show one OCT image path per record and no modality identifier. Nearly all records are grayscale (`L`, one channel); only two training records are RGB (`RGB`, three channels), which is an encoding exception rather than a second aligned modality. No fundus image stream is present, so cross-modality fusion is implemented as a reusable module but is not claimed or scored in the current ablation.

| Change | OLD approach | NEW approach | Technical reason | Existing implementation |
|---|---|---|---|---|
| 1. Segmentation | Plain `UNetLite` skip concatenation | `AttentionUNet` with attention gates on skip connections | Gates suppress irrelevant encoder activations before they are merged with decoder features, which can preserve thin structures while reducing distracting background detail. | `models.py`: `AttentionGate`, `AttentionUNet`; `ablation_runner.py` |
| 2. Fusion | Feature concatenation of the input and reconstruction | Cross-attention between two modality streams, when two streams exist | Queries from one modality can select spatial evidence from the other instead of assuming that channel-wise concatenation is the right interaction. The present audit has one OCT stream, so this change is unavailable for the current dataset. | `models.py`: `ExactCrossAttentionFusion`; `ablation_runner.py` reports it as unavailable |
| 3. Sequence modelling | LSTM was used without a head-to-head alternative | Compare the existing BiLSTM head with a lightweight self-attention head | LSTM recurrence imposes an order-sensitive bottleneck, while self-attention offers direct interactions across scan positions. Measuring both avoids treating either inductive bias as universally superior. | `models.py`: `BiLSTMHead`, `SelfAttentionHead`, `ExperimentalHybridNet`; `ablation_runner.py` |
| 4. Output | One uncalibrated probability from a model or weighted average | Temperature-scaled probabilities from a deep ensemble plus a confidence score | Calibration separates ranking performance from probability reliability, and ensemble disagreement provides a useful uncertainty signal for borderline predictions. | `models.py`: `CalibratedEnsembleHead`; `metrics.py`: `expected_calibration_error`; `ablation_runner.py` |

## Change 1: Segmentation

The original `UNetLite` forwards every skip feature directly into the decoder. `AttentionUNet` inserts a learned gate at each skip connection, using decoder context to down-weight encoder responses that are unlikely to describe the structure currently being reconstructed. This makes the thin-structure claim testable through the segmentation ablation rather than leaving it as an architectural label.

## Change 2: Fusion

The current files do not contain two image modalities. The audit CSVs describe one OCT image stream; the biomarker CSV adds labels, not a second image input. Two RGB-encoded training files do not establish a second modality. `ExactCrossAttentionFusion` therefore implements the intended two-stream operation without being presented as a result from this dataset. The ablation output records the experiment as unavailable until a second aligned modality is supplied.

## Change 3: Sequence modelling

The original model uses an attention-pooled BiLSTM over columns of the CNN feature map. The new experiment keeps that head available and adds a compact Transformer encoder with mean pooling. Running both heads on the same split makes the sequence-modeling choice empirical and keeps the parameter increase bounded.

## Change 4: Output calibration and confidence

The original ensemble averages sigmoid probabilities and thresholds the result. The new path learns one positive temperature on validation logits, averages calibrated member probabilities, and reports confidence based on ensemble spread. ECE is included in the metric report so a lower error can be checked directly instead of inferred from accuracy or F1.

`train.py` remains unchanged: it still trains the original `HybridNet` by default. The new variants are opt-in through `ablation_runner.py`.

## Exact New Stack

The opt-in final architecture uses an attention-gated U-Net, ImageNet-pretrained `timm` EfficientNet-B0 with `num_classes=0`, and either an exact bidirectional LSTM or a two-layer, four-head Transformer encoder over the extracted feature sequence. The deep-ensemble row averages member logits before fitting a single scalar temperature by LBFGS on the held-out calibration subset. `EfficientNetGradCAM` provides hook-based Grad-CAM for the extractor's final convolutional layer.
