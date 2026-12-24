# XD-Violence Temporal Anomaly Detection

## Overview

This project focuses on detecting violent activities and localizing abnormal events in videos using the **XD-Violence dataset**. It combines LanguageBind feature extraction, LV-MAE representation learning, Event-Span Masking, and Temporal Convolutional Networks (TCN) to identify abnormal activities across video segments.

The objective is to classify video segments as Normal or Anomalous and identify the temporal regions where abnormal activities occur.

## Key Features

- **LanguageBind:** Extracts semantic video embeddings.
- **LV-MAE:** Learns meaningful representations through masked feature reconstruction.
- **Event-Span Masking:** Masks continuous temporal event spans instead of randomly selected individual segments.
- **Temporal Convolutional Network (TCN):** Captures temporal dependencies between video segments.
- **Temporal Anomaly Detection:** Generates anomaly scores for individual video segments.
- **Event Localization:** Identifies the start and end times of abnormal events.

## Dataset

The project uses the XD-Violence dataset, which contains seven categories:

| Class | Description |
|---|---|
| 0 | Normal |
| 1 | Fighting |
| 2 | Shooting |
| 3 | Riot |
| 4 | Abuse |
| 5 | Car Accident |
| 6 | Explosion |

For temporal anomaly detection, the seven categories are mapped into two groups:

- **Normal (0):** Normal activities.
- **Anomaly (1):** Violent or abnormal activities.

Videos are divided into five-second segments for processing.

## Methodology

### 1. LanguageBind Feature Extraction

LanguageBind extracts semantic representations from video segments. Each segment is represented as a 1024-dimensional embedding.

This allows the model to process meaningful video features instead of repeatedly analyzing raw video frames.

### 2. LV-MAE Representation Learning

Video representations are learned using the LV-MAE architecture.

The model reconstructs masked segment embeddings to learn meaningful temporal representations.

### 3. Event-Span Masking

Instead of masking randomly selected individual segments, Event-Span Masking masks continuous temporal spans.

This encourages the model to learn relationships between consecutive video segments and understand important temporal events.

### 4. Temporal Convolutional Network (TCN)

TCN processes the learned temporal representations to identify changes in video activities.

It captures short-term and long-term temporal dependencies using temporal convolutions and dilated convolutions.

### 5. Temporal Anomaly Detection

The detection module generates an anomaly score for each five-second segment.

Segments are classified as:

- Normal
- Anomalous / Violent

The predicted abnormal segments are used to estimate the temporal start and end of violent events.

## Technology Stack

- Python
- PyTorch
- LanguageBind
- LV-MAE
- Temporal Convolutional Networks (TCN)
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Project Workflow

1. Load the XD-Violence dataset.
2. Extract video segment embeddings using LanguageBind.
3. Apply Event-Span Masking during LV-MAE representation learning.
4. Learn temporal representations through masked feature reconstruction.
5. Process temporal features using TCN.
6. Generate segment-level anomaly scores.
7. Classify segments as Normal or Anomalous.
8. Estimate abnormal event start and end times.
9. Evaluate the detection performance.

## Expected Output

For each input video, the system produces:

- Segment-level anomaly scores.
- Normal or Anomalous predictions.
- Predicted abnormal event segments.
- Estimated event start and end times.

## Applications

- Video surveillance
- Intelligent security systems
- Automated violence detection
- Abnormal activity monitoring
- Real-time video analysis research

## Future Improvements

- Improve temporal localization accuracy.
- Explore real-time violence detection.
- Reduce false-positive anomaly predictions.
- Improve generalization across different video environments.
- Extend the system to additional abnormal activity datasets.

## Acknowledgements

This project uses the XD-Violence dataset and builds upon the LV-MAE architecture and LanguageBind feature representations.

**Research Focus:** Video Understanding | Temporal Anomaly Detection | Violence Classification | Event Localization | Self-Supervised Learning
