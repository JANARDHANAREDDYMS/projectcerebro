# Project Cerebro — BCI Motor Imagery System

Project Cerebro is an EEG motor-imagery system combining distributed signal processing, cross-hardware model training, optimized inference, and model evaluation gates. Its intended application is decoding movement intentions from non-invasive EEG for people with motor impairments.

Evaluation used recorded human EEG. The project does not establish live testing with paralyzed patients, clinical validation, or hospital deployment. The local dashboard replays recorded data rather than connecting to a live headset.

[Portfolio](https://janardhanr.com/projects/projectcerebro) · [Demo](https://youtu.be/WWUBNFFCZw0)

## Technical scope

- Kafka → MNE → PySpark processing for 2048 Hz multi-channel EEG, with Cassandra, MongoDB, Redis, and pgvector storage.
- A Platt-scaled ensemble combining EEGNet, EEG Conformer, and ShallowConvNet, with reported training on 140K+ labeled trials across 162 subjects.
- PyTorch Distributed Data Parallel training with `torchrun` across **four A100 GPUs**, batch size 64 per GPU.
- TensorRT FP16 optimization of ensemble inference on an A100 GPU.
- A Go Kafka consumer using goroutines for concurrent processing, retaining Python for machine learning.
- An MLflow evaluation gate that blocks model promotions failing macro F1 requirements before deployment.

The project stack includes PyTorch, TensorRT, Kafka, PySpark, MLflow, Go, and LangGraph. The diagram below summarizes processing, training, and serving responsibilities; it does not assert that every stage runs inside one measured latency budget.

## Architecture

```mermaid
flowchart TB
    subgraph processing[EEG processing]
        kafka[Kafka: multi-channel EEG] --> consumer[Go consumer: goroutines]
        consumer --> mne[MNE signal processing]
        mne --> spark[PySpark processing]
        spark --> stores[(Cassandra / MongoDB / Redis / pgvector)]
    end
    subgraph models[Model development and inference]
        ensemble[EEGNet + EEG Conformer + ShallowConvNet]
        training[PyTorch DDP / torchrun<br/>4 A100 GPUs / batch 64 per GPU]
        gate[MLflow macro F1 promotion gate]
        inference[TensorRT FP16 inference on A100]
        ensemble --> training --> gate --> inference
    end
    spark --> ensemble
```

## Reported results

| Measurement | Reported result | Scope |
| --- | --- | --- |
| Cross-hardware classification | Approximately 79% macro F1 versus a 47% baseline | Held-out cross-hardware evaluation; not a claim that calibrated performance is zero-shot |
| Model inference | Approximately 250ms → 40–50ms | TensorRT FP16 versus baseline FastAPI PyTorch serving; 80%+ reduction |
| Consumer processing | Approximately 3–5 seconds → under 500ms | Python-to-Go consumer rewrite; distinct from inference timing |

These are project-reported results, not benchmarks reproduced by installing this repository. The processing and inference measurements must not be combined into a guaranteed end-to-end latency or percentile claim. Python concurrency limitations motivated the consumer rewrite; the timing comparison alone does not prove that GIL contention was the sole cause.

## Repository and local development

| Path | Purpose |
| --- | --- |
| `ml_core/` | Data processing, model training, and experiments |
| `serving/` | Model serving and inference helpers |
| `agents/` | Workflow integration code |
| `scripts/` | Data preparation, ingestion, and demo utilities |
| `cerebro-dashboard/` | Dashboard frontend |
| `docker-compose.yaml` | Local supporting services |

Create a Python environment and install the repository dependencies:

```sh
git clone https://github.com/JANARDHANAREDDYMS/projectcerebro.git
cd projectcerebro
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The recorded-data dashboard has a separate [local setup runbook](SETUP_INSTRUCTIONS.md), with service configuration and data prerequisites. Follow its operational instructions using your own environment paths. Availability of datasets, trained artifacts, GPU libraries, and credentials depends on your setup. Installing dependencies does not reproduce the reported four-GPU training or TensorRT benchmarks.

## Evaluation boundaries

The current project summary makes no claim of a publication, academic state of the art, calibrated clinical confidence, measured production concurrency, or months of clinical operation. Model selection, calibration, and benchmark conditions matter when interpreting the reported results.
