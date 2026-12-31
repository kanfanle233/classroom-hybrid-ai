# Classroom Hybrid AI · Local Video Analysis

[![Python](https://img.shields.io/badge/Python-3.10-3776AB)](classroom_hybrid_ai/pyproject.toml)

Locate students in a recording with LocateAnything. Follow each person across frames and use Qwen3.5 to describe actions from a sequence of images. The final timeline marks intervals where evidence is missing.

[Technical guide](classroom_hybrid_ai/README.md) · [Default settings](classroom_hybrid_ai/configs/default.yaml) · [Research plan](classroom_hybrid_ai/PLAN_RESEARCH_BACKEND_V3_1.md)

## Setup

Use Python 3.10 in PowerShell. From the repository root, install the package and check the model files listed in [the model configuration](classroom_hybrid_ai/configs/models.local.yaml).

```powershell
python -m pip install -e ./classroom_hybrid_ai
$config = 'classroom_hybrid_ai/configs/default.yaml'
python -m classroom_hybrid_ai.cli --config $config preflight --verify-hashes
```

## Analyze a clip

Set `$video` to an authorized local recording. Preview the processing plan before starting the full run.

```powershell
$video = 'data/demo.mp4'
python -m classroom_hybrid_ai.cli --config $config plan $video
python -m classroom_hybrid_ai.cli --config $config run $video --profile core8_v1 --mode production_adaptive
```

## How it works

| Stages | Work | Output |
| --- | --- | --- |
| S0–S1 | Validate the inputs and sample frames | Run manifest and frame timestamps |
| S2–S3 | Locate students and match them across frames | Local track identifiers |
| S4–S5 | Assemble image sequences for each track and evaluate actions | Structured observations |
| S6–S7 | Merge observations and mark gaps | Timeline, reports, dashboard data and videos |

The default configuration releases LocateAnything before loading Qwen. Each Qwen request includes one student's image sequence without conversation history.

## Check a small sample

```powershell
python -m classroom_hybrid_ai.cli --config $config run $video --max-frames 20 --skip-qwen --development-degraded
```

This checks file generation on 20 frames. It skips action inference. Run `smoke-qwen` separately for a hardware diagnostic. Keep recordings and generated files under `output/classroom_hybrid_ai/` private.
