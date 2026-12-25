# YB_auto

YB_auto turns a task ZIP with a source video into a checked white-model delivery package. It finds the people in the clip, solves the camera and their 3D poses, builds and renders the scene in Blender, packs it with the company's Model3D packing kit and runs the official QC. Where a person has to decide, it stops and asks in a local web page.

It runs on a Windows PC and never uploads anything. Uploading the released ZIP is your step.

## Requirements

- Windows 10 or 11, 64-bit
- 20 GB of free disk space, 3 GB of it on drive `C:` (the official QC works in `C:\YB_QC_WORK`)
- Python 3.12, 64-bit (`setup.bat` offers to install it, the only step that needs the internet)
- An NVIDIA graphics card is recommended. Without one, reading a video takes much longer.

Blender 5.2.3, FFmpeg 8.1.2, the detection models and all Python packages are part of the complete tool folder.

## Setup

1. Copy the **complete** tool folder to its final place, ideally `D:\YB` or `C:\YB`. Use a short path without spaces.
2. Double-click `setup.bat` and wait for `READY`. This takes 5 to 15 minutes.

If it says `NOT READY`, it names each problem and what to do. Fix it and start `setup.bat` again; finished parts are kept. Run it again too if you move the folder.

> A partial copy does not work, and neither does a Git checkout alone. This repository leaves out the packing kit, the character model and its measurements (`pipeline/specs/base-model-*.json`), and the bundled programs, model weights and Python packages. Setup compares every delivered file with `setup/manifest.json` and stops if one is missing or changed.

## Run a task

1. Put the task ZIP into `input\`. Do not rename or unpack it.
2. Double-click `run-task.bat`, or drag the ZIP onto it. Keep the black window open.
3. When the task page opens in your browser, answer the questions, press **Save my answers**, then **Continue**. **Continue** alone does not save anything.
4. Watch the "source and scene" video yourself before you release the package.

A 5-second clip takes about 20 minutes of computing time plus your answers. The first questions come after 5 to 7 minutes.

| File | Use |
| --- | --- |
| `run-task.bat` | Start a new task |
| `resume-task.bat [TASK-ID]` | Go on after an interruption, a repair or new answers |
| `review-task.bat [TASK-ID]` | Open the task page: progress, questions, furniture, QC result, files |

Without a task ID, the last two use the task that was worked on last. Detailed steps and help with failed or blocked tasks are in [docs/QUICK_START.html](docs/QUICK_START.html).

"Official QC passed" does not mean that the reviewer of the workbench accepts the work.

## How it works

`yb run` goes through these steps in order:

| Step | What happens |
| --- | --- |
| `ingest`, `tools` | Unpack and check the ZIP; check the working environment |
| `analyze`, `frames` | Measure the clip; extract reference pictures |
| `vision` | Find people, body points and shots |
| `measure` | Measure the camera and the evidence in the pictures |
| `cast` | **You** say who is who |
| `poses` | Solve the camera and the 3D poses |
| `set` | Propose the furniture; apply the character colours |
| `correct` | Inspect the result and try a limited number of repairs |
| `build`, `check`, `render` | Build the Blender scene, compare it with its plan, render the video |
| `review` | **You** check contacts, open points and the set |
| `pack`, `qc` | Make the package; run the official QC |
| `deliver` | **You** release the package or hold it |

The official QC cannot judge a shot of a single picture, so `qc` also asks you to compare in that case.

Progress is saved after every change. A step runs again only when something it depends on has changed, so editing the furniture does not solve the poses again.

## Where the results are

| What | Where |
| --- | --- |
| Task page and comparison video | `workspaces\<task>\review\` |
| Checked candidate: package, videos, QC report | `workspaces\<task>\candidate\<time>\` |
| Released package | `delivery\<task>\<task>.zip` |
| Log | `workspaces\<task>\workflow\run.log` |

## Command line

The batch files call `pipeline\yb.cmd`, which you can also use directly:

| Command | Use |
| --- | --- |
| `pipeline\yb.cmd run TASK.zip` | Start a task |
| `pipeline\yb.cmd run --status` | Show every step and what is open |
| `pipeline\yb.cmd run --review` | Open the task page |
| `pipeline\yb.cmd run --resume` | Go on |
| `pipeline\yb.cmd run --reopen cast` | Be asked "who is who" again at the next --resume |
| `pipeline\yb.cmd set list` | List the furniture of the task |
| `pipeline\yb.cmd doctor` | Check tools, packing kit and folders |
| `pipeline\yb.cmd vision doctor` | Check the detection models and the graphics card |

When `yb run` works on a task, its exit code tells you how it ended: `0` completed, `1` failed, `3` waiting for your answers, `4` blocked until something is repaired.

There are also commands for single stages, such as `vision`, `camera`, `reconstruct`, `build`, `inspect`, `pack` and `qc`. Every command explains itself with `--help`.

## Folder layout

| Path | Content |
| --- | --- |
| `pipeline/yb_pipeline/` | Python source of the `yb` command |
| `pipeline/pipeline.toml` | Configuration: paths, tools, limits and workflow settings |
| `pipeline/specs/` | Character model measurements, appearance profile, furniture templates |
| `pipeline/env/` | Hash-locked Python requirements |
| `setup/` | Setup script, file manifest and offline Python packages |
| `docs/` | Quick start guide |
| `_kit/`, `model3d-packing-kit.zip` | Official packing kit and QC, never modified |
| `_models/`, `_vision_models/` | Weights for person detection and body points |
| `_tools/` | Blender and FFmpeg |
| `基础L2.blend` | Character model required by the company |

Setup creates `input/`, `workspaces/`, `delivery/`, `tasks/`, `archive/` and up to three Python environments: `.venv` (program and packing), `.venv-vision` (official QC) and, with an NVIDIA card, `.venv-vision-gpu` (reading videos).

## Changing the code

- Start with `workflow.py` (state, resuming, questions) and `wfstages.py` (the steps) in `pipeline/yb_pipeline/`.
- The manifest also covers the source code and `pipeline.toml`. After you edit a listed file, `setup.bat` reports it as changed until its size and SHA-256 are updated in `setup/manifest.json`.
- Keep the files in `_kit/` as they are. The pipeline checks them against `model3d-packing-kit.zip`.

## Permission

The tool folder contains the packing kit and the character model of the company. Do not pass it on without permission.
