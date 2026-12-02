# ![SailorEval — Towards Comprehensive Evaluation of Large Language Models in Maritime Domains](figures/cover.png)

[Dataset on Hugging Face](https://huggingface.co/datasets/DMU-ITREC/SailorEval) · [Evaluation protocol](evaluation/README.md) · [Benchmark design](#a-bridge-encounter-in-a-fishing-ground) · [Code license](LICENSE)

SailorEval evaluates how language and multimodal models handle maritime work, from interpreting a radio call or a nautical chart to forecasting vessel movement from AIS observations. The curated release contains **11,379 test samples across 16 tasks**. This repository provides the task prompts, model adapters, scoring code and validation tests.

## Run a first evaluation

Use Python 3.10 or later. Clone the evaluator and fetch the matching dataset revision into the same checkout. The download includes the JSONL records, manifest, checksums and media under `datasets/`.

```bash
git clone https://github.com/Qingcheng-LLM/SailorEval.git
cd SailorEval
python -m pip install -r evaluation/requirements.txt
python -m pip install huggingface_hub
hf download DMU-ITREC/SailorEval --repo-type dataset --revision e12d99bf9413729981dab242a55dda24595f6dad --include "datasets/*" --local-dir .
```

List the tasks, verify the downloaded files, then inspect a single answer-free request. These commands run locally without a model API key.

```bash
python -m evaluation list
python -m evaluation validate
python -m evaluation prepare --task maritime_english --limit 1 --out 1234/runs/example.jsonl
```

To score a model, copy [the example configuration](evaluation/configs/model.example.json) to `evaluation/configs/model.local.json`. Set your provider's base URL, model ID, revision and supported capabilities. Supply the key through the environment variable named in `api_key_env`.

```bash
python -m evaluation run --task maritime_english --config evaluation/configs/model.local.json --out 1234/runs/english
python -m evaluation score --task maritime_english --responses 1234/runs/english/responses.jsonl --out 1234/runs/english/scores.json
```

## What SailorEval measures

### A bridge encounter in a fishing ground

A container ship is making 16 knots when the bridge team spots vessels trawling 0.6 nautical miles ahead. Identifying a fishing vessel answers only the first part of the captain's question. Its activity matters for the encounter under Rule 18 of the collision regulations, and the other vessels need to understand what the container ship intends to do.

[![A container ship approaches trawlers. Four panels connect lookout observations, collision regulations, ship handling and radio communication.](figures/figure1.png)](figures/figure1.pdf)

**Figure 1.** Read the lower panels from left to right. In this illustrated encounter, the captain identifies the trawling activity, considers the give-way obligation, chooses a starboard alteration and communicates the maneuver by VHF. The example motivates testing perception, rule interpretation and practical reasoning separately. [Full-size figure](figures/figure1.pdf)

### Three levels of maritime capability

The paper organizes the tasks around the competencies expected of seafarers. Read the wheel by color. Blue asks what a model can recognize in an image or hear in a radio call. Orange tests whether it understands maritime language and standardized messages. Green asks it to use that information, for example to produce a radio message or predict a vessel's next position from its AIS track.

[![Three sectors group the tasks into perception, understanding, and reasoning and application. Audio and visual markers identify tasks that use those inputs.](figures/figure2.png)](figures/figure2.pdf)

**Figure 2.** In the released test set, **perception** accounts for 924 samples across 3 tasks, **understanding** for 1,120 across 3, and **reasoning and application** for 9,335 across 10. Together they account for all **11,379 samples across 16 tasks**. [Full-size figure](figures/figure2.pdf)

## How the benchmark was built

The paper describes two routes from source material to questions. For exam-based tasks, maritime experts rewrote questions while preserving the skill being tested. For tasks such as route prediction, they constructed examples from filtered source records. For radio understanding and electronic-chart understanding, models helped draft candidate questions, which were paired with the corresponding recording or chart.

[![The construction diagram traces exam materials, charts, audio and trajectories through expert-authored and model-assisted workflows.](figures/figure3.png)](figures/figure3.pdf)

**Figure 3.** The lower branch shows how the study checked whether a question needed its media. Three models answered using only the question and options. If at least two chose the correct answer, the team discarded that candidate. This check addressed a different problem from semantic deduplication, which removed questions testing nearly the same knowledge. [Full-size figure](figures/figure3.pdf)

## Evaluation settings

| Task family | What is scored |
| --- | --- |
| Multiple choice and vessel classification | Accuracy, including invalid responses in the denominator |
| Marine radio generation | BLEU on independent ASR transcripts of generated audio |
| Navigational message generation | Body BLEU and exact match on structured header fields |
| AIS route prediction | Mean geodesic distance error between predicted and reference positions |

[Task prompts](evaluation/configs/prompts.json), [paper settings and added defaults](evaluation/configs/protocol.json), and [historical model labels](evaluation/configs/paper_models.json) accompany the runner. Record the dataset revision, code commit and model revision when reporting results. The [data card](https://huggingface.co/datasets/DMU-ITREC/SailorEval#status) documents differences between the curated release and the paper.

Run the regression suite after downloading the data:

```bash
python -m unittest discover -s evaluation/tests -v
```

### What changes with chain-of-thought prompting?

The paper compared direct answers with a prompt that asked for step-by-step analysis before the final choice. Both conditions were zero-shot and used the same questions, with no additional examples or external knowledge. Each bar shows the change in accuracy, in percentage points, when the prompt changed.

[![Grouped bars compare chain-of-thought and direct prompting for four models on eight maritime reasoning and application tasks.](figures/figure4.png)](figures/figure4.pdf)

**Figure 4.** GPT-5 gained **2.55 percentage points** on Ship Structure and Transportation but lost **1.46 points** on Navigation Chart Usage. A bar below zero means direct prompting was more accurate for that model and task. These values come from the paper's experiment. [Full-size figure](figures/figure4.pdf)

## License

The evaluation code is released under [Apache 2.0](LICENSE). The [dataset license and third-party terms](https://huggingface.co/datasets/DMU-ITREC/SailorEval/blob/main/DATA_LICENSE.md) apply to the data.
