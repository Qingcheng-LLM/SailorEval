# ![SailorEval — Towards Comprehensive Evaluation of Large Language Models in Maritime Domains](figures/cover.png)

[Dataset on Hugging Face](https://huggingface.co/datasets/DMU-ITREC/SailorEval) · [Evaluation protocol](evaluation/README.md) · [Paper figures](#figures-from-the-paper) · [Code license](LICENSE)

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

## Figures from the paper

[![A bridge team considers nearby trawlers, navigation rules, maneuvering and radio communication.](figures/figure1.png)](figures/figure1.pdf)

**Figure 1. A navigation decision in a fishing area.** The example brings vessel status, collision regulations, maneuvering and VHF communication into one decision. [Full-size PDF](figures/figure1.pdf)

[![Circular diagram organizing the maritime tasks by capability and input modality.](figures/figure2.png)](figures/figure2.pdf)

**Figure 2. Task taxonomy.** The diagram places maritime perception, understanding, and reasoning and application tasks in the benchmark framework. [Full-size PDF](figures/figure2.pdf)

[![Diagram tracing raw maritime sources through preprocessing, expert construction and LLM-assisted construction.](figures/figure3.png)](figures/figure3.pdf)

**Figure 3. Data construction.** The paper traces the path from exams, charts, radio and AIS sources to individual benchmark tasks. [Full-size PDF](figures/figure3.pdf)

[![Grouped bars showing the difference between chain-of-thought and direct-prompt scores for selected models and tasks.](figures/figure4.png)](figures/figure4.pdf)

**Figure 4. Chain-of-thought ablation.** Each bar shows the paper's score with chain-of-thought prompting minus its direct-prompt score on the same task. The chart reports the paper's experiments. Scores on the distributed dataset require a new run. [Full-size PDF](figures/figure4.pdf)

## License

The evaluation code is released under [Apache 2.0](LICENSE). The [dataset license and third-party terms](https://huggingface.co/datasets/DMU-ITREC/SailorEval/blob/main/DATA_LICENSE.md) apply to the data.
