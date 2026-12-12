# Digital Darwin Home Assignment

This public repository contains the complete source bundle for the Digital Darwin home assignment.

## Download the project

Download [`Digital_Darwin_GitHub_Source.zip`](Digital_Darwin_GitHub_Source.zip) from this repository and extract it. The archive contains the three assignment sections, their individual READMEs, datasets, tests, saved evaluation artifacts, and the Section C design document.

## Sections

- **Section A:** Saathi Mart multi-agent MCP application.
- **Section B:** English and Hinglish complaint extraction with a LoRA fine-tuned Qwen3-0.6B adapter, dataset, evaluation, and attention exercise.
- **Section C:** four-page system design and rollout plan.

The published adapter is [harphool17/hinglish-complaints-qwen3-lora](https://huggingface.co/harphool17/hinglish-complaints-qwen3-lora), based on [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B).

## Verification status

- Section A: 13 tests passed locally. Live evaluation still needs `LLM_BASE_URL` and `LLM_MODEL` to be configured.
- Section B: six attention tests passed, and the saved baseline/LoRA metrics reproduce from the raw outputs. The 100-example human review is pending.
- Section C: the four-page DOCX was opened and visually checked.

Section B's dataset and metrics are synthetic and do not establish accuracy on real support traffic. See the section READMEs for setup, commands, methodology, and limitations.
