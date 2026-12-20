# Turkish Meeting Action Items

Fine-tuning **Qwen3.5-2B** with **LoRA** to extract action items (task, owner, deadline) from Turkish meeting transcripts as structured JSON.

The fine-tuned model is compared against zero-shot and few-shot baselines, plus a prompted **Qwen3.5-9B**, on a hand-labeled test set.

## Example

**Input** (transcript excerpt):

```text
Ayşe: Sunum taslağını ben hazırlarım, perşembeye kadar sana gönderirim.
Mehmet: Tamam. Ben de bütçe tablosunu güncelleyip gelecek hafta pazartesi toplantısından önce paylaşacağım.
```

**Output**:

```json
[
  {
    "task": "Sunum taslağını hazırlayıp göndermek",
    "owner": "Ayşe",
    "deadline": "perşembe"
  },
  {
    "task": "Bütçe tablosunu güncelleyip paylaşmak",
    "owner": "Mehmet",
    "deadline": "gelecek hafta pazartesi toplantısından önce"
  }
]
```

## Status

- [x] Environment setup
- [x] Labeling rules ([LABELING.md](LABELING.md), same as MeetMind's eval)
- [ ] Held-out test set
- [ ] Baselines (zero-shot, few-shot, prompted Qwen3.5-9B)
- [ ] Training data: pipeline and Colab notebook ready ([spec](docs/synthetic_data.md)); generation and human review to do
- [ ] LoRA fine-tuning
- [ ] Results and error analysis

## Repository layout

- `LABELING.md`: label format and rules (copied from MeetMind's `eval/llm`)
- `docs/synthetic_data.md`: how the synthetic training data is made and checked
- `prompts/`: generation and relabel prompts
- `synth/`: data pipeline (`python -m synth plan|generate|report|select|finalize`)
- `tests/`: CPU tests (`python -m unittest discover -s tests`)
- `data/`: datasets
- `notebooks/`: Colab notebooks (`01_generate_data.ipynb`: synthetic data on vLLM)

## License

[MIT](LICENSE)
