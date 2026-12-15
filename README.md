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
- [ ] Labeling rules and pilot set
- [ ] Held-out test set
- [ ] Baselines (zero-shot, few-shot, prompted Qwen3.5-9B)
- [ ] Training data
- [ ] LoRA fine-tuning
- [ ] Results and error analysis

## Repository layout

- `data/`: datasets
- `notebooks/`: Colab notebooks

## License

[MIT](LICENSE)
