# CRAbench

CRAbench is the dataset accompanying **Collective Reading Agents: Multi-Agent Evaluation of Book-Length Texts**.

## Data

`CRAbench.json` contains 60 English-language novels published between 2023 and 2025. Each record includes:

- title and author;
- token, word, and character counts;
- Goodreads average rating and rating count;
- publication year and category; and
- CRAscore.

The `crascore` field records the book-level score from the paper's Inc-16-Diverse configuration at R5: 16 diverse agents, incremental memory, and five discussion rounds. Across the 60 books, CRAscore has a Kendall's tau of 0.365 with Goodreads average ratings.

## Citation

```bibtex
@misc{yan2026collective,
  title  = {Collective Reading Agents: Multi-Agent Evaluation of Book-Length Texts},
  author = {Yan, Kai and Feng, Tairan and Han, Yong and Guo, Kaihao and Li, Junyu and Qi, Sixian and Yu, Binghao},
  year   = {2026},
  note   = {Manuscript}
}
```

## License

CRAbench is available under [CC BY 4.0](LICENSE.md).
