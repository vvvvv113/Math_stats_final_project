# Randomness can be refuted, never proved

Math Stats final project, Fall 2026.

The project follows Knuth, *The Art of Computer Programming*, Vol. 2 (3rd ed.), Chapter 3. Its thesis: a test can show that a sequence is **not** random, but no finite set of tests can prove that it **is** random. Each task builds or attacks a generator to show one side of this.

## Repository layout

```
.
├── README.md
├── ppt/                          slide deck, 960 × 540 px (Google Slides 16:9)
│   ├── presentation.pptx         the project deck, editable (PowerPoint / Keynote / Google Slides)
│   ├── presentation.html         the same deck as a web page
│   ├── template.html             layout samples for new slides
│   ├── theme.css                 shared theme: Arial, colours, grid
│   └── AI_style_guide.md         how to make matching slides, with a ready AI prompt
├── task1/                        Middle-square and Algorithm K
├── task2/                        RANDU and the spectral test
│   ├── task2_randu_spectral.ipynb
│   ├── table/                    CSV outputs
│   └── figure/                   figures, each as .png and .pdf
├── task3/                        Statistical tests (shared test bench)
│   ├── task3_statistical_tests.ipynb
│   ├── table/
│   └── figure/
└── task4/                        AI as a generator
```

Every task folder uses the same layout:
- `taskN_<topic>.ipynb` holds the code;
- `table/` holds the CSV outputs, named `taskN_*.csv`;
- `figure/` holds the figures, named `taskN_*.png` and `taskN_*.pdf`.

## Tasks

| Task | Topic | Knuth | Notebook | Status |
|---|---|---|---|---|
| 1 | Middle-square method; Algorithm K | §3.1 | `task1/` | to be added |
| 2 | LCGs, Theorem A, RANDU, spectral test (Algorithm S) | §3.2.1, §3.3.4 | `task2/task2_randu_spectral.ipynb` | done |
| 3 | χ², KS, gap, poker, runs, birthday spacings; two-level tests | §3.3.1, §3.3.2 | `task3/task3_statistical_tests.ipynb` | done |
| 4 | Neural-network generators (GAN / LSTM), speed and pass rates | — | `task4/` | to be added |

## Shared conventions

- **Generators** have the signature `gen(seed, n) -> np.ndarray`: n floats in [0, 1).
- **Tests** have the signature `test(x) -> p_value`. Task 3's `GENERATORS` and `TESTS` dictionaries form the shared test bench.
- **Seeds** are fixed everywhere, so every result is reproducible.
- **Outputs** are written by the notebook itself into the task's `table/` and `figure/` folders.

## How to run

Each notebook runs top to bottom in Google Colab or a local Jupyter.

- **Dependencies:** NumPy and matplotlib. Task 3 also uses SciPy, for independent validation only.
- **Where outputs go:** in Colab, files are written to `/content` (under `table/` and `figure/` for Task 2). Locally, they are written relative to the notebook's folder.
- **Run time:** Task 2 takes about 10 seconds on a laptop.

## Task 2 results in brief

- **Theorem A.** It is confirmed with zero counterexamples:
  - exhaustively for every m ≤ 256, 5,625,215 (a, c) pairs;
  - on 18,000 sampled pairs with m ≤ 2¹⁶.
- **Theorems B and C.** Confirmed with zero counterexamples on 65,528 multipliers.
- **RANDU's period.** It is 2²⁹, the maximum for c = 0 and m = 2³¹.
- **The 15 planes.** Every triple satisfies 9u_k − 6u_{k+1} + u_{k+2} = K. On 10⁶ triples, K takes exactly 15 values, so all triples lie on 15 planes (`task2/figure/task2_randu_planes`).
- **Algorithm S.**
  - It reproduces the book's worked examples step by step, every intermediate matrix included.
  - It agrees with brute force on 1000 random cases.
  - It reproduces all 375 checked values of Table 1 in §3.3.4: lines 1–24 and 26, with ν_t², lg ν_t and μ_t for t = 2…6.
- **RANDU's spectral test.** ν₃² = 118, with shortest vector (9, −6, 1); μ₃ = 1.00 × 10⁻⁵, far below the 0.1 pass line.

## Slides

`ppt/presentation.pptx` is the deck. Open it in PowerPoint or Keynote, or import it into Google Slides. `ppt/presentation.html` is the same design as a web page; open it in a browser.

- **Your reserved pages.** Tasks 1, 3 and 4 already have a section page and titled pages. Add your content there.
- **Matching the style.** `ppt/AI_style_guide.md` has the full style rules, a prompt you can give to an AI, and a checklist.
- **Style in short.**
  - Arial only. Titles are 30 px (22.5 pt), body 20 px (15 pt), nothing smaller than 14 px (10.5 pt).
  - Colours: navy titles, dark gray text, blue for emphasis, one orange accent at most per slide.
  - Light fill blocks and hairline tables.
  - No cards, icons, shadows, vertical bars or oversized numbers.

## Textbook

The textbook is not included in this repository because of copyright. Page numbers in the notebooks refer to the printed 3rd edition: Knuth, D. E. (1997), *The Art of Computer Programming, Vol. 2: Seminumerical Algorithms*, Addison-Wesley.

## Known issue

When the Task 3 notebook is rerun locally, it writes its CSV and PNG files next to the notebook instead of into `task3/table/` and `task3/figure/`; move them there. Task 3 uses odd seeds (1235 and 2027) because RANDU reaches its full period 2²⁹ only from an odd seed.
