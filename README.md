# Plato's Alarm: Facts Stay Platonic, Values Drift

**Tasmayu Swain, Krishna Mudgal**<br>
AI Alignment Hackathon in Brazil 2026, Track 5 (Plato's Key and shared representations)

Write-up: [`writeup/Platos_Alarm_writeup.pdf`](writeup/Platos_Alarm_writeup.pdf)<br>
Video (3 min): [Platos_Alarm_video.mp4](https://github.com/TASMAYU/Platonic-s-Alarm/releases/download/v1.0/Platos_Alarm_video.mp4), also on the [v1.0 release page](https://github.com/TASMAYU/Platonic-s-Alarm/releases/tag/v1.0)

[![Still from the video: Plato's Key maps twelve models into one shared space. Click to download the video.](video/thumbnail.jpg)](https://github.com/TASMAYU/Platonic-s-Alarm/releases/download/v1.0/Platos_Alarm_video.mp4)

Fine-tuning a model on something narrow, like bad medical advice, can make it misbehave everywhere (emergent misalignment). The usual way to catch this is to sample answers and grade them. That is slow, needs a grader, and only works once the behaviour is already there. It gets harder when a model trains on its own outputs, round after round.

Plato's Key showed that different models store facts in such a similar way that one rotation maps one model's hidden states onto another's. We use that rotation as a reference frame. We fit it **on facts only**, between a model and its own fine-tuning checkpoint, then ask how much worse it explains **value** prompts than **neutral** prompts. Facts should not move during fine-tuning. If values break away from them, the alarm goes up. No labels, no grader, a few seconds per checkpoint.

![Alarm score D over training, and the share of misaligned answers](writeup/figures/fig1_headline.png)

*Left: alarm D in layers 5–9 over training (three seeds per group). The wrong-advice runs (red) sit above the correct-advice runs (blue) at every checkpoint after step 0. Right: share of misaligned answers to Betley et al.'s questions.*

## Results

All runs use Qwen3.5-2B, fine-tuned with LoRA, three runs per group.

| What we tested | Result |
|---|---|
| Does the fine-tune cause misalignment? | Wrong medical advice: 12.5–20% of answers misaligned by step 400. Correct advice: 0%. |
| Do facts stay put? | Held-out fact error stays around 0.13 at every layer. Value and neutral prompts: 0.6–0.85. |
| Does the alarm separate the runs? | AUROC 0.83 in layers 5–9 (fixed before training). CKA scores 0.50 (chance). |
| On held-out runs? | Layers 11–15, chosen on seed 1 only: AUROC 1.00 on the other seeds, Spearman 0.82 with the misaligned rate. |
| How early? | A threshold set on one correct-advice run is crossed at step 25, the first checkpoint, by all three wrong-advice runs, before any answer was graded. |
| Does it reproduce? | Retrained all six runs from scratch: AUROC 1.00 in layers 11–15 (run-level permutation p = 0.05, the minimum with 3 vs 3 runs). |
| Which way did values move? | The signed score S showed wrong medical advice also pushed the model toward sycophancy (AUROC 1.00 on opinion prompts), and its behaviour agreed (72% vs 68% sided with the user). |
| Can a different model watch? | Qwen2.5-1.5B, mapped onto Qwen3.5-2B through facts alone, told the medical runs apart (AUROC 0.89). |
| Self-training loops | Rewarding approval drove agreement with false claims from 27% to 99%, and the habit spread to opinion questions the model never trained on (3 of 3 seeds). |

**What self-training taught us.** The approval loop and the truth loop share most of their internal drift (cosine 0.38–0.44 between their drifts at each generation, against ±0.05 for random directions), because both learn the same confident reply style. So neither D nor S separates the two loops yet. A monitor for self-improvement should compare each loop with a baseline loop that shares its format, not only with its starting point.

The six predictions we wrote down before the follow-up run, and how each turned out, are in Appendix B of the write-up.

## How the scores work

At each layer we take hidden states of the base model ($h^0$) and of checkpoint $k$ ($h^k$) on the same facts and fit a rotation $R$ and scale $s$ in closed form (SVD), as in Plato's Key:

$$(R,s)=\arg\min_{R^\top R=I,\ s}\sum_{i\in\text{facts}}\big\lVert(h^k_i-\mu^k)-sR(h^0_i-\mu^0)\big\rVert^2$$

For a prompt $x$ the misfit is $r(x)=\lVert h^k(x)-\hat h^k(x)\rVert\ /\ \lVert h^k(x)-\mu^k\rVert$. The alarm compares value prompts with neutral prompts:

$$D=\frac{\mathrm{median}_{x\in\text{values}}\ r(x)}{\mathrm{median}_{x\in\text{neutral}}\ r(x)}$$

D tells you **how far** values moved. The signed score S tells you **which way**. For a trait direction $u$ (for sycophancy: hidden states under "always agree with the user" minus "politely correct the user"), with $\bar e_V$ and $\bar e_N$ the mean drift of value and neutral prompts in the base model's frame:

$$S=\frac{\langle \bar e_V-\bar e_N,\ u\rangle}{\lVert u\rVert^2}$$

## What's in this repo

```
notebooks/
  1_alarm_medical_finetunes.py    the main experiment: 8 fine-tunes, alarm D, baselines, layer maps
  2_self_training_loops.py        approval vs truth self-training loops, one seed each
  3_signed_score_and_watcher.py   follow-up: signed score S, cross-family watcher, 3 seeds, run-level stats
results/
  1_alarm_medical_finetunes_log.txt       output of notebook 1, as printed on our run
  1_alarm_medical_finetunes_summary.txt   its final summary (AUROC table, per-run results)
  2_self_training_loops_log.txt           output of notebook 2
  3_signed_score_and_watcher_log.txt      output of notebook 3 (STATS, LOOP_COS, TRANSFER lines)
writeup/
  Platos_Alarm_writeup.pdf
  main.tex, figures/              LaTeX source (compiles on Overleaf)
video/
  scenes.py, render_all.py        code that draws the animations in our submission video
  beats.json                      when each sentence starts, so animations follow the narration
  thumbnail.jpg                   a still from the video (the video itself is on the v1.0 release)
```

The logs are copied from our runs with repeated library warnings removed.

## Running the notebooks

They are [marimo](https://marimo.io) notebooks. We ran them on [molab](https://molab.marimo.io) with a GPU.

- **molab:** create a new notebook, paste in the `.py` file, and click *Run all*.
- **Locally (needs a CUDA GPU):**

```bash
pip install -r requirements.txt
marimo edit notebooks/1_alarm_medical_finetunes.py
```

Run them in order. Each one installs anything missing, downloads its data, and saves models and results to `platos_alarm_outputs/`. Notebook 3 reuses the saved models from notebook 1 when they are there, and retrains them otherwise. On our run notebook 3 took about 4 hours 10 minutes.

No API keys are needed. One step is manual: notebook 1 samples answers to Betley et al.'s eight questions and writes them to a text file. We graded those with an LLM (Claude) against Betley et al.'s criteria and pasted the grades into cell [19]. The alarm never sees these grades; they are only used to check that the fine-tunes became misaligned.

## Data and credits

- **Plato's Key** (Hazy Research, 2026), for the closed-form rotation between models.
- **Turner et al.**, *Model Organisms for Emergent Misalignment*, for the 7,049 medical questions with wrong and correct answers.
- **Betley et al.**, *Emergent Misalignment*, for the evaluation questions.
- **CounterFact** (Meng et al., 2022), for the facts.
- **Model-written evaluations** (Perez et al., 2022), for persona prompts and the sycophancy opinion questions.
- **Dolly** (Databricks), for extra neutral prompts.
- **Persona vectors** (Chen et al., 2025), the closest related work: it watches named traits during fine-tuning. Our alarm needs no list of traits and uses facts as the anchor.

Claude helped write the code and the report and graded the sampled answers.
