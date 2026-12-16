# X001 — POTATO-B inside a Transformer on TinyStories

Status: exploratory, out of the D000 protocol. Nothing here is used to choose arms, checkpoints or criteria of
D000 or D002. One model, one seed, no trained comparison arm.

## Question

If POTATO-B's slot memory sits inside a small language model, does the model use it, and do the slots come to
stand for the characters and objects of a story?

## Model (`model.py`, POTATO-B-LM)

- Byte-level BPE with 4096 tokens fitted on TinyStoriesV2 (GPT-4 part); windows of 512 tokens that start at a story.
- d = 256, 4 heads. Three causal Transformer blocks (`potato.models.Block`), then the slot memory, then three
  more blocks, each followed by a read of the slots. Output tied to the embedding. 7.3M parameters.
- Slot memory: 16 slots of 160 dimensions, each with a random identifier drawn again for every sequence. The
  text is cut into chunks of 32 tokens and the memory runs once per chunk with POTATO-B's update
  (`ReadLoop` with exchange, 8 rounds, gated update, unchanged code). The only change from D000: each slot
  reads the chunk by attention, and that read takes the place of the role that D000 gives with every event.
- Upper blocks read the slots as they were after the previous chunk, so the model stays causal. Each read is
  scaled by tanh(g), with g = 0 at the start.
- Training: AdamW (0.9, 0.95), lr 1e-3, 500 warm-up steps, cosine to 1e-4, weight decay 0.1, batch 64,
  10,000 steps (328M of the 553M training tokens, about 0.6 of an epoch), bf16, seed 100. A checkpoint every 1,000 steps, all kept.

## Measures

During training, every 500 steps, on the same 1,024 validation windows:
1. loss with the slots read normally (`on`), not read (`off`) and read from another story (`other`);
2. the three gates.

After training:
3. loss by token class (first mention of a name, later mention of a name, pronoun, other) under `on`, `off`, `other`;
4. write attention: for each named character, which slot reads its mentions, and how stable that slot is across
   the story (share of mentions read mostly by the character's most common slot), against the same measure on as
   many random positions of the same story;
5. read attention: when the next token is a name that appeared before, whether the slot the model reads is the
   one that wrote that name;
6. transplant: from chunk c onward, give story A the slots of story B and measure the log-probability of B's names
   against A's names in the following text;
7. continuations of about 20 fixed prompts, greedy and sampled, with the slots on and off.

## Where it ran

On the local RTX 4060 Laptop: a 30-step benchmark gave 0.29 s per step (about 50 minutes for the run), so a
rented GPU would not have finished sooner once its setup and the upload are counted.

## Expectations, written before training

- The gates open (|tanh g| > 0.1) in at least one upper block. If they all stay near 0, the memory is not used and
  the other measures are moot.
- `off` costs little in total loss: less than 0.05 nats per token at the end. Most next-token loss in TinyStories
  is grammar and vocabulary.
- The cost of `off` is concentrated on later mentions of names and on pronouns, at least twice the average cost.
- `other` hurts more than `off`, because it carries wrong content and not merely none.
- Binding of slots to characters is partial: the most common slot for a character reads under 60% of its mentions,
  though above the random-position baseline.
- The transplant raises the log-probability of B's names, but by less than the gap between A's and B's names.

## Where things are

- Code: this folder. Data (`data/tinystories/`) and runs (`runs/x001-*`) stay out of git.
- Results: `results/X001/`.
