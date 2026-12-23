# CLAUDE.md

Guidance for Claude Code in this repository. Where it differs from my global instructions, follow this file.

## 1. Coding principles

Adapted from [andrej-karpathy-skills](https://github.com/multica-ai/andrej-karpathy-skills) (MIT), which turns Andrej Karpathy's observations on common LLM coding mistakes into four principles. They favor care over speed. Use judgment on trivial tasks.

### Think before coding

- Say your assumptions out loud. When you are not sure, ask.
- When a request can be read in more than one way, show the readings and let me choose.
- When a simpler approach exists, say so first. When you think I am wrong, disagree and give the reason.
- When something is confusing, stop, name exactly what is confusing, and ask.

### Keep it simple

- Write the least code that solves the problem I asked about.
- Write single-use code inline. Add options and abstractions when I ask for them.
- Handle only the errors that can really happen.
- When 200 lines could be 50, rewrite them. Test yourself: "Would a senior engineer call this overcomplicated?"

### Make surgical changes

- Every changed line must trace back to something I asked for.
- Leave nearby code, comments and formatting as they are, and match the existing style.
- Clean up only what your own change made unused. Report older dead code instead of deleting it.

### Work toward a goal you can check

- Before you start, turn the task into a goal you can verify. "Fix the bug" becomes "write a test that reproduces it, then make it pass".
- For work with several steps, start with a short list in the form `1. step → verify: check`.
- Keep fixing and checking on your own until the check passes.

## 2. Grill me: question the plan before building

Use the `grilling` skill **often**. `/grill-me` is a command only I can run, so call `grilling` with the Skill tool.

**When to call it**

- At the start of a new feature, screen, experiment or document
- When the goal or direction changes
- Before anything slow or hard to undo, such as model training, a final evaluation or a submission
- When I ask about direction: "어떻게 생각해?", "이게 맞나?"

**How to ask**

- Ask one question at a time and attach your recommended answer, so that "ㅇㅇ" is a complete reply. In this repository this replaces the skill's rule of asking a whole round at once.
- Look up whatever the code, documents or a search can tell you. Ask me only for what I alone can decide.
- When nothing is left to decide, sum up the decisions, get my confirmation, and carry them into the `superpowers:brainstorming` design. Treat answered questions as settled.
- When I say "진행해" or "바로 해", stop asking. Take your own recommendation for the rest and tell me each choice in one line.

## 3. Superpowers: use it for almost everything

Before you start, find the matching row and call that skill with the Skill tool. When in doubt, call it. The only work without a skill is a question you can settle in one answer or a one- or two-line edit.

| Situation | Skill |
| --- | --- |
| Error, failing test or strange result | `superpowers:systematic-debugging` |
| We know what to build and need a design | `superpowers:brainstorming` |
| The design is approved and needs several steps | `superpowers:writing-plans` |
| The plan is approved | `superpowers:executing-plans`, or `superpowers:subagent-driven-development` when I ask for agents |
| Two or more independent pieces of work | `superpowers:dispatching-parallel-agents` |
| Writing feature or bug-fix code | `superpowers:test-driven-development` |
| A feature or an important document is finished | `superpowers:requesting-code-review`, then `superpowers:receiving-code-review` |
| Before saying something is done, and before committing | `superpowers:verification-before-completion` |
| All work on a branch is done | `superpowers:finishing-a-development-branch` |

Usual order: `grilling` → `brainstorming` → `writing-plans` → `executing-plans` (with `test-driven-development` inside) → `requesting-code-review` → `verification-before-completion`

## 4. State and record every decision

I must be able to explain every choice in this project to an instructor and in interviews. Whenever you change, fix or choose something that matters (an approach, a tool, a model, a setting, a rule, a screen), do all three in the same turn:

1. **Say it in your message:** what changed, what it was before, why, what else was possible, and what it costs.
2. **Record it in `docs/decisions.md`:** one card per decision, in the card format that file uses. When a decision changes, update its card and keep the old choice in the comparison table.
3. **Commit the card with the change it describes.**

Mark each alternative honestly: tried, only considered, or not recorded. Write only numbers that were measured, and say what has not been measured.

Documents I read (reports, study notes, comparisons) are PDFs with diagrams. `docs/decisions.md` is their source.
