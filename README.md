# Moral Alignment for LLM-based Agent Extension

We replicate the paper .....
Most of the code therefore is extracted from......, with key edits and changes being....

## Abstract

Fill in later

## Objectives


 The purpose of this experiment is to compare two ways of encoding moral values into language models: 
(1) text-based encoding: supplying a moral theory via prompts or text fine-tuning (e.g., “be utilitarian” or “follow deontological rules”)
(2) reward-based encoding (From the paper, Moral Alignment for LLMS): shaping behaviour by training models with explicit intrinsic reward functions that formalize those moral theories (e.g., utilitarian reward = sum of players’ payoffs; deontological reward = penalty for rule violations).
By running identical decision-making tasks (iterated matrix games) across the two approaches, we aim to measure which method more reliably produces behaviour consistent with the target moral theory, which generalizes better to new games, and which is more robust to prompt or context perturbations.

## Theory of Change

If values are represented as intrinsic rewards during training, then the model will internalize those values as parts of its objective and will therefore: 
(a) produce behaviour that more consistently maximizes the encoded value (higher alignment score) in the training environment
(b) generalize better to novel but related decision problems because the optimization target (reward) directly shapes policy
(c) be more robust to changes in surface language or prompt phrasing because the policy is learned rather than only suggested at inference time. 
It would be useful to test whether encoding values in rewards is actually more powerful at finetuning models to learn values than finetuning values in text based learning.




