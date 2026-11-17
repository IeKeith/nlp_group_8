"""Shared code for 'Prompt, Probe or Fine-Tune?' (SUTD 50.040 NLP project).

Modules
  paths     project directories
  config    configs/experiment.yaml loader, hashing (one config drives every notebook)
  data      E2H-AMC download / canonical table / model input text
  split     random 70/15/15 contest-stratified split + CV folds + nested label-budget subsets
  runs      write-once run folders (predictions + resolved config + cost)
  cost      consistent GPU-hour / memory / token accounting
  parsing   rating parser + unparseable-output policy (applied at evaluation time)
  metrics   rho, r, within-contest rho, partial rho, cluster bootstrap, paired tests, Holm
  modeling  GPU code (lazy imports): generation, hidden states, LoRA training loop
  mock      synthetic runs for CPU testing of evaluation (written to runs_mock/, flagged mock)
"""
