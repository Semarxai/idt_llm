# Notes in this folder

`closure_provenance.md` describes the released closure analysis.

Files `00` to `05` are planning records of an earlier, windowed design. The reported analysis
does not rest on them. Two of their statements read differently beside the manuscript:

- **Bound on the Jensen-Shannon divergence.** `04_D6_Findings.md` reports that the typical value
  of the divergence under closure differs between conversations and does not scale as 1/W. This
  concerns the typical value. The manuscript uses an upper bound: under closure the two window
  mixtures differ by at most 1/W in total variation, and the divergence in bits is at most the
  total variation, so it is at most 1/W for every conversation. The values in the note satisfy
  this bound, and no window of C1, C2 or C3 exceeds it (`results/robustness/undamaged_c*.csv`).
- **Sensitivity to truncation and compaction.** The note finds the entropy balance insensitive to
  both on eight short transcripts. The simulated faults show the same for C2. In the longer C1
  records at W = 50 the entropy balance exceeds its bound in part of the windows, and the
  divergence in many more (`results/robustness/faults_*.csv`).
