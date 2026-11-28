# Pilot curves behind Section 5.2

Periodic-evaluation curves of the three 3.2M-step flat pilot runs (linear
learning-rate schedule). The protocol of the thesis replaced these runs, and the
run directories no longer exist; these curves are the record behind the pilot
figures of Section 5.2:

- trailing slopes of +1.9 to +2.5 VP of margin per 1M steps;
- the final 15% of each curve against the preceding 15%, pooled
  +10.46 -> +11.41 VP, t = 4.58, p < 0.001;
- the adopted stopping rule (window 60, minimum slope 0.4, patience 3) stops
  none of the three runs.

Columns: `timesteps`, `mean_margin`, `std_margin` and `win_rate`, one row per
periodic evaluation (every 20,000 steps).
The derivation is in `../notes/convergence_protocol.md`.
