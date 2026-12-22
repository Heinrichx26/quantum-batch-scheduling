# Quantum batch scheduling

A cloud service assigns a fixed number of circuit executions (shots) to each request. A request needs distinct configurations that pass electron-count checks. A customer who reaches the target early releases unused time. The scheduler must preserve the configurations each customer would receive under the original allocation, including when a second submission becomes necessary.

## Check the reported comparisons

Use Python 3.11 in a fresh environment. The quick check and figures require only NumPy, pandas and Matplotlib.

~~~sh
python -m pip install numpy==2.4.6 pandas==2.3.3 matplotlib==3.10.9
python src/report.py
python src/tsc_figures.py
~~~

The report verifies SHA-256 checksums, checks per-request deliveries against the batch ledger and recomputes the following averages from paired paths. Device seconds include a modeled charge of two seconds per logical launch. A negative saving means higher consumption.

| Shots per request | Fixed completions | Best optimized opening | Online completions | Device seconds saved versus fixed |
| ---: | ---: | ---: | ---: | ---: |
| 100,000 | 12.00 | 17.57 | 18.13 | −0.71 |
| 250,000 | 30.08 | 32.97 | 33.67 | 701.73 |

Each average sums three stream means. Within each stream, the same measured histograms are shuffled twelve times and served in six batch orders. The gain over fixed service is 51.04% and 11.91%. The incremental gain over the better spending rule for the optimized opening is 3.16% and 2.11%.

The plotting script reads archived tables and writes five vector plots under `article/figures`. Figure 2 is editable in `article/diagram/service.drawio`. In that directory, run `pdflatex service-complete.tex` to combine the Inkscape vector layers and text into the single-page `service-complete.pdf`.

## Run the controller

Install the remaining packages in the same environment. On Windows, install the sampling add-on separately using the second command. The replay uses its subsampling module. The separate installation avoids pulling in the optional workflow for molecular energy calculations on Windows.

~~~sh
python -m pip install -r requirements.txt
# Windows only
python -m pip install --no-deps qiskit-addon-sqd==0.15.0
~~~

Run the pilot first. The interactive worker receives only the identifiers returned by the newly paid shots. The policy sees the distinct count and the number of singletons. The evaluator checks debit feasibility before each response and compares the delivered prefix with fixed service after settlement.

~~~sh
python src/quota_online_replay.py pilot
python src/quota_online_replay.py full
python src/quota_delivery_ledger.py pilot
python src/quota_delivery_ledger.py full
python src/quota_break_even.py pilot
python src/quota_break_even.py full
~~~

The full replay covers 1,296 stream paths, 3,888 batches and 39,744 request executions across the main, selective and delay-aware policies. Local processing times depend on the machine and warm-up state.

## Recompute path bounds and comparisons

The archive includes the historical policy score tables, forecast bank, selector draws and development decisions. The selection check recomputes 100 decisions per selector and allocation from the historical scores. Use the commands below for the held-out evaluation. The first run may include compilation by Numba.

~~~sh
python src/quota_recourse_test.py history-pilot
python src/quota_recourse_test.py history
python src/quota_recourse_test.py smoke trial11
python src/quota_recourse_test.py full trial11
python src/quota_recourse_test.py full trial12
python src/quota_recourse_test.py full trial13
python src/quota_recourse_audit.py pilot
python src/quota_recourse_audit.py full
~~~

Each stage reads the published tables in `results/study` by default. New tables go to `results/replay`. Set `TSC_USE_REPLAY=1` to have downstream calculations prefer newly computed tables where available. Run the three trial commands before the audit in that mode. The plotting script always reads the published tables.

The following programs take `pilot` or `full` as their last argument. For example, run `python src/quota_nominal_replay.py pilot`. The path evaluator and the interactive worker share the same allocation rules.

| Question | Program in `src` |
| --- | --- |
| What does initial credit buy? | `quota_initial_balance.py` |
| Can an optimized first submission recover the gain? | `quota_nominal_replay.py` |
| How does conservative pricing perform? | `quota_oacp_test.py` |
| How do the launch fee and uncertain shot durations affect the decision? | `quota_stream_prices.py` |
| What changes when an individual entitlement is relaxed? | `quota_commitment_sensitivity.py` |
| How do group composition and forecast transfer affect delivery? | `quota_batch_mix.py`, `quota_class_transfer.py` |
| How do alternative opening and reserve rules perform? | `quota_sparse_study.py`, `quota_pooled_test.py`, `quota_renewal_test.py` |
| Does the policy transfer to a second processor? | `quota_device_replay.py` |
| How much queueing delay can the service absorb? | `quota_wall_clock.py`, `quota_break_even.py` |

The four sequential selection algorithms are in `efg.py`, `ddoa.py`, `transport.py` and `group_exploration.py`. They rank a common set of sixteen service policies. The beam search and annealing comparisons use the same opening objective in `quota_nominal.py`, with an independent bound in `audit_search.py`. The pricing transfer is in `quota_oacp.py`. These are implementations adapted to the service decisions in the paper.

## Data and attribution

- Julian Schuhmacher, Stefano Barison, Doriela Grabocka, Alberto Baiardi, Federico Zipoli, Patrick Ruch, Teodoro Laino and Matteo Manica (2026). *A Molecular Hamiltonian and Quantum-Hardware Samples Dataset for Sample-based Quantum Diagonalization*. [Zenodo 24156730](https://doi.org/10.5281/zenodo.24156730). The molecular metadata, postselection table and processed measurements in `data/sqd` are shared under the [Community Data License Agreement – Permissive 2.0](data/sqd/LICENSE.txt).
- Julen Larrucea (2026). *Benchmark data for Accuracy-Cost Trade-offs for Reference VQE Calculations of H₂ on IBM Quantum Hardware*. [Zenodo 22018002](https://doi.org/10.5281/zenodo.22018002). The calculations, iterations and data dictionary in `data/vqe` are a subset of the source files under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). The analysis pairs consecutive timing windows with modeled device charges.

For Aachen, each processed file contains distinct accepted strings and their multiplicities. The remainder of the 1,500,000 shots per molecule represents invalid outcomes. Each half of an accepted string has half the active electron count. The first 13 archive parts supply 3 processing checks, 245 historical molecules, 61 development molecules and 92 evaluation molecules. Fez supplies 30 molecule and circuit-setting requests. The supplementary material specifies the permutations, circuit order and accounting convention.

The [MIT license](LICENSE) covers the software. The source data retain the terms above.
