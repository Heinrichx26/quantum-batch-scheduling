# Online Resource Allocation With Delivery Guarantees for Quantum Cloud Services

A quantum cloud service assigns each request a budget of circuit executions (shots). If a request finishes early, the service can spend the unused processor time on other requests. Each follow-up submission incurs a charge. The online policy reserves credit for these charges and preserves the ordered list of configurations each customer would receive under a fixed allocation.

## Main results

**Molecular requests.** On 538.5 million measurements from 359 molecules, the target was 2,000 distinct configurations that passed the electron-count checks. Each entry below sums the mean number of completed requests across 12 streams in the original grouping. The gains use the unrounded means in [the replay records](results/study/service/confirm.csv).

| Shots per request | Fixed allocation | Reserve policy | Gain in completions |
| ---: | ---: | ---: | ---: |
| 100,000 | 76.42 | 101.36 | 32.64% |
| 250,000 | 141.50 | 190.69 | 34.77% |

At 250,000 shots, retaining 95% of the optimal gain from feedback required at least two follow-ups per stream of three batches in this grouping. Three were sufficient. The [follow-up limits table](results/study/service/launch_limits.csv) records the online and upper-bound results for each stream.

**Graph circuits.** For 925 circuits, each request had a budget of 16,384 shots and each submission cost the equivalent of 4,096 shots. Across [24 arrival orders](results/study/service/graph_regrouped.csv), the policy that ordered extra shots up front met the precision target for 20.67 more requests on average than optimized search with two follow-ups per stream. With five follow-ups, optimized search led by 10.75 requests.

## Check the reported comparisons

Use Python 3.11 in a fresh environment. The quick check and figures require only NumPy, pandas and Matplotlib.

~~~sh
python -m pip install numpy==2.4.6 pandas==2.3.3 matplotlib==3.10.9
python src/report.py
python src/service_report.py
python src/service_account_report.py
python src/tsc_figures.py
python src/service_figures.py
python src/service_limit_figure.py
~~~

The first command after installation verifies the input checksums and compares individual deliveries with the batch ledger. The next two reports cover the 359-molecule cohort, graph circuits, and account balances. The plotting commands read the archived results.

### Initial evaluation on 92 molecules

The following averages come from the three initial streams of 92 molecules in total. Device seconds include a modeled charge of two seconds per logical launch. A negative saving means higher consumption.

| Shots per request | Fixed completions | Best optimized opening | Online completions | Device seconds saved versus fixed |
| ---: | ---: | ---: | ---: | ---: |
| 100,000 | 12.00 | 17.57 | 18.13 | −0.71 |
| 250,000 | 30.08 | 32.97 | 33.67 | 701.73 |

Each average sums three stream means. Within each stream, the same measured histograms are shuffled twelve times and served in six batch orders. The gain over fixed service is 51.04% and 11.91%. The incremental gain over the better spending rule for the optimized opening is 3.16% and 2.11%.

The three plotting scripts read stored tables and write seven vector plots under `article/figures`. Figure 8 shows combined minus search across three charges. The markers and bars show the mean and range over the same 24 arrival permutations at the quarter-allocation fee. Figure 2 is editable in `article/diagram/service.drawio`. In that directory, run `pdflatex service-complete.tex` to combine the Inkscape vector layers and text into the single-page `service-complete.pdf`.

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

## Limits on extra submissions

With the controller dependencies installed, read the archived results with the first command. The remaining commands check both recursions against direct enumeration and replay the measured prefixes with the same stream budgets. Each pilot covers a small subset. Full replays write to `results/service`.

~~~sh
python src/service_launch_limits.py report
python src/service_launch_check.py pilot
python src/service_launch_check.py full
python src/service_launch_limits.py pilot
python src/service_launch_limits.py full --workers 4
python src/service_launch_limits.py pilot --regrouped
python src/service_launch_limits.py full --regrouped --workers 4
~~~

The archive contains 1,728 original and 5,184 regrouped paths. Limit zero permits only prepaid orders. The online rules use at most one follow-up per batch. The pathwise bound allows an unused repair slot to carry forward. At 250,000 shots the one-slot upper bound and three-slot lower bound on the share of optimal feedback gain are 91.60% (rounded up) and 96.70% (rounded down) on the original streams. Across 24 regroupings of the same molecules the pooled three-slot lower bound rounds to 91.24%. Two individual bounds reach 95%. The limited reserve opening uses the full remaining horizon. The settlement sets aside one fee for each later batch up to the number of slots left after a follow-up, with the half-completion exception.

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

## Evaluation on 359 molecules, inspection prices and delay

The 359 molecules in the main results come from the remaining measurements in the molecular archive. The controller and the two search rules receive the same historical bank. The reserve policy can sample again before settlement. Each purchase must leave enough funds to complete every outstanding obligation if all short orders fail. The four source digests in `results/study/service/plan.csv` identify the files used in the confirmation.

| Shots per request | Fixed | One-launch bound | Search with early check | Reserve | Feedback bound | Reserve savings vs. fixed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100,000 | 76.42 | 79.25 | 100.11 | 101.36 | 110.50 | 2.15% |
| 250,000 | 141.50 | 143.33 | 190.69 | 190.69 | 191.36 | 11.97% |

Each row sums twelve stream means. At the smaller allocation, the reserve and search with the early check encounter a later arrival below one fee in 5 and 92 of 864 paired scenarios. The two rules tie in mean delivery at the larger allocation. If the account can deposit exactly the missing fee at a boundary, search with the early check reaches 102.18 at 100,000 shots after 2.55 seconds of deposits, while reservation reaches 101.39 after 0.12 seconds. The deposit replay records this regime separately. The delay calculation applies observed waiting times to a model of the device charges. The repeated scenarios keep molecules within their stream.

The commands below write new results under `results/service`. Postprocessing uses local results when present and otherwise reads the published ledgers under `results/study/service`. Reports and figures always use the published ledgers. The confirmation and sensitivity files also include the three initial streams. Select volume labels starting with `extension` to obtain the twelve additional streams.

~~~sh
python src/service_reserve.py pilot
python src/service_reserve.py full
python src/service_plans.py pilot
python src/service_plans.py full
python src/service_trials.py pilot --workers 2
python src/service_trials.py development
python src/service_trials.py classes
python src/service_trials.py confirm
python src/service_trials.py sensitivity
python src/service_openings.py pilot
python src/service_openings.py full
python src/service_peers.py pilot
python src/service_peers.py full
python src/service_frontier.py pilot
python src/service_frontier.py full
python src/service_timing.py pilot
python src/service_timing.py full
python src/service_turnaround.py pilot
python src/service_turnaround.py full
python src/service_renewal.py pilot --workers 2
python src/service_renewal.py full --workers 5
~~~

## Contingent payments and historical continuation

The fixed controller study precedes the joint policy analysis. The latter reuses the molecular measurements to compare operating decisions. It values released time and the risk of missing the next inspection on a common distribution of failures. In service_joint.py, the shared fee is active when at least one short order needs repair. The solver selects a discrete order per request. The verifier independently enumerates order combinations and optimizes their outcome probabilities. The final allocation in service_continuation.py uses the historical minimum credit for each attainable delivery count. Only the 245 historical molecules enter these continuation curves.

At 100,000 shots the joint policy that closes after full prepayment delivers 102.04 requests in 70.13 launches across the original twelve streams. Reservation delivers 101.36 in 83.85. In the twelve random regroupings the corresponding averages are 100.51 in 68.58 and 102.18 in 81.92. Each regrouping reuses the measured histograms with new sample orders. The account study gives all three replenishment schedules a common incremental limit of two seconds per stream. Search with the early check uses 2.55 seconds of deposits on demand and reaches 102.18 deliveries across streams. Scheduling the entire 24 seconds over arrivals gives 101.51.

The matched comparisons isolate the dependence model, the price of keeping access to an inspection and optional settlement after prepayment. Separately pricing the two risks gives the same deliveries on the 864 original paths at 100,000 shots. Removing only the jump in the continuation curve lowers deliveries from 102.04 to 100.49. A hard reserve of one fee gives 101.76. The variant with optional settlement reaches 101.75 on the first twelve random partitions, compared with 100.51 on closing immediately after prepayment. A further twelve partitions use new permutations of the same 359 measurement sets. The optional rule delivers 100.21 requests with 68.57 submissions, compared with 100.94 in 81.61 for reservation.

The one-launch hindsight value gives an upper bound on delivery below the first fee. For the empirical distribution of paths, a lower bound on the share of optimal online gains requiring feedback is (reserve minus one-launch bound) divided by (reserve minus fixed). At 100,000 and 250,000 shots the bounds are 88.64% and 96.27%. The access study recomputes the minimum credit on 5,184 stream paths from 24 partitions of the same molecules. The lowest share bound across partitions is 82.09% at 100,000 shots, 89.01% at 150,000 and 93.41% at 250,000. These values measure access to within-batch feedback under the service guarantee.

For the original groups, the joint policy with optional purchases saves time relative to reservation above 2.48 seconds of delay per avoided submission at 100,000 shots and 46.74 seconds at 250,000. Replaying the six delay traces saves 19.20 seconds and costs 337.11 seconds, respectively. The calculations include modeled device charges and measured computation on a single warm worker.

The following commands check the pricing and allocation problems, run the comparisons, measure a single worker and replay the delay windows. The accounts comparison covers fixed, immediate, scheduled and contingent funding. The continuation and components comparisons use fixed credit. Regrouping tests 100,000, 150,000 and 250,000 shots. The delay script uses archived measurements of planning time, which vary across machines. It records seconds saved by the joint policy relative to reservation.

~~~sh
python src/service_joint_check.py pilot
python src/service_joint_check.py full
python src/service_continuation.py pilot
python src/service_continuation.py full
python src/service_accounts.py pilot accounts --workers 2
python src/service_accounts.py full accounts
python src/service_accounts.py pilot continuation --workers 2
python src/service_accounts.py full continuation
python src/service_accounts.py pilot components --workers 2
python src/service_accounts.py full components
python src/service_accounts.py pilot regroup --workers 2
python src/service_accounts.py full regroup
python src/service_dependence.py pilot
python src/service_dependence.py full
python src/service_dependence.py pilot --study settlement
python src/service_dependence.py full --study settlement
python src/service_dependence.py pilot --study recourse
python src/service_dependence.py full --study recourse
python src/service_accounts.py pilot transfer --workers 2
python src/service_accounts.py full transfer
python src/service_access.py pilot --workers 2
python src/service_access.py full
python src/service_worker.py pilot
python src/service_worker.py full
python src/service_worker.py pilot --joint
python src/service_worker.py full --joint
python src/service_worker.py pilot --recourse
python src/service_worker.py full --recourse
python src/service_joint_delay.py pilot
python src/service_joint_delay.py full
~~~

## Projected energies and ordered graph records

To recompute projected energies, download the four Hamiltonian files `fcidump.tar.bz2.part000` through `part003` from [Zenodo 24156730](https://doi.org/10.5281/zenodo.24156730) to `data/sqd`. The parser verifies their recorded checksums. The repository includes the postselected inputs. To check the raw sampling archive as well, place all 25 `lucj.tar.bz2.partNNN` files in the same folder and run `python src/service_archive.py samples pilot` followed by the full stage. That command verifies the additional histograms against the raw archive. The determinant projection uses the rightmost column of each spin sector for orbital zero and checks both sector encodings against Qiskit. Each matrix uses the delivered configurations prior to partitioning. The energy differences refer to these nested subspaces.

~~~sh
python src/service_archive.py integrals pilot
python src/service_archive.py integrals full
python src/service_projection.py
python src/service_energy.py pilot
python src/service_energy.py primary
python src/service_energy.py extended
~~~

The graph study uses the optimal-angle measurements from [Google AI Quantum and Collaborators, Sycamore QAOA experimental data, version 2](https://doi.org/10.6084/m9.figshare.12597590.v2). The downloader retrieves about 1.12 GB from Figshare and checks the file digests. Raw measurements remain local. The parser reads the stored fields and verifies the mean and standard error on each circuit. The first five graph indices supply the historical bank and the next five supply the replay. The assignments and estimates use the same 925 evaluation records in stored order.

~~~sh
python src/sycamore_source.py pilot
python src/sycamore_source.py full
python src/service_endpoints.py pilot
python src/service_endpoints.py full
python src/service_graphs.py pilot
python src/service_graphs.py full
python src/service_graph_limits.py pilot
python src/service_graph_limits.py full
python src/service_graph_regrouped.py pilot
python src/service_graph_regrouped.py full
python src/service_graph_switch.py pilot
python src/service_graph_switch.py full
~~~

To verify the archived submission limits without downloading graph records, run the following commands with the controller dependencies installed.

~~~sh
python src/service_graph_limits.py report
python src/service_graph_regrouped.py report
python src/service_graph_switch.py report
~~~

Each of the five streams has 185 circuits in 19 batches. The original grid covers both tasks, three allocations, three charges and limits from zero to 19 (1,800 stream settings). The arrival study permutes each stream 24 times at a quarter-allocation fee and limits of 0, 1, 2, 5 and 19 (3,600 settings). Both studies preserve the order of shots within each circuit. The report sums across streams before averaging over permutations.

The protected and independent columns use fixed service after exhausting follow-ups. The reserve_buy and search_buy columns allow prepaid supplements at that point or below one fee of credit. The combined rule uses the largest of five historical crossing times with 5% slack for short orders and buys affordable extras in the same submission. Deferred commits the extras but sends them with any repairs. Cancel drops pending extras on completed requests. Every rule uses its own resulting state at the next arrival. The saved column counts avoidable launches holding the deferred decisions fixed. Suffixes _spent and _extra denote charges in shot units (including fees) and actual extra submissions.

For the 16,384-shot precision task at two slots per stream, combined averages 759.50 deliveries, search with prepayment 738.83 and cancellation 746.25. At five slots, search with prepayment averages 10.75 more deliveries than combined. These contrasts reuse the same 925 records.

The policy choice in `graph_switch.csv` uses five validation streams. Each holds out one historical graph index and uses the other four as matches. Select by total deliveries, lower charge, then smaller threshold. Zero chooses combined and 19 chooses search whenever inspection is affordable. The switch uses search when remaining batches divided by unused slots is at most the chosen threshold. With no slots or insufficient credit, both rules prepay. The static choice compares only the endpoints. Evaluation uses all five historical matches and holds the choices fixed across every arrival permutation. At 16,384 shots and a 4,096-shot charge for precision, the static choice selects combined for limits 1 through 3 and search for 4 through 19. The script checks both endpoints against the archived counts, charges and submission counts.

## Data and attribution

- Julian Schuhmacher, Stefano Barison, Doriela Grabocka, Alberto Baiardi, Federico Zipoli, Patrick Ruch, Teodoro Laino and Matteo Manica (2026). *A Molecular Hamiltonian and Quantum-Hardware Samples Dataset for Sample-based Quantum Diagonalization*. [Zenodo 24156730](https://doi.org/10.5281/zenodo.24156730). The molecular metadata, postselection table and processed measurements in `data/sqd` are shared under the [Community Data License Agreement – Permissive 2.0](data/sqd/LICENSE.txt).
- Julen Larrucea (2026). *Benchmark data for Accuracy-Cost Trade-offs for Reference VQE Calculations of H₂ on IBM Quantum Hardware*. [Zenodo 22018002](https://doi.org/10.5281/zenodo.22018002). The calculations, iterations and data dictionary in `data/vqe` are a subset of the source files under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). The analysis pairs consecutive timing windows with modeled device charges.

For Aachen, each processed file contains distinct accepted strings and their multiplicities. The remainder of the 1,500,000 shots per molecule represents invalid outcomes. Each half of an accepted string has half the active electron count. The first 13 archive parts supply 3 processing checks, 245 historical molecules, 61 development molecules and 92 initial evaluation molecules. The next 359 bring the total to 760 molecules. Fez supplies 30 molecule and circuit-setting requests. The supplementary material specifies the permutations, circuit order and accounting convention.

The [MIT license](LICENSE) covers the software. The source data retain the terms above.
