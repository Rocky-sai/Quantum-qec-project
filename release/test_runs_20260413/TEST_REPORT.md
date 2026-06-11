# QEC Test Report

## Profiles Executed
- tiny_mixed
- fast_mixed_dense
- tiny_toy
- tiny_hgp
- tiny_lifted

## Headline Results
- tiny_mixed: best=repetition_majority acc=1.0000; best_nontrivial=qldpc_pymatching_projected acc=0.6000; fastest=repetition_majority time_us=0.142
- fast_mixed_dense: best=repetition_majority acc=1.0000; best_nontrivial=qldpc_pymatching_projected acc=0.6988; fastest=repetition_majority time_us=0.055
- tiny_toy: best=repetition_majority acc=1.0000; best_nontrivial=qldpc_pymatching_projected acc=0.6000; fastest=repetition_majority time_us=0.227
- tiny_hgp: best=repetition_majority acc=1.0000; best_nontrivial=qldpc_pymatching_projected acc=0.6000; fastest=repetition_majority time_us=0.194
- tiny_lifted: best=repetition_majority acc=1.0000; best_nontrivial=qldpc_pymatching_projected acc=0.6000; fastest=repetition_majority time_us=0.153

## Notes
- Repetition decoder is expected to dominate on repetition baseline setting; non-trivial comparison uses qLDPC-oriented decoders.
- Statistical confidence and significance are available in decoder_significance.csv and decoder_significance.md per profile.
