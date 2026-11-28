"""Common post-training evaluation (Section 2.5).

Every method exports one representation per trial and fold
(``clustering_outputs_run<i>.npz``, see :mod:`jigsaws_kinclust.training`).
This package applies the same procedure to all of them:

* :mod:`.registry`    display name -> result folder
* :mod:`.io`          read fold files and attach experience labels and tasks
* :mod:`.clustering`  training-fold k-means (K = 2 and K = 3) and nearest-centroid assignment
* :mod:`.alignment`   Hungarian cluster-to-category alignment
* :mod:`.affinity`    normalized inverse-distance affinities (Eq. 11) and the score s
* :mod:`.metrics`     ARI, NMI and balanced accuracy on pooled out-of-fold assignments
* :mod:`.profiles`    task-specific, integrated and task-omission surgeon profiles (Eqs. 12-13)
* :mod:`.consensus`   assignment stability (Eq. 14) and consensus matrices (Eq. 15)
* :mod:`.pipeline`    end-to-end run writing tidy CSV tables
* :mod:`.diagnostics` exploratory cluster-number diagnostics on Stage-1 embeddings (Section 2.5.2)
"""
