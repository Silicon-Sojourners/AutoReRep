import numpy as np

from autorerep.openlab.repair_cohorts import opposition, outcomes


def test_query_has_no_knowledge_of_other_rows_or_labels():
    support = np.eye(2)[[0, 0, 1, 1]]
    labels = np.array([0, 0, 1, 1])
    groups = np.arange(4)
    query = np.stack([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    p = np.eye(2)[[[0, 0, 1, 1], [0, 1, 1, 1]]]
    mask = opposition(support, labels, groups, query, p)
    assert mask.tolist() == [True, False, False, False]
    for i in range(4):
        assert opposition(support, labels, groups, query[[i]], p[:, [i]])[0] == mask[i]
    candidate = np.eye(2)[[[1, 1, 0, 1], [1, 1, 0, 1]]]
    a = outcomes(mask, np.array([1, 1, 1, 0]), p, candidate)
    assert a["all"]["shared_fixes"] == 1 and a["all"]["shared_harms"] == 1
    assert a["opposed"]["fix_rate"] == 1 and a["opposed"]["harm_rate"] is None
    assert a["other"]["fix_rate"] == 0 and a["other"]["harm_rate"] == 1
    assert a["all"]["delta"] == 0.125
    b = outcomes(np.zeros(4, bool), np.zeros(4, int), p, p)
    assert b["opposed"]["n"] == 0 and b["opposed"]["delta"] is None
