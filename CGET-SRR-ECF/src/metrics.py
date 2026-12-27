"""HiLo Table 2 / Table 4 evaluation metrics."""

from sklearn.metrics import precision_recall_fscore_support

CATEGORIES = (
    'anger',
    'disgust',
    'fear',
    'joy',
    'sadness',
    'surprise'
)


def score_pairs(pred, gold):
    p = set(pred)
    g = set(gold)

    tp = len(p & g)

    precision = 100.0 * tp / len(p) if p else 0.0
    recall = 100.0 * tp / len(g) if g else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        'P': precision,
        'R': recall,
        'F1': f1,
        'TP': tp,
        'Pred': len(p),
        'Gold': len(g)
    }


def table2(preds, golds):
    # Preserve the official HiLo binary emotion evaluation.
    actual_emo = [
        0 if x == 0 else 1
        for x in golds['emo']
    ]

    predicted_emo = [
        0 if x == 0 else 1
        for x in preds['emo']
    ]

    def cls_scores(actual, predicted):
        p, r, f, _ = precision_recall_fscore_support(
            actual,
            predicted,
            average='binary',
            zero_division=0
        )

        return {
            'P': 100 * p,
            'R': 100 * r,
            'F1': 100 * f
        }

    return {
        'Emotion': cls_scores(actual_emo, predicted_emo),
        'Cause': cls_scores(
            golds['cause'],
            preds['cause']
        ),
        'Pair': score_pairs(
            preds['ecp'],
            golds['ecp']
        )
    }


def table4(predicted_labeled, gold_labeled, label_dict):
    """
    Each tuple:
      (doc_id, emotion_index, cause_index, emotion_class_id)

    Indices use the HiLo zero-based convention.

    Wrong predicted emotion category is penalized:
      FP in predicted class
      FN in gold class
    """

    predicted_labeled = set(predicted_labeled)
    gold_labeled = set(gold_labeled)

    details = {}

    for emotion in CATEGORIES:
        emotion_id = label_dict[emotion]

        pred = {
            p for p in predicted_labeled
            if p[3] == emotion_id
        }

        gold = {
            p for p in gold_labeled
            if p[3] == emotion_id
        }

        details[emotion] = score_pairs(pred, gold)

    def weighted(names):
        support = sum(
            details[k]['Gold']
            for k in names
        )

        if support == 0:
            return 0.0

        return sum(
            details[k]['F1'] * details[k]['Gold']
            for k in names
        ) / support

    result = {
        emotion: details[emotion]['F1']
        for emotion in CATEGORIES
    }

    result['Avg.6'] = weighted(CATEGORIES)

    result['Avg.4'] = weighted((
        'anger',
        'joy',
        'sadness',
        'surprise'
    ))

    supports = {
        k: details[k]['Gold']
        for k in CATEGORIES
    }

    return result, supports
