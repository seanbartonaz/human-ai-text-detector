import numpy as np

def ensemble_prediction(probabilities, weights=None):

    if weights is None:
        # Equal-weight ensemble
        ai_probability = np.mean(probabilities)

    else:
        # Weighted ensemble
        ai_probability = np.average(
            probabilities,
            weights=weights
        )

    return {
        "Human": 1 - ai_probability,
        "AI": ai_probability
    }
