import numpy as np

def multivariate_kl_divergence(mu_p, Cov_p, mu_q, Cov_q):
    d = len(mu_p)
    diff = mu_p - mu_q

    log_term = (
        np.linalg.slogdet(Cov_q)[1]
        - np.linalg.slogdet(Cov_p)[1]
    )

    trace_term = np.trace(np.linalg.solve(Cov_q, Cov_p))
    mean_term = diff @ np.linalg.solve(Cov_q, diff)

    return float(
        0.5 * (log_term + trace_term + mean_term - d)
    )