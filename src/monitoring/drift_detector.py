import numpy as np

def calculate_psi(expected, actual, buckets=10):
    """Calculates Population Stability Index to detect Data Drift."""
    def scale_range(input, min, max):
        input += -(np.min(input))
        input /= np.max(input) / (max - min)
        input += min
        return input

    breakpoints = np.arange(0, buckets + 1) / (buckets) * 100
    breakpoints = scale_range(breakpoints, np.min(expected), np.max(expected))
    
    expected_percents = np.histogram(expected, breakpoints)[0] / len(expected)
    actual_percents = np.histogram(actual, breakpoints)[0] / len(actual)
    
    def sub_psi(e_perc, a_perc):
        if a_perc == 0:
            a_perc = 0.0001
        if e_perc == 0:
            e_perc = 0.0001
        value = (e_perc - a_perc) * np.log(e_perc / a_perc)
        return value
        
    psi_value = np.sum(sub_psi(expected_percents[i], actual_percents[i]) for i in range(0, len(expected_percents)))
    return psi_value

def check_drift(baseline_df, current_df, threshold=0.2):
    """Checks for drift and returns a warning if PSI > threshold."""
    drifts = {}
    for col in baseline_df.select_dtypes(include=['int64', 'float64']).columns:
        if col in current_df.columns:
            psi = calculate_psi(baseline_df[col].dropna(), current_df[col].dropna())
            if psi > threshold:
                drifts[col] = psi
                
    if drifts:
        print(f"WARNING: Data Drift Detected (PSI > {threshold}) in features: {drifts}")
    return drifts
