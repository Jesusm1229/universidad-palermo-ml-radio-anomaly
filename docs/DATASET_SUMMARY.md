# Dataset Summary

- Train shape: (1698, 22)
- Test shape: (425, 21)
- Channels: 9
- Positive rate: 0.2044

## Class distribution

| anomaly | count |
| --- | --- |
| 0 | 1351 |
| 1 | 347 |

## Anomaly rate by channel

| channel | anomaly_rate |
| --- | --- |
| CADC0890 | 0.75 |
| CADC0874 | 0.3548 |
| CADC0886 | 0.25 |
| CADC0872 | 0.2403 |
| CADC0888 | 0.2376 |
| CADC0873 | 0.1772 |
| CADC0892 | 0.1598 |
| CADC0894 | 0.1478 |
| CADC0884 | 0.0 |

## Top absolute correlations with anomaly

| feature | correlation |
| --- | --- |
| smooth10_n_peaks | 0.5308 |
| len | 0.2944 |
| sampling | -0.2624 |
| kurtosis | 0.2316 |
| duration | 0.1884 |
| var | -0.1788 |
| len_weighted | 0.1721 |
| n_peaks | 0.1678 |
| std | -0.1662 |
| diff2_var | 0.1592 |