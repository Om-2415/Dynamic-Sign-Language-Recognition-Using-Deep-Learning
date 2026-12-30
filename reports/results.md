| Task | Model | Split | Seeds | Accuracy | Macro-F1 | External acc. | Params (M) | CPU latency (ms) |
|---|---|---|---|---|---|---|---|---|
| dynamic | mobilenet_v3_large+gru | wlasl100 | 1 | 0.090 | 0.065 | - | 3.93 | 839.3 |
| dynamic | mobilenet_v3_large+lstm | wlasl100 | 1 | 0.040 | 0.025 | - | 4.25 | 838.2 |
| dynamic | mobilenet_v3_large+none | wlasl100 | 1 | 0.100 | 0.081 | - | 3.07 | 838.8 |
| keypoint | pose+gru_bi (mirror) | aslcitizen98 | 3 | 0.860 ± 0.012 | 0.853 ± 0.012 | - | 1.28 | 0.9 |
| keypoint | pose+gru_bi (mirror) | combined98 | 3 | 0.878 ± 0.014 | 0.873 ± 0.014 | - | 1.28 | 0.9 |
| keypoint | pose+gru_bi (mirror) | wlasl100 | 3 | 0.607 ± 0.021 | 0.581 ± 0.029 | 0.408 ± 0.033 | 1.28 | 0.9 |
| keypoint | pose+lstm_bi (mirror) | aslcitizen98 | 3 | 0.838 ± 0.003 | 0.827 ± 0.002 | - | 1.65 | 1.0 |
| keypoint | pose+lstm_bi (mirror) | combined98 | 3 | 0.851 ± 0.003 | 0.844 ± 0.003 | - | 1.65 | 1.0 |
| keypoint | pose+lstm_bi (mirror) | wlasl100 | 3 | 0.533 ± 0.040 | 0.497 ± 0.022 | 0.311 ± 0.030 | 1.65 | 1.0 |
| keypoint | pose+none_bi (mirror) | aslcitizen98 | 3 | 0.887 ± 0.002 | 0.884 ± 0.004 | - | 0.13 | 0.1 |
| keypoint | pose+none_bi (mirror) | combined98 | 3 | 0.902 ± 0.000 | 0.901 ± 0.001 | - | 0.14 | 0.1 |
| keypoint | pose+none_bi (mirror) | wlasl100 | 3 | 0.643 ± 0.035 | 0.632 ± 0.048 | 0.505 ± 0.012 | 0.14 | 0.1 |
| static | custom_cnn | static_random | 3 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.409 ± 0.032 | 1.18 | 8.3 |
| static | efficientnet_b0 | static_random | 3 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.744 ± 0.017 | 4.04 | 89.1 |
| static | efficientnet_b0 (aug robust) | static_random | 3 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.731 ± 0.025 | 4.04 | 89.9 |
| static | mobilenet_v3_large | static_random | 3 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.716 ± 0.007 | 3.00 | 44.0 |
| static | mobilenet_v3_large (aug robust) | static_random | 3 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.762 ± 0.004 | 3.00 | 43.0 |
