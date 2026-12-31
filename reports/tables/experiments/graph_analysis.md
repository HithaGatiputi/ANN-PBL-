# Learned graph analysis

Test split, all bars, five seeds. Edge weights are A[receiver, sender]; rows sum to 1 and the self-loop is at least 0.5 by construction. They are learned predictive associations, not causal economic links.

| Subset | n | Mean off-diagonal | SD | Min | Max | Mean diagonal | Entropy | Change per bar |
|---|---|---|---|---|---|---|---|---|
| all | 801 | 0.0991 | 0.0152 | 0.0235 | 0.2575 | 0.6037 | 1.2141 | 0.1792 |
| event | 268 | 0.0990 | 0.0158 | 0.0235 | 0.2575 | 0.6038 | 1.2134 | 0.1849 |
| non-event | 533 | 0.0991 | 0.0148 | 0.0299 | 0.2356 | 0.6037 | 1.2144 | 0.1763 |
| high volatility | 446 | 0.0990 | 0.0156 | 0.0235 | 0.2575 | 0.6041 | 1.2130 | 0.1808 |
| low volatility | 355 | 0.0992 | 0.0141 | 0.0256 | 0.2521 | 0.6033 | 1.2155 | 0.1771 |
| growth | 94 | 0.0990 | 0.0157 | 0.0299 | 0.2385 | 0.6040 | 1.2131 | 0.1871 |
| labour | 55 | 0.0991 | 0.0148 | 0.0326 | 0.2575 | 0.6038 | 1.2137 | 0.1826 |
| energy | 37 | 0.0990 | 0.0160 | 0.0318 | 0.2424 | 0.6040 | 1.2128 | 0.1889 |
| monetary_policy | 31 | 0.0991 | 0.0157 | 0.0235 | 0.2354 | 0.6035 | 1.2137 | 0.1881 |
| treasury_auction | 23 | 0.0991 | 0.0156 | 0.0339 | 0.2384 | 0.6038 | 1.2130 | 0.1688 |
| inflation | 21 | 0.0992 | 0.0131 | 0.0321 | 0.2521 | 0.6032 | 1.2156 | 0.1880 |
| political | 7 | 0.0989 | 0.0161 | 0.0277 | 0.2136 | 0.6043 | 1.2110 | 0.1802 |

Maximum possible entropy given the 0.5 self-loop floor is 1.2275 (uniform senders).

**Stability across seeds:** correlation between the mean graphs of two seeds is +0.01 on average (range -0.79 to +0.99).

## Learned edges versus conventional graphs

Compared as each sender's share of the incoming cross-asset weight; 0.25 is uniform.

| Conventional graph | Correlation with learned edges | Mean abs. difference in sender share |
|---|---|---|
| pearson | +0.09 | 0.205 |
| abs_corr | -0.00 | 0.131 |
| mutual_info | +0.24 | 0.026 |
| full | undefined (constant) | 0.008 |
| rolling_corr (mean) | +0.07 | 0.013 |

## Inference-time perturbations

Negative ΔAUC or positive ΔBrier means the perturbation hurt. Shuffling and randomising are repeated 20 times and the range covers repeats (averaged over seeds); the deterministic perturbations show the range over seeds. Event shuffles are scored on event samples only.

| Perturbation | ΔAUC | 95% range | ΔBrier | Mean |Δ probability| |
|---|---|---|---|---|
| shuffle reaction signatures across events | +0.0083 | [-0.0000, +0.0167] | -0.00102 | 0.0329 |
| shuffle event vectors across events | +0.0159 | [-0.0352, +0.0476] | -0.00010 | 0.1067 |
| randomise off-diagonal edges | +0.0008 | [-0.0016, +0.0029] | -0.00070 | 0.0184 |
| replace edges by static correlation | -0.0049 | [-0.0231, +0.0196] | +0.00256 | 0.0503 |
| cut USD → Gold | +0.0054 | [-0.0032, +0.0121] | -0.00230 | 0.0134 |
| cut Bonds → Gold | +0.0003 | [-0.0014, +0.0047] | -0.00086 | 0.0130 |
| cut Equities → Gold | +0.0036 | [-0.0024, +0.0095] | -0.00170 | 0.0111 |
| cut Oil → Gold | +0.0022 | [-0.0041, +0.0071] | -0.00181 | 0.0119 |
| cut Gold → USD | -0.0029 | [-0.0062, +0.0022] | +0.00096 | 0.0161 |
| cut Bonds → USD | -0.0023 | [-0.0047, +0.0004] | +0.00069 | 0.0155 |
| cut Equities → USD | -0.0070 | [-0.0123, -0.0035] | +0.00227 | 0.0132 |
| cut Oil → USD | -0.0039 | [-0.0060, +0.0020] | +0.00089 | 0.0114 |
| cut Gold → Bonds | +0.0006 | [-0.0065, +0.0094] | +0.00045 | 0.0131 |
| cut USD → Bonds | +0.0029 | [-0.0027, +0.0086] | -0.00068 | 0.0117 |
| cut Equities → Bonds | -0.0014 | [-0.0043, -0.0000] | +0.00071 | 0.0117 |
| cut Oil → Bonds | +0.0003 | [-0.0025, +0.0018] | +0.00015 | 0.0113 |
| cut Gold → Equities | -0.0042 | [-0.0088, +0.0012] | +0.00150 | 0.0132 |
| cut USD → Equities | +0.0010 | [-0.0028, +0.0030] | -0.00033 | 0.0128 |
| cut Bonds → Equities | -0.0027 | [-0.0041, -0.0005] | +0.00144 | 0.0155 |
| cut Oil → Equities | -0.0019 | [-0.0042, +0.0007] | +0.00077 | 0.0113 |
| cut Gold → Oil | -0.0000 | [-0.0046, +0.0041] | -0.00004 | 0.0169 |
| cut USD → Oil | -0.0020 | [-0.0103, +0.0044] | +0.00053 | 0.0138 |
| cut Bonds → Oil | +0.0027 | [-0.0021, +0.0060] | -0.00110 | 0.0155 |
| cut Equities → Oil | +0.0015 | [-0.0029, +0.0056] | -0.00076 | 0.0128 |
