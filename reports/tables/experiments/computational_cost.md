# Computational cost of the neural models

Hardware: Apple M3, CPU only, one thread, no GPU. Each model is measured in its own process, one at a time, in three interleaved rounds. Other desktop apps were open, so the fastest round is the best estimate and the range shows the disturbance. Time per epoch is the median time of 10 training batches (after 3 warm-up batches) scaled to the 3,329 training samples, batch size 64, without validation. Inference is the median of 3 passes over the test set, batch size 256. Extra memory is the peak during training and inference above the level with data and model loaded; the process peak also includes Python, PyTorch and the dataset. Memory is approximate, sampled about every 0.05 s.

| Model | Parameters | Training s/epoch, fastest (range) | Mean epochs run | Inference ms/sample, fastest (range) | Extra memory, MB (range) | Process peak, MB |
|---|---|---|---|---|---|---|
| rc_dgnn | 36,854 | 4.5 (4.5 to 5.3) | 27 | 0.544 (0.544 to 0.600) | 193 to 194 | 1079 |
| market_lstm | 39,297 | 0.4 (0.4 to 0.5) | 24 | 0.061 (0.061 to 0.062) | 32 to 33 | 919 |
| market_event_lstm | 53,345 | 0.5 (0.5 to 0.5) | 23 | 0.071 (0.071 to 0.074) | 34 to 35 | 920 |
| static_gnn_lstm | 39,713 | 1.3 (1.3 to 1.6) | 26 | 0.184 (0.184 to 0.190) | 45 to 45 | 931 |
| event_dynamic_gnn | 42,850 | 3.4 (3.4 to 3.7) | 11 | 0.445 (0.445 to 0.458) | 161 to 164 | 1049 |
| gru | 25,945 | 0.4 (0.4 to 0.4) | 17 | 0.042 (0.042 to 0.057) | 30 to 30 | 916 |
| tcn | 39,577 | 1.6 (1.6 to 1.8) | 19 | 0.362 (0.362 to 0.369) | 35 to 36 | 920 |
| transformer | 51,385 | 1.7 (1.7 to 2.8) | 15 | 0.128 (0.128 to 0.139) | 48 to 53 | 939 |
| itransformer | 51,385 | 16.1 (16.1 to 17.0) | 19 | 1.278 (1.278 to 1.344) | 381 to 388 | 1273 |
| gatv2_lstm | 27,161 | 1.9 (1.9 to 4.0) | 22 | 0.206 (0.206 to 0.412) | 64 to 85 | 972 |
| mtgnn | 30,809 | 10.6 (10.6 to 10.9) | 14 | 2.123 (2.123 to 2.164) | 84 to 86 | 971 |
