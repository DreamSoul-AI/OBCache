# H2O, Sink, CaM reproduction results

## Text Summarization (XSUM Benchmark; Llama-2-7b-chat-hf)

| Method              | Paper Reported (1000 samples) | Reproduced from Their Released Code (100 samples) | Our Reproduction (100 samples) |
|---------------------|-------------------------------|---------------------------------------------------|--------------------------------|
| H2O (128 + 128)     | - / - / 26                    | 24.6 / 6.6 / 19.3                                 | 24.9 / 7.2 / 19.0              |
| Sink (4 + 252)      | - / - / 20                    | -                                                 | 22.1 / 5.7 / 17.1              |
| H2O (10% + 10%)     | - / 11 / -                    | 22.5 / 6.1 / 17.1                                 | 21.8 / 6.9 / 17.1              |

Reproduced results basically match.