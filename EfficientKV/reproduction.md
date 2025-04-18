# H2O, Sink, CaM reproduction results

## Text Summarization (XSUM Benchmark Zero-Shot; Llama-2-7b-chat-hf)

| Method                 | Paper Reported (1000 samples) | Reproduced from Released Code (100 samples) | Our Reproduction (100 samples) |
|------------------------|-------------------------------|---------------------------------------------|--------------------------------|
| H2O (128 + 128)        | - / - / 26                    | 24.6 / 6.6 / 19.3                           | 24.9 / 7.2 / 19.0              |
| H2O (128 + 128) w/ CaM | N/A                           | N/A                                         | 23.5 / 6.3 / 17.4              |
| H2O (10% + 10%)        | - / 11 / -                    | 22.5 / 6.1 / 17.1                           | 21.8 / 6.9 / 17.1              |
| H2O (10% + 10%) w/ CaM | N/A                           | N/A                                         | 19.7 / 5.5 / 15.7              |
| Sink (4 + 252)         | - / - / 20                    | 19.3 / 4.6 / 15.3                           | 22.1 / 5.7 / 17.1              |
| Sink (4 + 252)  w/ CaM | -                             | 21.7 / 5.6 / 16.6                           | 22.9 / 6.0 / 17.8              |
| Sink (15% + 15%)       | 5 / - / - (typo?)             | 15.8 / 3.1 / 12.1                           | 16.1 / 3.9 / 12.9              |
| Sink (15% + 15%) w/ CaM| 7 / - / - (typo?)             | 14.5 / 2.9 / 11.6                           | 17.1 / 3.5 / 13.2              |

Method entries are in the form of "method (special_token_budget/ratio + recent_token_budget/ratio)"