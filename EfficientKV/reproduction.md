## H2O, Sink, CaM reproduction results

# Text Summarization (XSUM Benchmark Zero-Shot; Llama-2-7b-chat-hf)

| Method                 | Paper Reported (1000 samples) | Reproduced from Released Code (100 samples) | Our Reproduction (100 samples) |
|------------------------|-------------------------------|---------------------------------------------|--------------------------------|
| H2O (128 + 128)        | - / - / 26                    | **24.6** / **6.6** / **19.3**               | **24.9** / **7.2** / **19.0**  |
| H2O (128 + 128) w/ CaM | N/A                           | N/A                                         | 23.5 / 6.3 / 17.4              |
| H2O (10% + 10%)        | - / 11 / -                    | 22.5 / 6.1 / 17.1                           | 21.8 / 6.9 / 17.1              |
| H2O (10% + 10%) w/ CaM | N/A                           | N/A                                         | 19.7 / 5.5 / 15.7              |
| Sink (4 + 252)         | - / - / 20                    | 19.3 / 4.6 / 15.3                           | 22.1 / 5.7 / 17.1              |
| Sink (4 + 252)  w/ CaM | -                             | 21.7 / 5.6 / 16.6                           | 22.9 / 6.0 / 17.8              |
| Sink (15% + 15%)       | 5 / - / - (typo?)             | 15.8 / 3.1 / 12.1                           | 16.1 / 3.9 / 12.9              |
| Sink (15% + 15%) w/ CaM| 7 / - / - (typo?)             | 14.5 / 2.9 / 11.6                           | 17.1 / 3.5 / 13.2              |

Method entries are in the form of "method (special_token_budget/ratio + recent_token_budget/ratio)"


## OBC Implementation

### XSUM Benchmark Zero-Shot 100 samples: Llama2-7b-chat-hf (half-p) & Qwen2-1.5B-Instruct 
| Method                                          | R-1 / R-2 / R-L (llama)         | R-1 / R-2 / R-L (qwen2)|
|-------------------------------------------------|---------------------------------|------------------------|
| Sink (4 sink + 252 recent)                      | 21.77 / 5.419 / **17.23**       | 20.08 / 4.529 / 15.68  |       
| H2O (128 hh + 128 recent)                       | **23.05** / 5.561 / 17.12       | 21.91 / 5.300 / 17.25  |
| H2O (128 hh + 128 recent) w/ CaM                | 22.42 / 5.643 / 17.04           | 21.42 / 5.082 / 17.23  | 
| OBC (128 hh + 128 recent; p=1)                  | 22.76 / 5.775 / 17.17           | 21.06 / 5.052 / 16.99  |
| OBC (128 hh + 128 recent; p=2)                  | 22.74 / **5.785** / 17.01       | **22.48** / **5.530** / **17.65**  |
| OBC (128 hh + 128 recent; p=2 w/ obs merging)   |                                 |                        |


### Wikitext2 Benchmark 5000 tokens: Llama2-7b-hf & Qwen2-1.5B 
| Method                                          | ppl (llama) | ppl (qwen2)| 
|-------------------------------------------------|-------------|------------|
| Baseline (512 recent)                           |   458.07    |  7961.2    |
| Sink (4 sink + 508 recent)                      |   **8.75**  |  108.1     |
| H2O (256 hh + 256 recent)                       |   11.68     |  93.07     |
| H2O (256 hh + 256 recent) w/ CaM                |   643.73    |  269.9     |
| OBC (256 hh + 256 recent; p=1)                  |   10.44     |  92.67     |
| OBC (256 hh + 256 recent; p=2)                  |   17.59     |  **90.89** | 
| OBC (256 hh + 256 recent; p=2 w/ obs merging)   |             |            |