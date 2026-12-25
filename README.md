FLAN-T5 Small Prompt Benchmark
Compares verbose, concise, and structured prompts on 24 yes/no questions. Concise prompts scored highest (16/24) and used 65% fewer tokens than verbose prompts.

Run with Python 3.12. The first run downloads about 97 MB.
python -m pip install -r requirements.txt
python benchmark.py
See [summary.csv](summary.csv) for accuracy, token counts, and latency, or [trials.csv](trials.csv) for individual answers.
